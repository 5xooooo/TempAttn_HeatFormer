# Temporal attention 使用說明

在 HeatFormer 每次 neural optimization 迭代中，decoder 得到 `xc` 之後、`decpose_smpl` / `decshape_smpl` 之前，加一層沿時間軸的 self-attention。預設關閉；關閉時所有行為與官方 HeatFormer 相同。

設計決定、測試數字與已知問題在 [temporal_notes.md](temporal_notes.md)。

## 0. 三個指令

環境變數設好之後（見 §1），從 repo 根目錄：

```bash
# (a) 原版 HeatFormer、官方權重、不訓練：直接對 test 推論（對照組）
python infer_badminton.py --cfg configs/badminton_baseline.yaml --split test --out outputs/infer_baseline --gpu 0

# (b) 訓練 temporal attention（從官方權重出發；checkpoint 寫到 outputs/runs/<name>/）
python train_badminton.py --cfg configs/badminton_temporal.yaml --name temporal_v1 --gpu 0

# (c) 用訓練好的權重對 test 推論（T 可以和訓練時不同）
python infer_badminton.py --cfg configs/badminton_temporal.yaml --split test \
    --weights outputs/runs/temporal_v1/best.pth --out outputs/infer_temporal_v1 --gpu 0 MODEL.TEMPORAL.SEQ_LEN 16
```

要有「同樣在羽球資料上 fine-tune 過的原版」當公平對照，把 (b) 的 config 換成 `configs/badminton_baseline.yaml`。
推論一律加 `--max_rallies N` 或 `--rallies <match>/<rally> ...` 可以只跑一部分。三個指令都要用 `--gpu N` 指定一張 GPU，N 是 `nvidia-smi` 顯示的編號。沒指定、也沒設 `CUDA_VISIBLE_DEVICES` 時，程式會直接報錯。

## 1. 環境與路徑

所有指令都從 repo 根目錄執行。路徑用環境變數給：

| 環境變數 | 內容 | 沒設時 |
|---|---|---|
| `HEATFORMER_ROOT_DIR` | repo 根目錄 | `<cwd>/HeatFormer`（官方行為） |
| `HEATFORMER_BASE_DATA_DIR` | SMPL 檔與 joint regressor（`SMPL_NEUTRAL.pkl`、`J_regressor_h36m_correct.npy`、`smpl_mean_params.npz` …） | `<cwd>/HeatFormer/data/base_data`（官方行為） |
| `BADMINTON_CROPS_ROOT` | 羽球裁切資料（`<match>/<rally>_<player>.npz` + `.pack`） | 用 config 的 `DATASET.BADMINTON_ROOT` |
| `HEATFORMER_CKPT` | 官方 `model_best_iter3.pth.tar` | 用 config 的 `MODEL.PRETRAINED`；兩者都沒有就是隨機初始化 |

```bash
export HEATFORMER_ROOT_DIR=$PWD
export HEATFORMER_BASE_DATA_DIR=/path/to/base_data
export BADMINTON_CROPS_ROOT=/path/to/crops
export HEATFORMER_CKPT=/path/to/model_best_iter3.pth.tar
```

沒有羽球資料時，把 `DATASET.BADMINTON_FAKE` 設成 `True` 就會用隨機 tensor（shape 相同），可以跑通所有程式。

## 2. Config

兩份 yaml，只差 `MODEL.TEMPORAL.ENABLE`（與對應的 batch 大小），資料、split、loss、凍結模組都相同：

| 檔案 | 模型 | batch | 用途 |
|---|---|---|---|
| [configs/badminton_baseline.yaml](../configs/badminton_baseline.yaml) | 原版 `HeatFormerEncoderDecoder` | 2 幀 | 對照組：直接讀官方 checkpoint 推論，或在羽球資料上 fine-tune |
| [configs/badminton_temporal.yaml](../configs/badminton_temporal.yaml) | `HeatFormerTemporal` | 1 段 × T=8 幀 | 本專案的模型 |

兩份都由官方 `train_iter3.yaml` 複製，改成 5 視角、羽球資料、關閉 adversarial loss。不要另外複製一份改數字，臨時的差異用命令列覆寫（例如 `MODEL.TEMPORAL.SEQ_LEN 10 TRAIN.LR 2e-5`，放在指令最後）；正式實驗再把它存成新的 yaml，檔名寫清楚差異。

`SEQ_LEN` 只是資料切視窗的長度，模型本身不記 T（位置編碼表長 `MAX_LEN`，用多少切多少），所以訓練用 8、推論用 16 是可以的。

| 參數 | 預設 | 說明 |
|---|---|---|
| `MODEL.TEMPORAL.ENABLE` | `False` | 開關。`True` 時模型用 `HeatFormerTemporal`、DataLoader 給序列、Trainer 會攤平時間軸 |
| `MODEL.TEMPORAL.SEQ_LEN` | 16 | 每個視窗的幀數 T。**單張 3090 訓練最多 10**，推論可以 16 |
| `MODEL.TEMPORAL.WINDOW_STRIDE` | 8 | 同一個 rally 內相鄰視窗起點的間隔（以資料裡保留的幀為單位） |
| `MODEL.TEMPORAL.DIM` | 512 | attention 的寬度 |
| `MODEL.TEMPORAL.HEADS` | 8 | |
| `MODEL.TEMPORAL.MAX_LEN` | 64 | 位置編碼支援的最長 T |
| `MODEL.TEMPORAL.ALIGN` | `'gt'` | 產生 SMPL heatmap 時用哪個根關節位置：`'gt'` = `target['c_3d']`；`'pgt'` = fuser 三角測量的結果（不需要 GT） |
| `MODEL.TEMPORAL.FUSER_CHUNK` | 2 | 凍結的 fuser 一次處理幾幀（每幀約 3.5 GB）。0 = 一次全部 |
| `MODEL.TEMPORAL.IMAGE_CHUNK` | 20 | 凍結的影像 ViT、HeatEncoder 一次處理幾張圖。0 = 一次全部 |
| `MODEL.PRETRAINED` | `''` | HeatFormer checkpoint 路徑；空的話看 `HEATFORMER_CKPT` |
| `DATASET.USE_VIEWS` | `[0,2,4,7,9]` | 使用的相機與順序 |
| `DATASET.NUM_VIEWS` | 4 | **必須等於 `len(USE_VIEWS)`**（fuser 依這個數字建構），羽球設 5 |
| `DATASET.BADMINTON_ROOT` | `''` | 羽球裁切資料目錄；空的話看 `BADMINTON_CROPS_ROOT` |
| `DATASET.BADMINTON_FAKE` | `False` | 用隨機資料 |
| `DATASET.SPLIT.TRAIN` / `VAL` / `TEST` | `[]` | 各 split 的比賽 id（字串，yaml 裡要加引號）。`TRAIN` 留空 = VAL、TEST 以外的全部比賽 |
| `TRAIN.DATASETS` | | 設成 `['badminton']` 時 `get_loaders_multiview(cfg)` 回傳羽球的 loader |
| `TRAIN.BATCH_SIZE` | | 開啟 TEMPORAL 時是「每個 batch 幾段序列」；一個 batch 有 `BATCH_SIZE × SEQ_LEN` 幀 |

## 3. Dataset 輸出格式

```python
from lib.core.config import update_cfg
from lib.dataset.badminton_sequence import build_badminton_sequence_dataset, get_badminton_loaders

cfg = update_cfg('configs/badminton_temporal.yaml')
ds = build_badminton_sequence_dataset(cfg, 'train')      # 'train' / 'val' / 'test'
train_loader, valid_loader = get_badminton_loaders(cfg)   # 同 lib/dataset/data_loaders.get_loaders_multiview(cfg)
```

一個樣本是同一個 rally、同一位球員的連續 T 幀。每個 tensor 的前兩維是 (T, V)，DataLoader 之後是 (B, T, V)：

| key | 單一樣本 shape |
|---|---|
| `inp` | (T, V, 3, 384, 384) |
| `ad_inp` | (T, V, 3, 256, 256) |
| `trans_ad` | (T, V, 2, 3) |
| `aug_trans` | (T, V, 3, 3) |
| `camera_param['R']` / `['t']` / `['K']` | (T, V, 3, 3) / (T, V, 3) / (T, V, 3, 3) |
| `joints_vis` | (T, V, 17) |
| `c_3d` | (T, V, 17, 3) |
| `c_2d_trans` | (T, V, 17, 2) |
| `pose_c` | (T, V, 72) |
| `shape_c` | (T, V, 10) |
| `verts` | (T, V, 6890, 3) |
| `meta['match']`、`meta['rally']` | str（DataLoader 後是長度 B 的 list） |
| `meta['player']` | int（DataLoader 後 (B,)） |
| `meta['frame_indices']` | (T,) 影片幀號（DataLoader 後 (B, T)） |
| `meta['view_ids']` | (V,) 相機 id，順序與 V 軸相同（DataLoader 後 (B, V)） |

規則：

- 視窗不跨 rally，也不跨 rally 內的缺幀；長度不足 T 的區段略過。
- 整段序列的視角與順序固定，沒有 view swap、沒有任何資料增強。
- 目前的裁切資料是每 5 幀取 1 幀，所以相鄰兩幀的 `frame_indices` 差 5。
- `MODEL.TEMPORAL.ENABLE: False` 時 `get_badminton_loaders` 回傳逐幀資料（`lib/dataset/badminton.py`，shape 少掉 T 軸、沒有 `meta`）。
- `build_badminton_sequence_dataset(..., cover_tail=True)` 會在每個區段結尾多加一個對齊結尾的視窗，讓每一幀都被涵蓋（推論用）。`rallies=['241217_1/1_00_01', ...]` 只取指定 rally。

## 4. fold_time / unfold_time

模型吃的是把時間軸攤平進 batch 的 target：(B·T, V, ...)，順序是 (b t)，也就是同一段序列的 T 幀相鄰。

```python
from lib.utils.temporal_utils import fold_time, unfold_time

target, T = fold_time(batch)            # 每個 tensor (B, T, V, ...) -> (B*T, V, ...)，巢狀 dict 也處理；meta 原樣保留
preds_all = model(target, seq_len=T)    # list，每次迭代一個 dict；tensor 是 (B*T*V, ...)
loss_dict = model.calculate_loss(preds_all, target)     # loss 不用改

pose = unfold_time(preds_all[-1]['pose'], T, n_view=V)  # (B*T*V, 144) -> (B, T, V, 144)
c_3d = unfold_time(target['c_3d'], T)                   # (B*T, V, 17, 3) -> (B, T, V, 17, 3)
```

- `fold_time` 不會改到傳入的 dict。
- `unfold_time` 也接受 dict；0 維 tensor（例如 `loss_heatmap`）原樣回傳。
- `lib/core/trainer.py` 的 `train` 與 `validate` 在 `MODEL.TEMPORAL.ENABLE` 時已經會呼叫 `fold_time` 並把 `seq_len` 傳給模型，B 不需要自己處理。

## 5. 模型

```python
from lib.models.build import build_heatformer

model = build_heatformer(cfg)   # ENABLE=True -> HeatFormerTemporal，並載入 checkpoint；False -> 原版 class
```

- `HeatFormerTemporal(HeatFormerEncoderDecoder)`：`forward(target, eval=False, epoch=0, seq_len=None)`。`seq_len` 是 `None` 或 1 時 temporal 不作用。
- `model.temporal` 是 `lib/models/temporal.py` 的 `TemporalAttention`，所有迭代共用。輸入輸出都是 (B·T, V, C)。升維層初始為 0，所以剛建立時輸出與原版 HeatFormer 相同。
- 每次迭代的輸出 dict 比原版多一個 `transl` (B·T·V, 3)：把不含平移的 SMPL 輸出移到相機座標系的平移量。
- `model.train()` 時 fuser、影像 ViT、GCEstimator（以及凍結的 HeatEncoder）仍維持 eval 模式。
- B·T 至少要 2（fuser 的限制）；T 建議用偶數。

載入權重：

```python
from lib.models.HeatFormer_temporal import load_heatformer_checkpoint

missing = load_heatformer_checkpoint(model, '/path/to/model_best_iter3.pth.tar')
# 讀 checkpoint['model']，strict=False；missing 只會是 temporal.* ，有其他缺漏或多餘的 key 會 assert
```

要訓練的參數：temporal 的參數名稱都以 `temporal.` 開頭，可用 `model.temporal.parameters()` 另外設 learning rate。

## 6. 推論（兩種模型、同一種輸出）

```bash
python infer_badminton.py --cfg configs/badminton_temporal.yaml --split test --max_rallies 2 --out outputs/infer
python infer_badminton.py --cfg configs/badminton_baseline.yaml --split test --max_rallies 2 --out outputs/infer_baseline
# 指定 rally：            --rallies 250111_1/1_01_00 250111_1/1_01_01
# 疊上訓練後的權重：      --weights outputs/runs/temporal_v1/best.pth
# 覆寫 config（放最後）： MODEL.TEMPORAL.SEQ_LEN 16 MODEL.TEMPORAL.ALIGN pgt
```

- `TEMPORAL.ENABLE: True`：切視窗（含對齊結尾的最後一個視窗）、每幀取最靠近視窗中央的那次結果。長度不足 `SEQ_LEN` 的 rally 沒有輸出。
- `TEMPORAL.ENABLE: False`：原版模型逐幀跑（一次 `--batch` 幀，預設 2），每一幀都有輸出。
- 兩種模式的輸出檔格式完全相同，C 的評估程式只要寫一套。官方權重下兩者結果一致（差異 < 2e-5）。
- `--weights` 是 state dict（或 `{'model': state dict}`），以 `strict=False` 疊在基礎 checkpoint 上；`train_badminton.py` 存的 `best.pth` / `last.pth` 直接可用。

每個 rally、每位球員一個檔案 `<out>/<match>/<rally>_<player>.npz`（N = 幀數）：

| 欄位 | shape | 說明 |
|---|---|---|
| `frame_indices` | (N,) | 影片幀號 |
| `view_ids` | (V,) | 相機 id |
| `pose_rot6d` | (N, V, 144) | 前 6 維是全身朝向 |
| `pose_rotmat` | (N, V, 24, 3, 3) | |
| `betas` | (N, V, 10) | |
| `cam` | (N, V, 3) | |
| `joints` | (N, V, 17, 3) | H36M 關節，各相機座標系，不含平移 |
| `verts` | (N, V, 6890, 3) | 同上 |
| `transl` | (N, V, 3) | `joints + transl[:, :, None]` 就是相機座標系下的位置 |
| `gt_joints` | (N, V, 17, 3) | `target['c_3d']` |
| `mpjpe_mm`、`pa_mpjpe_mm` | (N, V) | 最後一次迭代、扣掉根關節後的誤差 |

重疊視窗的處理：一幀出現在多個視窗時，取它最靠近視窗中央的那一次。長度不足 `SEQ_LEN` 的 rally 不會有輸出。

在自己的程式裡用：

```python
from infer_badminton import infer_dataset, save_results   # 從 repo 根目錄執行
ds = build_badminton_sequence_dataset(cfg, 'test', rallies=['250111_1/1_01_00'], cover_tail=True)
results = infer_dataset(model, ds, cfg.DEVICE)   # {(match, rally, player): {欄位: ndarray}}
save_results(results, 'outputs/infer')
```

## 7. 訓練入口

```bash
python train_badminton.py --cfg configs/badminton_temporal.yaml --name temporal_v1 \
    --max_steps 20000 --val_every 1000 --val_max 200
```

- 從官方 checkpoint 出發。訓練的參數 = 官方會訓練的（Decoder、pos_embed、decpose_smpl、decshape_smpl）+ temporal；fuser、影像 ViT、GCEstimator、HeatEncoder 凍結且維持 eval 模式。
- Loss 與 `lib/core/trainer.py` 的組合相同（3D、2D、global orient、body pose、beta、heatmap、verts），沒有 adversarial。要改 loss、凍結策略、learning rate 分組，改這支檔案的 `compute_loss` / `trainable_parameters` 即可。
- 以 step 計數；每 `--val_every` 步在 val split 抽 `--val_max` 個樣本驗證（MPJPE、PA-MPJPE、MPVPE），存 `last.pth`，PA-MPJPE 最好的存 `best.pth`。checkpoint 只含有訓練的 tensor（約 400 MB），`log.csv`、`config.yaml`、`args.json` 在同一目錄。
- 單張 3090：T=8 約 3.2 s/step、16 GB；T=10 約 4 s/step、19 GB；T ≥ 11 放不下。

## 8. 測試與 smoke run

```bash
CUDA_VISIBLE_DEVICES=0 python -m unittest discover -s tests -v
```

- 沒設 `BADMINTON_CROPS_ROOT` 會用假資料；沒設 `HEATFORMER_CKPT` 會用隨機權重（讀 checkpoint 檔的那個測試會略過）。`HEATFORMER_BASE_DATA_DIR`（SMPL 檔）一定要有。
- 模型測試需要一張 GPU（在 24 GB 的 3090 上跑完約 2 分鐘），用 `CUDA_VISIBLE_DEVICES` 指定。沒設的話測試會直接停止。

```bash
python tools/smoke_temporal.py --seq_len 8 --iters 50 --gpu 0     # 訓練最多 50 iter + 推論最多 2 個 rally
```

結果寫到 `outputs/smoke/T8/`：`train.json`（loss、每 iter 秒數、記憶體峰值、temporal 參數變化量）、`trained_params.pth`、`infer/`。
