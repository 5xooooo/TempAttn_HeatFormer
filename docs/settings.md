# 設定與實驗指南

給要調參數、跑實驗的組員。怎麼跑看 [temporal.md](temporal.md)，設計決定與數字看 [temporal_notes.md](temporal_notes.md)。

## 1. 目錄

```
configs/
  badminton_baseline.yaml     原版 HeatFormer（對照組）
  badminton_temporal.yaml     加 temporal attention
train_badminton.py            訓練入口（與官方 train.py 並列）
infer_badminton.py            推論入口（與官方 eval.py 並列），兩種模型輸出同一格式
lib/core/config.py            所有參數的預設值；yaml 只覆蓋寫到的 key
lib/models/HeatFormer_temporal.py, temporal.py     新模型
lib/dataset/badminton.py, badminton_sequence.py    羽球資料（逐幀／序列）
tools/smoke_temporal.py       開發用：50 步訓練 + 2 個 rally 推論、記錄記憶體與速度
tests/                        python -m unittest discover -s tests
outputs/                      所有輸出（.gitignore 已排除）
asset/, train.py, eval.py     官方原樣，沒有動
```

官方的 `config.py` 裡 `--cfg` 預設就是 `./configs/config.yaml`；`asset/` 是官方把範例 yaml 和 README 的圖放在一起，我們不沿用。

## 2. 參數從哪裡來

優先順序：**命令列覆寫 > yaml > `lib/core/config.py` 的預設值**。

```bash
python train_badminton.py --cfg configs/badminton_temporal.yaml --name t10_lr2e-5 --gpu 0 \
    MODEL.TEMPORAL.SEQ_LEN 10 TRAIN.LR 2e-5          # 覆寫放在最後，key 用點分隔
```

- 臨時試一個數字：用命令列覆寫，不要複製 yaml。
- 正式實驗：另存一份 yaml 到 `configs/`，檔名寫清楚差異（例如 `badminton_temporal_T10.yaml`），只改要變的 key。
- 每次訓練會把最終合併後的設定寫到 `outputs/runs/<name>/config.yaml`，重現用這份。
- 路徑不寫在 yaml 裡，用環境變數（`HEATFORMER_ROOT_DIR`、`HEATFORMER_BASE_DATA_DIR`、`BADMINTON_CROPS_ROOT`、`HEATFORMER_CKPT`，見 temporal.md §1）。

## 3. 兩份 yaml 與官方 `asset/train_iter3.yaml` 的差別

兩份 yaml 彼此只差 `MODEL.TEMPORAL.ENABLE`（與對應的 batch）。和官方相比，差異只有五類：

| 類別 | 官方 `train_iter3.yaml` | 我們的 | 原因 |
|---|---|---|---|
| 資料 | `DATASETS: ['h36m','mpii3d']`、`EVAL_DATASETS: 'h36m'`、`NUM_VIEWS: 4`、`USE_VIEW_H36M/MPII3D`、`TRAIN_SAMPLING_*` | `DATASETS: ['badminton']`、`EVAL_DATASETS: 'badminton'`、`NUM_VIEWS: 5`、`USE_VIEWS: [0,2,4,7,9]`、`SPLIT`、`BADMINTON_ROOT` / `BADMINTON_FAKE` | 換資料集；一組 5 支相機；用比賽切 split |
| Loss | `ADVERSARIAL: 0.0005` | `ADVERSARIAL: 0.0` | 不用 discriminator。其他權重（KP_2D 0.01、KP_3D 0.05、BETA 0.0005、GLOBAL_ORIENT 0.001、POSE 0.001、VERTS 0.0003、HEATMAP [0.001, 0.003, 0.005]）全部照官方 |
| Batch | `BATCH_SIZE: 8`（幀） | baseline：2 幀；temporal：1 段 × T=8 幀 | 單張 24 GB GPU 的限制；temporal 每步看到的幀數和官方一樣是 8 |
| 新增節點 | 無 | `MODEL.TEMPORAL.*`、`MODEL.PRETRAINED` | temporal 參數；checkpoint 路徑 |
| 雜項 | `LOGDIR: LOG/debug` | `LOGDIR: outputs/runs/...`、`NUM_WORKERS: 4` | 輸出目錄；官方預設 16 個 worker |

**沒有變的**（都照官方）：`ITERS 3`、`QUERY_TYPE 3`、`FUSE_TYPE 'SCORE'`、decoder / encoder 深度 2、8 heads、`LR 1e-5`、Adam、`WD 0`、影像大小 384 / 256 / 96、`sigma 3`、`J_regressor_h36m_correct.npy`、`VERTS_ALL True`、三個預訓練權重路徑、PoseResNet 設定、`SCALE_FACTOR 0`、`ROT_FACTOR 0`、`FLIP False`（官方 fine-tune 階段本來就不做增強）。

## 4. 各參數可以怎麼調

### 模型（`MODEL.TEMPORAL`）

| 參數 | 預設 | 調整時注意 |
|---|---|---|
| `ENABLE` | baseline False / temporal True | 唯一的 ablation 開關。False 時連模型 class 都是原版的 |
| `SEQ_LEN` | 8 | 訓練用的視窗長度。單張 3090：8 → 16 GB、10 → 19 GB、≥ 11 OOM。**訓練和推論可以不同**（模型不記 T），推論可用 16。用偶數（奇數時凍結 fuser 的最後一批是 3 幀，較吃記憶體） |
| `WINDOW_STRIDE` | 4 | 視窗起點間隔（以保留的幀計）。越小樣本越多但重疊越多；只影響資料量，不影響模型 |
| `DIM` / `HEADS` | 512 / 8 | attention 寬度與 head 數。`DIM` 必須能被 `HEADS` 整除。改了之後舊的 temporal 權重不能載入 |
| `MAX_LEN` | 64 | 位置編碼表的長度 = 允許的最大 T。改了舊權重不能載入 |
| `ALIGN` | `'gt'` | 投影 SMPL heatmap 時根關節用 GT（`gt`）或三角測量（`pgt`）。`gt` 推論時會用到 GT 位置；沒有 GT 的場景要用 `pgt`。兩組實驗要用同一個 |
| `FUSER_CHUNK` / `IMAGE_CHUNK` | 2 / 20 | 只影響記憶體，不影響結果。OOM 時先調小這兩個（但主要記憶體在 decoder 反向傳播，幫助有限） |

### 訓練（`TRAIN`、`LOSS`）

| 參數 | 預設 | 注意 |
|---|---|---|
| `TRAIN.BATCH_SIZE` | temporal 1 / baseline 2 | temporal 的單位是「段」，一段 = `SEQ_LEN` 幀；B·T ≥ 2（fuser 不能吃單幀） |
| `TRAIN.LR` | 1e-5 | 官方 fine-tune 的值。`train_badminton.py` 目前**沒有 scheduler**，`LR_STEP` / `LR_FACTOR` 不會生效（官方是 epoch 制，要衰減得自己換算成 step 加進去） |
| `LOSS.*` | 同官方 | 改權重直接改 yaml；要加新的 loss 項改 `train_badminton.py` 的 `compute_loss`（和 `lib/core/trainer.py` 的組合相同） |
| `--max_steps` / `--val_every` / `--val_max` | 20000 / 1000 / 200 | 命令列參數，不在 yaml。T=8 約 3.2 s/step，20000 步約 18 小時 |

### 資料（`DATASET`）

| 參數 | 預設 | 注意 |
|---|---|---|
| `USE_VIEWS` | `[0,2,4,7,9]` | 相機 id 與順序。**`NUM_VIEWS` 必須等於它的長度**（fuser 依 `NUM_VIEWS` 建構）。改成 `[1,3,5,6,8]` 就是另一位球員 |
| `SPLIT.TRAIN/VAL/TEST` | TRAIN 空、VAL 250216_1/2/4、TEST 250111_1/2 | 以比賽切；TRAIN 空 = 其餘全部。比賽 id 是字串，yaml 裡要加引號。TEST 是資料集原本的 test，不要動；VAL 是自選的 |
| `BADMINTON_FAKE` | False | True = 隨機資料，沒資料的機器也能跑通流程 |

## 5. 做一組 ablation 的最小步驟

```bash
# 1. 對照組（不訓練）：官方權重直接推論
python infer_badminton.py --cfg configs/badminton_baseline.yaml --split test --out outputs/infer/official --gpu 0

# 2. 對照組（有訓練）：原版在羽球資料上 fine-tune，和 temporal 用同樣步數
python train_badminton.py --cfg configs/badminton_baseline.yaml --name baseline_v1 --max_steps 20000 --gpu 0
python infer_badminton.py --cfg configs/badminton_baseline.yaml --split test \
    --weights outputs/runs/baseline_v1/best.pth --out outputs/infer/baseline_v1 --gpu 0

# 3. temporal
python train_badminton.py --cfg configs/badminton_temporal.yaml --name temporal_v1 --max_steps 20000 --gpu 0
python infer_badminton.py --cfg configs/badminton_temporal.yaml --split test \
    --weights outputs/runs/temporal_v1/best.pth --out outputs/infer/temporal_v1 --gpu 0 MODEL.TEMPORAL.SEQ_LEN 16
```

三個輸出目錄的檔案格式相同（temporal.md §6），評估程式讀同一套。正式跑之前先 `--max_steps 200 --val_every 100` 看 loss 與速度。每個指令都用 `--gpu N` 指定一張空閒的 GPU，N 是 `nvidia-smi` 顯示的編號。

注意 2 與 3 的差異不只是 attention：batch 的組成不同（隨機 2 幀 vs 一段連續 8 幀）。要把這個差異也排除，需要再加一個「序列 pipeline 但 attention 關閉」的開關（`TemporalAttention` 已有 `enable` 參數，只差 config 接線），目前還沒做。

## 6. 目前驗證過的範圍

| 項目 | 狀態 |
|---|---|
| 單元測試（25 個：Dataset 形狀、視窗不跨 rally、恆等、權重載入、SMPL > 64、原版與 temporal 經 Trainer 訓練、GPU 指定） | 真實資料 + 官方權重通過；假資料 + 隨機權重通過 |
| `train_badminton.py` 兩份 yaml | 各 4 步 + 驗證 + 存檔 + `--weights` 載回正常；`tools/smoke_temporal.py` T=8 跑過 50 步 |
| `infer_badminton.py` 兩種模式 | 官方權重下 baseline（逐幀）與 temporal（恆等）結果一致，差異 < 2e-5 |
| 官方 `train.py` / `eval.py` | **沒有跑過**。它們需要 H36M / MPI-INF-3DHP 資料和拆開的預訓練檔（`adafuse`、`heatmapper`、`HeatEncoder`、`img_vit`、`gcestimator.pth.tar`），這台機器都沒有，只有 `model_best_iter3.pth.tar`。這兩支檔案與它們用到的 `lib/` 程式沒有被修改（`git diff` 為空），`import` 與編譯正常；原版模型 class 經官方 `Trainer` 跑 train / validate / evaluate 的路徑在單元測試裡有驗證 |
