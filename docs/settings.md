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

## 3. 兩份 yaml 的設定，與先前 5 視角 fine-tune 的對應

兩份 yaml 的設定都對齊先前的 5 視角 fine-tune（`heatformer_finetune/runs/ft_B_1103_v1`，test MPJPE 18.4 mm、PA-MPJPE 14.1 mm）。`badminton_baseline.yaml` 就是那次實驗的設定。`badminton_temporal.yaml` 只改 attention、序列長度和步數。

| 項目 | 先前的 fine-tune | `badminton_baseline.yaml` | `badminton_temporal.yaml` |
|---|---|---|---|
| 資料 | `crops_1103`，stride 5 | 相同 | 相同 |
| 球員與相機 | 兩位球員，各自 5 支相機 | `VIEW_GROUPS: [[0,2,4,7,9],[1,3,5,6,8]]` | 相同 |
| 模型 | 官方 `HeatFormer_pseudo_gt` | `HeatFormerTemporal`，`ATTENTION: False` | `ATTENTION: True` |
| 根關節對齊 | 訓練與推論都用三角測量 | `ALIGN: 'pgt'` | 相同 |
| GCEstimator | 解凍一起訓練 | `TRAIN_GCESTIMATOR: True` | 相同 |
| 裁切框擾動 | 縮放 ±10%、平移 ±5%，只在訓練 | `JITTER_SCALE: 0.1`、`JITTER_SHIFT: 0.05` | 相同 |
| 每步資料 | 隨機 2 幀 | `SEQ_LEN: 1`、`BATCH_SIZE: 2` | `SEQ_LEN: 8`、`BATCH_SIZE: 1` |
| 步數 | 40000 | `MAX_STEPS: 40000` | `MAX_STEPS: 10000` |
| 學習率 | 1e-5，第 30000 步 ×0.2 | `LR_STEPS: [30000]` | `LR_STEPS: [7500]` |
| 驗證集 | 29 場 train 比賽各 2 條 rally，不進訓練 | `VAL_RALLIES: configs/splits/val_rallies_1103.txt` | 相同 |
| 驗證樣本 | 每條 rally × 球員取 5 幀，共 580 個 | `VAL_PER_RALLY: 5` | `VAL_PER_RALLY: 1`，116 個視窗 |
| 驗證間隔 | 2000 步 | `VAL_EVERY: 2000` | `VAL_EVERY: 1000` |
| test | 250111_1、250111_2 | 相同 | 相同 |
| Loss、起始權重、凍結模組 | 官方組合（不含 adversarial）、`model_best_iter3`、fuser / ViT / HeatEncoder 凍結 | 相同 | 相同 |

**步數用「看過的總幀數」對齊。** baseline 是 40000 步 × 2 幀，temporal 是 10000 步 × 8 幀，都是 8 萬幀。學習率衰減都放在 3/4 的位置。

**temporal 的驗證集比較小。** 一個視窗有 8 幀，每條 rally 只取 1 個視窗，否則每次驗證要花半小時。兩份設定的驗證數字因此來自不同樣本，只用來選 checkpoint。模型之間的比較要看 test。

### 已驗證與先前實驗相符

用 `tools/check_against_finetune.py` 在同樣的 580 個驗證樣本上跑 baseline 設定，和舊實驗 `log.csv` 的數字比對：

| 權重 | 指標 | 這個 repo | 先前的 fine-tune |
|---|---|---|---|
| 官方權重（第 0 步） | MPJPE / PA / MPVPE | 105.987 / 39.894 / 159.318 | 105.989 / 39.881 / 159.333 |
| 舊實驗的 `best.pth`（第 38000 步） | MPJPE / PA / MPVPE | 17.733 / 12.880 / 21.331 | 17.730 / 12.884 / 21.338 |

其他相符的項目：
- 樣本數完全相同：train 236,658、val 580、test 24,459。
- 可訓練參數相同，共 136,088,881 個。
- 前 40 步的 loss 與各分項和舊 log 在同一個範圍（約 2.7，舊 log 是 2.4 到 2.9）。
- 三角測量對齊的輸出和官方 `HeatFormer_pseudo_gt.py` 完全相同，差異為 0，有單元測試。

重跑這項檢查：

```bash
python tools/check_against_finetune.py --gpu 0 --run /train-data-5-hdd/chenglin/heatformer_finetune/runs/ft_B_1103_v1
```

**還沒做的：** 沒有在這個 repo 完整重跑 40000 步。test 的評估範圍也不同，先前是完整逐幀推論（122,311 幀），這個 repo 只跑 stride 5 的裁切幀（24,459 幀）。

## 4. 各參數可以怎麼調

### 模型（`MODEL.TEMPORAL`）

| 參數 | 預設（兩份 yaml） | 調整時注意 |
|---|---|---|
| `ENABLE` | True | True 用 `HeatFormerTemporal`。False 用官方 `HeatFormer.py`，這時只能用 GT 對齊，GCEstimator 也不能訓練 |
| `ATTENTION` | baseline False / temporal True | ablation 的開關。False 時跳過 attention 層，其餘完全相同 |
| `SEQ_LEN` | baseline 1 / temporal 8 | 1 = 單幀。單張 3090 訓練：8 → 16.9 GB、10 → 20.0 GB、≥ 11 OOM。訓練和推論可以不同，推論可用 16。用偶數 |
| `WINDOW_STRIDE` | 4 | 視窗起點間隔，只影響資料量 |
| `FRAME_GAP` | 0 | 視窗內相鄰兩幀相隔的影片幀數。0 = 照 crop 的 stride。在 stride 1 的 crop 上跑 temporal 模型時設成 5，和訓練的 0.1 秒間隔相同 |
| `DIM` / `HEADS` / `MAX_LEN` | 512 / 8 / 64 | 改了之後舊的 temporal 權重不能載入 |
| `ALIGN` | `'pgt'` | `'pgt'` 用三角測量的根關節，不需要 GT。`'gt'` 用 GT 根關節，推論時也會用到 GT，只適合重現官方訓練設定。所有要互相比較的實驗必須用同一個 |
| `TRAIN_GCESTIMATOR` | True | GCEstimator 負責全身朝向。False 會凍結它 |
| `FUSER_CHUNK` / `IMAGE_CHUNK` | 2 / 20 | 只影響記憶體，不影響結果 |

### 訓練（`TRAIN`、`LOSS`）

| 參數 | 注意 |
|---|---|
| `TRAIN.BATCH_SIZE` | 單位是「段」，每步幀數 = `BATCH_SIZE × SEQ_LEN`，至少要 2 幀 |
| `TRAIN.MAX_STEPS` / `VAL_EVERY` | 可用命令列 `--max_steps` / `--val_every` 覆寫。改 `SEQ_LEN` 或 `BATCH_SIZE` 時，記得讓總幀數維持 8 萬 |
| `TRAIN.LR` / `LR_STEPS` / `LR_FACTOR` | 在 `LR_STEPS` 列出的步數把學習率乘上 `LR_FACTOR`。`LR_STEP`（沒有 S）是官方 `train.py` 用的 epoch 制設定，這裡不會生效 |
| `LOSS.*` | 同官方。要加新的 loss 項改 `train_badminton.py` 的 `compute_loss` |
| `LOSS.SMOOTH` | 平滑項權重，預設 0（關閉）。比較預測和 GT 的加速度（連續三幀的二階差分，root-relative 3D 關節，最後一個 iteration），取 L1。跟 GT 比而不是壓到 0，所以真正的快速揮拍不會被抹平。只在 `SEQ_LEN ≥ 3` 時有作用，單幀訓練會忽略。權重的由來見 §5.1 |
| `TRAIN.VIEW_DROPOUT.PROB` / `NUM` | 視角 dropout，預設 0（關閉）。每個訓練 batch 有 `PROB` 的機率拿掉 `NUM` 支隨機鏡頭，整個時間窗都拿掉同一支。拿掉的位置在 fuser 之前，所以三角測量、decoder、loss 都看不到那支鏡頭。至少保留 2 支。驗證和推論不會拿掉。需要 `MODEL.TEMPORAL.ENABLE: True`（兩份 yaml 都是） |

速度：baseline 約 0.93 s/step，40000 步約 10.5 小時。temporal T=8 約 3.9 s/step，10000 步約 11 小時。都不含驗證。

### 資料（`DATASET`）

| 參數 | 注意 |
|---|---|
| `VIEW_GROUPS` | 每位球員一組相機 id。**`NUM_VIEWS` 必須等於每一組的長度。** 留空時改用 `USE_VIEWS` 這一組 |
| `JITTER_SCALE` / `JITTER_SHIFT` | 只作用在訓練資料。0 = 關閉 |
| `SPLIT.TEST` | 以比賽切，資料集原本的 test，不要動 |
| `SPLIT.VAL_RALLIES` / `VAL_PER_RALLY` | 驗證用的 rally 清單，這些 rally 會從訓練集扣掉。留空時改用 `SPLIT.VAL` 列出的整場比賽 |
| `BADMINTON_FAKE` | True = 隨機資料，沒資料的機器也能跑通流程 |

**3 個視角：** 在指令最後覆寫兩個設定，其他不變。篩選幀時一律看檔案裡全部 5 支相機，所以 3 視角和 5 視角用的是完全相同的幀。

```bash
... DATASET.NUM_VIEWS 3 DATASET.VIEW_GROUPS "[[0,4,9],[1,5,8]]"
```

## 5. 實驗指令

```bash
# 參考列（不訓練）：官方權重直接推論
python infer_badminton.py --cfg configs/badminton_baseline.yaml --split test --max_rallies 0 --out outputs/infer/official --gpu 0

# A. baseline：5 視角、不加 temporal（等同先前的 fine-tune）
python train_badminton.py --cfg configs/badminton_baseline.yaml --name baseline_v5 --gpu 0

# B. temporal：5 視角
python train_badminton.py --cfg configs/badminton_temporal.yaml --name temporal_v5 --gpu 0

# C / D. 3 視角：同樣兩個指令，最後加上
#   DATASET.NUM_VIEWS 3 DATASET.VIEW_GROUPS "[[0,4,9],[1,5,8]]"

# 推論
python infer_badminton.py --cfg configs/badminton_temporal.yaml --split test --max_rallies 0 \
    --weights outputs/runs/temporal_v5/best.pth --out outputs/infer/temporal_v5 --gpu 0
```

`--max_rallies` 預設是 2，0 代表整個 split。推論時的視角設定要和訓練時相同。

**序列對照組。** A 和 B 除了 attention，batch 組成也不同（隨機 2 幀 vs 連續 8 幀）。要排除這個差異，再跑一組「序列資料、attention 關閉」：

```bash
python train_badminton.py --cfg configs/badminton_baseline.yaml --name control_v5 --gpu 0 \
    MODEL.TEMPORAL.SEQ_LEN 8 TRAIN.BATCH_SIZE 1 TRAIN.MAX_STEPS 10000 TRAIN.VAL_EVERY 1000 \
    TRAIN.LR_STEPS "[7500]" DATASET.SPLIT.VAL_PER_RALLY 1
```

**逐幀推論（test 全部幀）。** `crops_1103` 是每 5 幀取 1 幀（50fps 下 0.1 秒），適合比準確度。要算抖動、加速度這類逐幀指標時，用 stride 1 的 test crop：`/train-data-5-hdd/chenglin/heatformer_finetune/crops_1103_test_s1`（只有 test 的 2 場比賽、107 條 rally）。指令前面把 `BADMINTON_CROPS_ROOT` 指到這個目錄，temporal 模型另外加 `MODEL.TEMPORAL.FRAME_GAP 5`：

```bash
BADMINTON_CROPS_ROOT=/train-data-5-hdd/chenglin/heatformer_finetune/crops_1103_test_s1 \
python infer_badminton.py --cfg configs/badminton_temporal.yaml --split test --max_rallies 0 \
    --weights outputs/runs/temporal_v5/best.pth --out outputs/infer_s1/temporal_v5 --gpu 0 \
    MODEL.TEMPORAL.FRAME_GAP 5
```

這樣一條 rally 的幀會依「幀號 mod 5」分成 5 條互相交錯的序列，各自切視窗，每一幀都有預測。baseline 是單幀模型，不需要 `FRAME_GAP`。

正式跑之前先用 `--max_steps 200 --val_every 100 --val_max 20` 看 loss 與速度。

### 5.1 3 視角：時間序、平滑項、dropout 一次加一項

每一組只比上一組多一樣東西。`$V3` 是 3 視角的兩個覆寫 `DATASET.NUM_VIEWS 3 DATASET.VIEW_GROUPS "[[0,4,9],[1,5,8]]"`；指令裡用 bash 陣列 `"${V3[@]}"` 傳入，中括號才不會被 shell 展開。

| # | 名稱 | 指令 | 比上一組多了 |
|---|---|---|---|
| 1 | `baseline_v3` | `badminton_baseline.yaml` + `$V3` | 單幀、3 視角 |
| 2 | `temporal_v3` | `badminton_temporal.yaml` + `$V3` | 時間序（8 幀 + attention） |
| 3 | `smooth_v3` | 第 2 組 + `LOSS.SMOOTH 5.0` | 平滑項 |
| 4 | `smooth_drop_v3` | 第 3 組 + `TRAIN.VIEW_DROPOUT.PROB 0.5` | 視角 dropout（3 支隨機拿掉 1 支） |

第 1、2 組之間除了 attention，資料也從「隨機 2 幀」變成「連續 8 幀」。想把這兩件事拆開，再加序列對照組（上面的 `control_v5` 指令加 `$V3`）。

```bash
source env.sh
V3=(DATASET.NUM_VIEWS 3 DATASET.VIEW_GROUPS "[[0,4,9],[1,5,8]]")
python train_badminton.py --cfg configs/badminton_baseline.yaml --name baseline_v3     --gpu 0 "${V3[@]}"
python train_badminton.py --cfg configs/badminton_temporal.yaml --name temporal_v3     --gpu 1 "${V3[@]}"
python train_badminton.py --cfg configs/badminton_temporal.yaml --name smooth_v3       --gpu 0 "${V3[@]}" LOSS.SMOOTH 5.0
python train_badminton.py --cfg configs/badminton_temporal.yaml --name smooth_drop_v3  --gpu 1 "${V3[@]}" LOSS.SMOOTH 5.0 TRAIN.VIEW_DROPOUT.PROB 0.5
```

3 視角 temporal 約 1.6 s/step、顯卡記憶體峰值 11.1 GB，所以一張 3090 可以同時跑兩組（會互相拖慢）。

**`LOSS.SMOOTH 5.0` 怎麼來的。** 用 3 視角 temporal 跑 100 步（權重 1.0、dropout 0.5）：平滑項的原始值約 0.023–0.032，總 loss 約 2.3–3.4，所以權重 1 只佔約 1%。簡報寫的是 light smoothness term，取 5 讓它佔總 loss 約 5%。這只是起點，要確認可以再跑 1.0 / 10.0 做比較。

**測試：全部鏡頭，以及少一支鏡頭。** dropout 的效果主要在少一支鏡頭時才看得出來，所以每一組都跑 4 次推論：

```bash
for d in none 0 1 2; do
  arg=""; [ $d != none ] && arg="--drop_view $d"
  python infer_badminton.py --cfg configs/badminton_temporal.yaml --split test --max_rallies 0 \
      --weights outputs/runs/smooth_drop_v3/best.pth --out outputs/infer/smooth_drop_v3_drop$d --gpu 0 $arg "${V3[@]}"
done
```

`--drop_view P` 會把每一組鏡頭的第 P 支（從 0 算）拿掉，每一幀都拿掉，而且在 fuser 之前。例如 `--drop_view 1` 會拿掉 4 號和 5 號。輸出的 `view_ids` 和每個視角的欄位會變成 2 支。第 1 組（`badminton_baseline.yaml`）也是同一個指令，只要換 yaml 和 `--weights`。

## 6. 目前驗證過的範圍

| 項目 | 狀態 |
|---|---|
| 與先前 5 視角 fine-tune 相符 | 驗證指標重現，差異 ≤ 0.015 mm（見 §3） |
| 單元測試 33 個 | 真實資料 + 官方權重通過；假資料 + 隨機權重通過 |
| `train_badminton.py` | baseline 40 步、temporal T=8 4 步、T=10 2 步、序列對照組 2 步、3 視角 2 步，都含驗證與存檔 |
| `infer_badminton.py` | 兩份 yaml 各 1 條 rally，兩位球員都有輸出。載入舊實驗 `best.pth` 時 MPJPE 17.9 / PA 12.9 mm（球員 0） |
| 平滑項、視角 dropout、`--drop_view` | `tests/test_view_dropout.py` 11 個測試，真實資料 + 官方權重通過。拿掉一支鏡頭的輸出，和資料本來就只有另外兩支鏡頭時相同。3 視角 temporal + 平滑項 + dropout 跑過 100 步，含驗證與存檔 |
| 完整訓練 | **沒有跑過** |
| 官方 `train.py` / `eval.py` | **沒有跑過**，這台機器沒有 H36M / MPI-INF-3DHP 資料與拆開的預訓練檔。這兩支檔案沒有修改 |
