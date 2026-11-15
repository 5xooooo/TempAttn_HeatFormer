# 交接：評估與參考答案（C）

這份文件記錄 2026-11-15 ～ 11-16 評估（C）做了什麼、做過哪些決定、檔案在哪、還沒做的事。
給接手的人和他用的 Claude 讀，讀完應該不用再翻對話紀錄。評估結果和分析見 [eval_progress.md](eval_progress.md)，評估程式的用法見 [evaluation.md](evaluation.md)。

- **專案資料夾**：`/train-data-5-hdd/ctchang/final_project/TempAttn_HeatFormer`
- **分支**：`eval/c-metrics`，建在組員的 `feat/smooth-dropout`（`50d1128`，PR #7 還沒合併）之上
- **PR**：還沒開。開的時候 base 要選 `feat/smooth-dropout`，等 PR #7 合併後再改成 `main`；直接對 `main` 開會把組員的改動混進來
- **推論結果和評估輸出**：repo 外的 `/train-data-5-hdd/ctchang/final_project/results/`，不進 git

---

## 1. 專案目標與分工

研究「只有 3 支鏡頭時，加時序資訊（temporal attention）能不能補回少掉的視角，接近 5 支鏡頭的準確度」。
三種設定（5 鏡頭 HeatFormer、3 鏡頭、3 鏡頭加時序）都跟 optimization 方法（MAMMA）的重建結果比較。

| 部分 | 內容 | 負責 |
|---|---|---|
| A | 模型：時序 dataloader、temporal attention | 組員 |
| B | 訓練與實驗：平滑項、view dropout、ablation | 組員（交接見 `/train-data-5-hdd/chlin/TempAttn_HeatFormer_loss/HANDOFF.md`） |
| C | 評估與參考答案：評估程式、Gaussian 對照組、MAMMA、視覺化 | 本文件 |

## 2. 對照原規劃的進度

標 \* 的是從組員的 `HANDOFF.md`、`docs/settings.md` 和程式碼整理的，**待組員確認**。

| 原規劃 | 狀態 | 說明 |
|---|---|---|
| A：dataloader 一次讀 T 幀 × V 視角、處理 rally 邊界 | ✅ \* | `SEQ_LEN 8`，間隔 0.1 秒（stride 5） |
| A：temporal attention 插進 HeatFormer、載入原權重 | ✅ \* | 原權重都載得進去；attention 的輸出層初始化為 0，剛建好時等於原模型 |
| A：causal／雙向切換 | ❌ \* | 只有雙向（`lib/models/temporal.py` 沒有 mask） |
| A：可調整視窗長度 T | ✅ \* | 只用過 T = 8；24 GB GPU 訓練最多約 T = 10 |
| B：預先計算 ViT 特徵 | ❌ \* | 改成訓練時即時計算（`IMAGE_CHUNK`） |
| B：平滑項、view dropout | ✅ \* | `LOSS.SMOOTH 5.0`、`TRAIN.VIEW_DROPOUT.PROB 0.5` |
| B：2 × 2 主實驗（5/3 cam × 有無 attention） | ⚠️ 3/4 \* | 「5 cam + attention」沒訓練；5 cam 無 attention 用先前的 finetune `ft_B_1103_v1` |
| B：ablation（T、causal、dropout） | ⚠️ \* | 做了 dropout，另外多做平滑項；T、causal 沒做 |
| C：測試集推論 | ✅ | 4 個 3 鏡頭模型 + 5 鏡頭，同一支程式、同一份資料 |
| C：評估程式（MPJPE、PA-MPJPE、Accel、Accel Error、困難幀） | ✅ | 已在完整測試集上交叉驗證 |
| C：Gaussian 平滑對照組 | ⚠️ | 程式完成；σ 還沒在驗證集上選 |
| C：MAMMA（SMPL-X 關節對應、座標對齊、品質檢查） | 🔄 | 調查完成，還沒安裝執行（§6） |
| C：視覺化（重建結果、attention 權重） | 🔄 | 指標圖完成；mesh、attention 未做 |

## 3. 做過的決定

| 決定 | 理由 |
|---|---|
| **評估統一用 stride 5**（`crops_1103` 的幀，10 fps，間隔 0.1 秒） | 跟訓練一致；用每一幀算加速度，位置誤差會被放大 25 倍，量到的主要是抖動；時間只要五分之一。若時序模型改用每一幀重新訓練，評估也要跟著改 |
| **所有模型在共同的幀和共同的鏡頭上評分** | 時序模型會跳過短 rally；誤差是在各鏡頭座標系裡算的，5 鏡頭只在 3 鏡頭那幾支（0、4、9 / 1、5、8）上評分 |
| **5 鏡頭用同一支 `infer_badminton.py` 重跑** | 先前的 `results_1103` 是每一幀、世界座標、只存 SMPL 參數、沒有幀號，對不上 3 鏡頭的結果 |
| **5 鏡頭 baseline 用有 finetune 的 `ft_B_1103_v1`** | 3 鏡頭模型也都有 finetune，比較時只能差在鏡頭數；組員確認 5 視角原版就是這個 finetune |
| **參考答案暫用 `1103_smpl`，最終用 MAMMA** | MAMMA 還沒做好；`1103_smpl` 是訓練標註，會偏向模型，只能當暫時的答案和程式驗證用 |
| **MAMMA 由 ctchang 負責，不 fine-tune，不放進 git** | MAMMA 是 optimization 方法，直接用官方權重 |
| **驗證集推論（選 σ）先取消** | 會跟主要推論搶 GPU；σ 的選法待組員確認後再跑 |
| **drop_view 測試先不做** | 簡報的核心比較用不到；要約 18 GPU 小時。只有要證明 view dropout 有用時才需要 |
| **困難幀 = 參考答案加速度最高的 10%** | 加速度含骨盆移動，跳躍、跨步也算；門檻對整個測試集只算一次 |

## 4. 檔案位置

**模型權重（唯讀，不要改）**

| 模型 | 路徑 |
|---|---|
| 4 個 3 鏡頭模型 | `/train-data-5-hdd/chlin/TempAttn_HeatFormer_loss/outputs/runs/{baseline_v3,temporal_v3,smooth_v3,smooth_drop_v3}/best.pth` |
| 5 鏡頭 finetune | `/train-data-5-hdd/chenglin/heatformer_finetune/runs/ft_B_1103_v1/best.pth` |

**資料（唯讀）**

| 資料 | 路徑 |
|---|---|
| 裁切影像（stride 5，訓練和推論用） | `/train-data-5-hdd/chenglin/heatformer_finetune/crops_1103` |
| SMPL 標註（目前的參考答案） | `/train-data-5-hdd/clchen/badminton_dataset/1103_smpl` |
| 原始影片（每個 rally 每支鏡頭一個檔，1920×1200、50 fps） | `/train-data-5-hdd/clchen/badminton_dataset/raw/video/<match>/<rally>_<cam>.mp4` |
| 相機內外參（每幀） | `/train-data-5-hdd/clchen/badminton_dataset/0922_fullres/train/out_data/<match>/<rally>/<player>.npz` 的 `intrinsics`、`extrinsics` |
| 先前的 5 鏡頭結果（每一幀、世界座標） | `/train-data-5-hdd/chenglin/heatformer_finetune/results_1103/` |

**我們產生的（repo 外）**

| 內容 | 路徑 |
|---|---|
| 測試集推論結果 | `results/infer/{5view,baseline_v3,temporal_v3,smooth_v3,smooth_drop_v3}_all/<match>/<rally>_<player>.npz` |
| 推論腳本 | `results/infer/run_infer_v3.sh`、`run_infer_5view.sh`、`run_val_baseline_v3.sh`（驗證集，未執行） |
| 推論 log | `results/infer/logs/` |
| 完整評估輸出 | `results/eval/all5/`（`summary.csv`、`summary.md`、`per_frame.npz`、`args.json`） |
| 試跑（可刪） | `results/infer_trial/`、`results/eval_trial/` |

（`results/` = `/train-data-5-hdd/ctchang/final_project/results/`）

**repo 裡（`eval/c-metrics`）**

| 檔案 | 內容 |
|---|---|
| `eval_badminton.py` | 評估主程式 |
| `lib/eval/` | 指標、Gaussian 平滑、困難幀、參考答案來源 |
| `tools/plot_results.py` | 指標總覽圖、單一 rally 時間序列圖 |
| `tools/check_eval.py` | 用逐幀迴圈在真實資料上核對評估結果 |
| `tests/test_eval_metrics.py` | 14 個單元測試（只用 CPU） |
| `docs/evaluation.md`、`docs/eval_progress.md`、`docs/handoff_c.md` | 用法、結果、本文件 |
| `figures/metrics_ref1103.png` | 指標總覽圖（`*.png` 被 `.gitignore` 忽略，用 `git add -f` 加入） |

## 5. 目前結果（摘要）

詳見 [eval_progress.md](eval_progress.md)。參考答案 `1103_smpl`，24,440 幀：

| 模型 | MPJPE | PA-MPJPE | Accel Error |
|---|---:|---:|---:|
| 5view | 19.6 | 14.2 | 2582 |
| baseline_v3 | 22.2 | 16.4 | 2995 |
| temporal_v3 | 25.3 | 18.2 | 3412 |
| smooth_v3 | 24.8 | 17.9 | 2919 |
| smooth_drop_v3 | 26.1 | 18.5 | 3020 |
| baseline_v3 + Gaussian σ=0.5 | 21.8 | 16.5 | 2298 |

- 時序模型目前比 baseline 差，而且 214 個 rally／球員檔案**每一個**都較差（平均 +3.2 mm）。
- baseline_v3 和 temporal_v3 除了 attention，訓練設定也不同（隨機 2 幀 × 40,000 步 對 連續 8 幀 × 10,000 步、學習率下降時間不同）。訓練曲線上，相同步數下時序模型比較好。**可能是訓練設定造成的，還沒證實**，見 `eval_progress.md` §5。

## 6. MAMMA 調查結果

- **官方程式碼**：[cuevhv/mamma](https://github.com/cuevhv/mamma)（CVPR 2026），2026-06 公開推論和訓練程式；限非商業學術研究使用。
- **流程**：讀影片 → SAM + YOLO 切人 → 2D 關鍵點 → 多視角 SMPL-X 最佳化 → 視覺化。
- **需要下載的**：
  - MAMMA 權重：要在 mamma.is.tue.mpg.de 註冊帳號。
  - SMPL-X locked-head 模型：要在 smpl-x.is.tue.mpg.de 註冊帳號。
  - YOLO 和 SAM 2.1：公開下載。
- **環境**：Python 3.11、CUDA 12.4（驅動支援）；伺服器上沒有 conda/micromamba，要另外裝；硬碟剩約 281 GB。
- **輸入**：
  - 每支鏡頭一段影片，或一個影像資料夾。
  - 相機校正檔（YAML／JSON，含內參、外參、畸變）。
  - `--expected_subjects 2` 指定人數。
- **沒寫在文件裡、要讀程式碼確認的**：SMPL-X 輸出的檔名和格式、座標系、GPU 記憶體需求。
- **速度**：官方只說 4 鏡頭、30 幀約 5 分鐘。我們 10 支鏡頭、stride 5 約 1.2 萬幀，估計 35–70 GPU 小時；先跑 1 個 rally 實測再決定。
- **本機現有的不能用**：
  - `/train-data-5-hdd/yian/Multi_SMPL_0706`：別的研究，只用了 MAMMA 的資料集。
  - `/train-data-5-hdd/mengxuan/DART/data/smplx_lockedhead_20230207`：別人帳號下載的 SMPL-X 模型。
- **SMPL-X → SMPL 轉換檔**：`smplx2smpl_deftrafo_setup.pkl`，已在伺服器上。

**工作項目**：
1. 註冊帳號。
2. 建環境，放在 repo 外，例如 `/train-data-5-hdd/ctchang/MAMMA`。
3. 轉換相機校正和影片格式。
4. 先跑 1 個 rally：量速度和硬碟用量。
5. 跑整個測試集（stride 5）。
6. SMPL-X → SMPL → H36M 17 關節，轉到各相機座標，對應球員 0／1，對齊幀號。
7. 品質檢查：投影回影像，並跟 `1103_smpl` 比較。
8. 在 `lib/eval/reference.py` 實作 `mamma`，用 `--ref mamma` 重跑評估。

## 7. 待確認事項

| 問誰 | 問題 |
|---|---|
| clchen | 原始影片有沒有校正過畸變？畸變參數存在哪裡？（`out_data` 裡只有內外參） |
| clchen | `1103_smpl` 是怎麼產生的？用了幾支鏡頭？跟 `1026_smpl` 差在哪？ |
| 組員 | §2 標 \* 的 A／B 狀態是否正確 |
| 組員 | 是否跑「餵序列的 baseline」（`badminton_temporal.yaml` 設定、只把 `ATTENTION` 設成 False），需要時再把時序模型訓練到 40,000 步（`eval_progress.md` §5） |
| 組員 | drop_view 測試要不要做 |
| 組員 | Gaussian σ 是否在驗證集上選（要多跑 baseline_v3 的驗證集推論） |
| 組員 | 可否在 `lib/models/temporal.py` 加一個預設關閉的開關，用來取出 attention 權重 |
| 組員 | 是否同意擱置 causal、T 的 ablation 和 5 cam + attention |

## 8. 下一步（依優先順序）

1. **push `eval/c-metrics`**，讓組員看到評估程式和結果。
2. **MAMMA**（§6），先註冊帳號、問 clchen 畸變參數。
3. **Gaussian σ 改在驗證集上選**：`results/infer/run_val_baseline_v3.sh`，等組員同意。
4. **attention 權重視覺化**：等組員同意修改 `temporal.py`。
5. **mesh 視覺化**：挑有快速揮拍和跳躍的 rally，每一幀推論，只做影片、不算指標。
6. **組員跑完餵序列的 baseline（或重訓時序模型）後**：用同一套指令加一組 `--pred` 重新評估（見 `eval_progress.md` §7）。

## 9. 注意事項

- **環境**：系統沒有 `python`，要先 `source env.sh`。沒有 `gh`。
- **push**：這台機器沒有 GitHub 登入資訊，push 要用 personal access token。git 的使用者名稱和 email 只設定在這個 repo（`ctchang`）。
- **`infer_badminton.py`**：
  - 一定要帶 `--weights`，不然載入的是官方權重。
  - 3 鏡頭要帶 `DATASET.NUM_VIEWS 3 DATASET.VIEW_GROUPS "[[0,4,9],[1,5,8]]"`；5 鏡頭用 `configs/badminton_baseline.yaml` 的預設。
  - `--max_rallies` 預設只跑 2 個，全部要 `9999`。
  - 結果跑完才一次存檔，中途看不到輸出檔。
  - log 有緩衝，剛開始看起來像卡住。
- **速度**：四個推論同時跑在兩張卡上，baseline 約 4 小時、時序模型約 5–6 小時；5 鏡頭分兩張卡約 1.5 小時。
- **驗證集推論**：預設每個 rally 只取 5 幀，要加 `DATASET.SPLIT.VAL_PER_RALLY 0`。
- **`.gitignore` 忽略 `*.png`**：圖要用 `git add -f`。
- **GPU**：只用 0 和 1（2、3 沒有約定可以用）。
- **不要動的資料夾**：`/train-data-5-hdd/chlin/TempAttn_HeatFormer`、`/train-data-5-hdd/chenglin/...`；組員的 `TempAttn_HeatFormer_loss` 只讀。
