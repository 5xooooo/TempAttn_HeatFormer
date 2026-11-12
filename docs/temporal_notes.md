# Temporal attention：開發筆記

給組員的使用說明在 [temporal.md](temporal.md)。這份記錄探索結果、自行做的決定與理由、測試結果、記憶體與速度、已知問題與下一步。

日期：2026-11-12。測試機器：單張 RTX 3090（24 GB），torch 1.12，Python 3.8。

## 0. 結論

- 序列 Dataset、TemporalAttention、HeatFormerTemporal、fold / unfold、權重載入、config 都已實作，21 個測試全部通過。
- 恆等測試通過：載入官方權重、temporal 零初始化時，輸出與原版 HeatFormer 一致（相同 batch 切法下差異為 0）。
- Smoke run（B=1、V=5、T=8、50 iter 訓練 + 2 個 rally 推論）完成，用的是**真實羽球資料與官方 checkpoint**，沒有用假資料。
- 單張 3090 上，**訓練可行的最大 T 是 10**；T=16 訓練放不下，T=16 推論可以。

## 1. 探索結果

### 1.1 官方 repo

| 項目 | 內容 |
|---|---|
| 模型 | `lib/models/HeatFormer.py` 的 `HeatFormerEncoderDecoder`（用 GT 根關節定位）；`HeatFormer_pseudo_gt.py` 改用三角測量的偽 3D 定位 |
| `MODEL.QUERY_TYPE` | 3（`train_iter3.yaml`）。xc 由 decoder 輸出經 avgpool 得到，形狀 (B, V, C) |
| `MODEL.ITERS` | 3 |
| `MODEL.WITH_IMG` | True（預設值，yaml 沒寫）→ C = 1280（影像 ViT）+ 1024（HeatEncoder）= 2304 |
| `DATASET.NUM_VIEWS` | 官方 4；羽球用 5。fuser（`adafuse.py`）建構時綁定這個數字 |
| 資料增強 | 在各 Dataset 的 `__getitem__` 內：`multiview_h36m.py` 有 random view swap、flip、scale / rot（由 `SCALE_FACTOR`、`ROT_FACTOR`、`FLIP` 控制；官方 yaml 設為 0 / False） |
| checkpoint | `torch.save` 的 dict：`epoch`、`model`（1587 個 tensor）、`performance`、`optimizer`、`discriminator`、`optimizer_disc`。`model` 包含全部子模組（fuser 69.8M、img_backbone 630.9M、GCEstimator 39.5M、fuse_encoder 12.9M、Decoder 43.1M、pos_embed 53.1M、decpose / decshape、smpl buffers） |
| 梯度 | fuser、影像 ViT、GCEstimator 在 `torch.no_grad()` 內；HeatEncoder 在 `HM_PRETRAINED` 非空時也不算梯度。實際被訓練的是 Decoder、pos_embed、decpose_smpl、decshape_smpl |
| 路徑 | `lib/core/config.py` 把 `ROOT_DIR` 寫成 `<cwd>/HeatFormer`，SMPL 檔在 `<cwd>/HeatFormer/data/base_data` |

### 1.2 target dict（一個樣本，V = 視角數）

| key | shape | 說明 |
|---|---|---|
| `inp` | (V, 3, 384, 384) | 給 fuser 的 2D 姿態 backbone |
| `ad_inp` | (V, 3, 256, 256) | 給影像 ViT（forward 內裁成 256×192） |
| `trans_ad` | (V, 2, 3) | 原始畫面 → `ad_inp` 的仿射矩陣 |
| `aug_trans` | (V, 3, 3) | 原始畫面 → 96×96 heatmap 的仿射矩陣 |
| `camera_param` | `R` (V,3,3)、`t` (V,3)、`K` (V,3,3) | world → camera，公尺 |
| `joints_vis` | (V, 17) | forward 會改寫這個欄位 |
| `c_3d` | (V, 17, 3) | H36M 17 關節，各相機座標系 |
| `c_2d_trans` | (V, 17, 2) | GT 2D 關節在 384 裁切圖上的座標 |
| `pose_c` | (V, 72) | axis-angle，前 3 維是該相機座標系下的全身朝向 |
| `shape_c` | (V, 10) | beta |
| `verts` | (V, 6890, 3) | 不含平移 |

### 1.3 羽球資料

官方 repo 沒有羽球 Dataset。本機有先前 fine-tune 用的 Dataset 與裁切好的資料（`<match>/<rally>_<player>.npz` + `.pack`，由 0922_fullres 影像與 1103_smpl GT 產生），所以把那個逐幀 Dataset 移植成 `lib/dataset/badminton.py`，**測試與 smoke run 都接上了真實資料**。檔案格式寫在 `lib/dataset/badminton.py` 開頭。

- 31 場比賽有資料；每個 rally 兩位球員各一組檔案。球員 0 的檔案是相機 0,2,4,7,9，球員 1 是 1,3,5,6,8。
- **裁切資料是每 5 幀取 1 幀**（npz 的 `stride` = 5）。
- 另外提供 `FakeBadmintonDataset`（隨機 tensor，shape 與真實 target 相同、相機幾何合理），`DATASET.BADMINTON_FAKE: True` 或測試時沒設 `BADMINTON_CROPS_ROOT` 就會用它。

## 2. 自行做的決定與理由

| # | 決定 | 理由 |
|---|---|---|
| 1 | origin 用 SSH（`git@github.com:5xooooo/TempAttn_HeatFormer.git`），不是給的 HTTPS 網址 | 這台機器沒有 HTTPS 憑證，只有 SSH key 能通過驗證。同一個 repo |
| 2 | 官方的 `master` 推到 `origin/main`（未修改，唯一一次 push main） | 官方預設 branch 叫 master，任務指定 main |
| 3 | 把官方 repo 裡被追蹤的 `__pycache__/*.pyc` 移出版本控制 | 一執行就會變成「已修改」，會混進每個 commit |
| 4 | `HeatFormerTemporal.forward` 是原版 forward 的複製再修改，不改 `HeatFormer.py` | 插入點在 forward 中間，要不動原檔只能複製。代價：官方 forward 若更新要手動同步 |
| 5 | 凍結模組（fuser、影像 ViT、GCEstimator、凍結時的 HeatEncoder）**分批執行**：fuser 一次 `FUSER_CHUNK`=2 幀，其餘一次 `IMAGE_CHUNK`=20 張圖 | fuser 的 epipolar fusion 每幀要約 3.5 GB，16 幀一次進去直接 OOM。沒有改 fuser，只是分批呼叫 |
| 6 | `HeatFormerTemporal.train()` 讓上述凍結模組**維持 eval 模式** | 分批要和整批結果相同，BatchNorm 不能用 batch 統計；而且原版 Trainer 的 `model.train()` 會讓凍結 backbone 的 BN 統計值被改寫。只影響新 class，原版不變 |
| 7 | 新增 `MODEL.TEMPORAL.ALIGN`：`gt`（預設，同 `HeatFormer.py`）/ `pgt`（同 `HeatFormer_pseudo_gt.py`） | `gt` 會用到 GT 根關節位置；沒有 GT 的推論需要 `pgt`。只多幾行 |
| 8 | `seq_len=None` 或 1 時 temporal 直接回傳輸入 | 讓同一個模型也能逐幀跑 |
| 9 | 視窗在「同一個 rally、同一位球員、幀間隔固定」的區段內切；中間有缺幀就斷開 | 有些幀因關節出畫面被濾掉，跨過缺口的視窗時間間隔不一致 |
| 10 | `WINDOW_STRIDE` 以「保留下來的幀」為單位，不是影片幀號 | 資料本身每 5 幀取 1 幀 |
| 11 | `USE_VIEWS` 是單一清單；檔案的相機不包含全部 `USE_VIEWS` 就略過 | 指定用 0,2,4,7,9，所以只會用到球員 0 |
| 12 | Split：TEST = `250111_1`、`250111_2`（1103 資料集原本的 test）；VAL = `250216_1`、`250216_2`、`250216_4`；其餘 26 場是 TRAIN | 1103 只有 train / test，沒有 val，所以從 train 拿同一天的 3 場當 val。**沒有驗證 val 與 train 是否有共同選手** |
| 13 | `fold_time` 不處理 `target['meta']` | meta 裡的 `view_ids` 是 (B, V)，沒有時間軸 |
| 14 | `unfold_time(x, T, n_view=V)` 多一個參數 | 模型輸出是 (B·T·V, ...)，要還原成 (B, T, V, ...) |
| 15 | 推論時重疊的幀，取「該幀最靠近視窗中央」的那個視窗的結果 | 最簡單、結果確定；視窗邊緣的幀看到的時間脈絡最少 |
| 16 | 沒改 `train.py`；smoke run 用 `tools/smoke_temporal.py` 直接呼叫 `Trainer.train` | `train.py` 會讀本機沒有的分散權重檔（`img_vit.pth.tar` 等），而且訓練流程由 B 負責 |
| 17 | 路徑用環境變數：`HEATFORMER_ROOT_DIR`、`HEATFORMER_BASE_DATA_DIR`、`BADMINTON_CROPS_ROOT`、`HEATFORMER_CKPT`；後兩個也可以寫在 config | 不寫死；前兩個不設時與官方行為完全相同 |
| 18 | 測試用 `unittest` | 現有 venv 沒有 pytest，不想動別的專案的環境。pytest 也能直接跑這些檔案 |
| 19 | temporal 不加 dropout、不加 FFN | 先求跑通，且恆等測試最單純 |

## 3. 測試結果

指令見 [temporal.md](temporal.md)。兩種設定都跑過：

| 設定 | 結果 |
|---|---|
| 真實資料 + 官方 `model_best_iter3` | 21 個測試全過 |
| 假資料 + 隨機權重 | 20 過、1 個略過（讀真實 checkpoint 檔的測試） |

**恆等測試**（T=16、V=5，官方權重，真實資料，每次迭代都比對 pose、betas、cam、verts、regress_joints）：

- 兩個模型用相同的 batch 切法（各自每次吃同樣 2 幀，temporal 以 T=2 作用）：最大差異 **0**。
- temporal 模型一次吃 16 幀、原版每次 2 幀（原版的 fuser 放不下 16 幀）：`torch.allclose(atol=1e-5)` 通過。最大絕對差：pose 1.9e-5、betas 2.6e-6、cam 3.6e-7、verts 7.8e-7。pose 是未正規化的 rot6d，數值最大到 37，1.9e-5 是浮點誤差（batch 大小不同造成），不是 temporal 造成的。
- 反向檢查：把升維層改成非零，輸出就和原版不同；`seq_len=1` 又變回相同。

**其他**：權重載入的 missing keys 剛好是 11 個 `temporal.*`、沒有 unexpected keys；少一個權重或多一個不認識的權重都會 assert。SMPL_orig（`batch_size=64`）一次算 80 個身體正常，結果等於分兩批 40 個（所有參數都由呼叫端傳入，`batch_size` 只影響預設參數，不需要修）。原版 class 在 `TEMPORAL.ENABLE=False` 下經 `Trainer` 跑 train + validate + evaluate 正常。

## 4. Smoke run、GPU 記憶體與速度

`tools/smoke_temporal.py`：經 `Trainer.train` 訓練，然後對 test 的 rally 做序列推論。訓練 lr 1e-5、B=1、V=5，Decoder / pos_embed / decpose / decshape / temporal 一起更新。

| T | 每 iter 影像數 | 訓練 | 訓練記憶體峰值（allocated / reserved） | 每 iter 秒數 |
|---|---|---|---|---|
| 8 | 40 | 50 iter 完成 | 16.3 / 21.1 GB | 3.2 |
| 10 | 50 | 6 iter 完成 | 19.3 / 21.5 GB | 4.0 |
| 11 | 55 | OOM | — | — |
| 12 | 60 | OOM | — | — |
| 16 | 80 | OOM | — | — |

- T=11 的 OOM 來自奇數：最後一個 fuser 分批變成 3 幀（fuser 不能只吃 1 幀），那一批要 6.7 GB 的連續空間。
- 記憶體主要花在 decoder 的反向傳播（每幀約 1.5 GB：960 個 query token × 960 個 context token、3 次迭代），不是 temporal 模組（3.45M 參數）。

T=8、50 iter 的結果：

- loss 全部是有限值。每個 iter 是不同的視窗，所以單看頭尾沒有意義；前 10 個 iter 平均 3.55，後 10 個平均 2.55。
- temporal 的 11 個 tensor 全部有更新（最大變化量約 2e-4 ~ 4e-4）。
- 推論 2 個 rally（`250111_1/1_01_00` 85 幀、`250111_1/1_01_01` 233 幀），結果存在 `outputs/smoke/T8/infer/`。每個欄位都檢查過：沒有 NaN、每幀不同、旋轉矩陣正交、`joints + transl` 的根關節與 GT 根關節重合。

推論（`torch.no_grad`）：

| T | 每視窗秒數 | 記憶體峰值 |
|---|---|---|
| 8 | 2.9 | 10.9 GB |
| 16 | 6.2 | 9.8 GB |

推論誤差（只是確認數字合理，**不是正式評估**：只有 1～2 個 rally，權重只訓練了 50 iter）：

| 權重 | 對齊 | rally 數 | MPJPE | PA-MPJPE |
|---|---|---|---|---|
| 官方權重 + 3 iter | gt | 1 | 79.0 mm | 34.5 mm |
| 官方權重 + 50 iter（T=8） | gt | 2 | 41.9 mm | 26.7 mm |
| 同上，T=16 推論 | gt | 1 | 41.4 mm | 26.6 mm |
| 同上，T=16 推論 | pgt | 1 | 57.6 mm | 33.5 mm |
| 官方權重（temporal 為恆等） | pgt | 1 | 104.4 mm | 42.7 mm |

## 5. 已知問題

1. **T=16 無法在單張 3090 上訓練**，目前上限是 T=10。
2. **資料是每 5 幀取 1 幀**，所以「連續 T 幀」是連續的取樣幀；T=16 涵蓋 80 個影片幀。要真正逐幀連續，需要用 stride 1 重新裁切。
3. **只有球員 0**（相機 0,2,4,7,9）。球員 1 在另一組相機，照規格沒有納入。
4. 長度不足 T 的 rally 被略過，推論也一樣。T=16 時 train 1746 個 rally 略過 40 個、val 157 略過 7、test 107 略過 8；T=8 時幾乎沒有。
5. fuser 不能處理只有 1 幀的 batch（官方程式的 `.squeeze()`），所以 B·T 至少要 2；T 是奇數時最後一批是 3 幀，比較吃記憶體。
6. `ALIGN: gt` 在推論時用了 GT 的根關節位置（官方 `HeatFormer.py` 的做法）。`pgt` 不需要 GT，但目前只在 QUERY_TYPE 3 驗證過；官方 `HeatFormer_pseudo_gt.py` 的 QUERY_TYPE 1 分支和 `HeatFormer.py` 不同，這裡照的是 `HeatFormer.py`。
7. Val 的 3 場比賽與 train 是否有共同選手沒有確認。
8. `Trainer.validate` 在 `EVAL_DATASETS: 'badminton'` 時只算 MPJPE、PA-MPJPE，不算 MPVPE（原程式只在 `'h36m'` 時收集 GT 頂點）。
9. `Trainer` 會更新所有拿得到梯度的參數（Decoder、pos_embed、兩個 head、temporal）。要不要凍結 Decoder、temporal 要不要用不同的 learning rate，還沒有做。
10. `HeatFormerTemporal.forward` 是複製來的，官方 forward 之後若有修改不會自動跟上。
11. 讀真實資料集時要載入全部 npz，建一個 split 的 Dataset 約 10～40 秒。

## 6. 下一步建議

- **讓 T=16 能訓練**（擇一或合併）：凍結 Decoder、只訓練 temporal 與兩個 head（跨迭代的梯度只經過 pose / betas 的累加，Decoder 不需要建反向圖，記憶體會大幅下降）；混合精度；只對最後一次迭代做反向傳播。
- 決定是否用 stride 1 重新裁切資料，以及是否把球員 1 納入（需要讓 `USE_VIEWS` 依球員切換）。
- 訓練流程（B）：frozen / lr 分組、驗證指標、checkpoint 儲存格式。`tools/smoke_temporal.py` 存的 `trained_params.pth` 只是「有變動的 tensor」，可當參考。
- 評估（C）：`infer_badminton.py` 的輸出已含逐幀逐視角的預測與 GT 關節；時間平滑度（加速度誤差、jitter）還沒有算。
- ablation 開關、資料增強（整段序列共用同一組增強參數）之後再加。

## 7. 後續（同日稍晚）：config 拆分與訓練入口

PR #1 合併後補上的部分。

- `asset/train_badminton_temporal.yaml` 改名為 `configs/badminton_temporal.yaml`，`SEQ_LEN` 從 16 改為 8（16 在單張 3090 上訓練不了，範例 config 應該要能直接跑）、`WINDOW_STRIDE` 8 → 4。
- 新增 `configs/badminton_baseline.yaml`：與上面只差 `TEMPORAL.ENABLE: False`、`BATCH_SIZE: 2`。**只拆成兩組**：一組原版、一組 temporal；其他差異（T、lr、ALIGN）用命令列覆寫，正式實驗再另存 yaml。原版不 fine-tune的對照不需要訓練，直接讀官方 checkpoint 推論。
- 新增 `train_badminton.py`（step 計數、從官方 checkpoint 出發、loss 組合同 `Trainer`、checkpoint 只存有訓練的 tensor）。沒有用官方 `train.py`，因為它會讀本機沒有的分散權重檔，而且是 epoch 制（T=8 一個 epoch 約 21 小時，不適合中途驗證）。
- `infer_badminton.py` 在 `TEMPORAL.ENABLE: False` 時改成逐幀跑原版模型，輸出格式與序列模式相同（`transl` 自行計算），所以兩種模型用同一套評估。
- 驗證：官方權重下，baseline 逐幀推論與 temporal（恆等）序列推論在同一個 rally 上的差異 < 2e-5（rot6d），MPJPE 都是 97.4 mm。兩份 yaml 各跑 4 步訓練 + 2 次驗證 + 存檔，`--weights` 能載回 `best.pth`。
- 已知：訓練入口用的凍結策略是「凍結模組維持 eval」，官方 `Trainer` 是 `model.train()` 全開（BatchNorm 統計會被改寫）；兩份 yaml 用同一策略，比較仍公平。smplx 層的佔位參數（`smpl.*`）不列入訓練。
- 目錄調整：我們的 yaml 放 `configs/`（官方 `config.py` 的 `--cfg` 預設值本來就是 `./configs/config.yaml`，`asset/` 只是官方把範例跟圖片放在一起），訓練／推論入口放 repo 根目錄，與官方 `train.py`、`eval.py` 並列；`tools/` 只留開發用的 smoke run。
