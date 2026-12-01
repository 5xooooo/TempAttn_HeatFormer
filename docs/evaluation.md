# 評估（C）

在測試集上比較各模型的重建結果和參考答案。所有模型都在**同一批影格**上計算，指標的定義也完全相同。

## 1. 流程

```
infer_badminton.py（每個模型各跑一次）
        │  <out>/<match>/<rally>_<player>.npz
        ▼
eval_badminton.py ── 參考答案（lib/eval/reference.py）
        │  summary.csv / summary.md / per_frame.npz
        ▼
tools/plot_results.py ── figures/*.png
```

## 2. 指令

先 `source env.sh`，所有指令都從 repo 根目錄執行。

```bash
R=/train-data-5-hdd/ctchang/final_project/results

# 評估：四個 3 鏡頭模型，加上 baseline_v3 的 Gaussian 平滑對照組
python eval_badminton.py --ref 1103 --out $R/eval/v3 \
    --pred baseline_v3=$R/infer/baseline_v3_all temporal_v3=$R/infer/temporal_v3_all \
           smooth_v3=$R/infer/smooth_v3_all smooth_drop_v3=$R/infer/smooth_drop_v3_all \
    --smooth baseline_v3:<sigma>

# 圖表
python tools/plot_results.py summary  --eval $R/eval/v3 --out figures/metrics.png
python tools/plot_results.py timeline --eval $R/eval/v3 --key 250111_1/1_01_00_0 \
    --pred baseline_v3=$R/infer/baseline_v3_all temporal_v3=$R/infer/temporal_v3_all \
    --out figures/timeline_1_01_00_0.png

# 測試（只用 CPU，不需要資料）
CUDA_VISIBLE_DEVICES= python -m unittest discover -s tests -p 'test_eval_metrics.py' -v
```

推論的指令與注意事項見組員的 `HANDOFF.md` §6。推論結果和評估輸出都放在 repo 外的 `results/`，不進 git；只有最後的圖表放在 `figures/`。

## 3. 指標

輸入都是 H36M 17 個關節、各相機座標系（公尺）。每一幀先在每個鏡頭上計算，再對鏡頭取平均，最後對所有影格取平均。

| 指標 | 定義 | 單位 |
|---|---|---|
| MPJPE | 扣掉根關節（骨盆）後，預測和參考答案的關節距離平均 | mm |
| PA-MPJPE | 先用 Procrustes（縮放、旋轉、平移）把預測對齊參考答案，再算 MPJPE | mm |
| Accel | 預測的關節加速度大小平均（扣掉根關節），反映抖動程度。跟參考答案自己的 Accel 比較，越接近越好 | mm/s² |
| Accel Error | 預測的加速度和參考答案的加速度相減後的大小平均（扣掉根關節） | mm/s² |

- **為什麼扣掉根關節**：推論時骨盆位置來自凍結的三角測量，每個模型都一樣，所以只有扣掉根關節後的誤差能反映模型之間的差異。MPJPE 和 PA-MPJPE 的算法跟 `infer_badminton.py` 存的 `mpjpe_mm`、`pa_mpjpe_mm` 相同，數字一致。
- **加速度**：用連續三個樣本的二階差分 `(x[t-1] - 2x[t] + x[t+1]) / dt²`。裁切資料每 5 幀取 1 幀，影片是 50 fps，所以 `dt = 0.1 s`。只有前後樣本都存在、間隔相同時才有定義；rally 的頭尾和影格中斷處的值是 NaN，不列入平均。
- **共同影格**：時序模型會跳過長度不到 `SEQ_LEN` 的 rally，baseline 不會。評估只用所有模型都有的影格。
- **共同鏡頭**：誤差是在各鏡頭的座標系裡算的，所以所有模型只在大家都有的鏡頭上評分。5 鏡頭模型和 3 鏡頭模型一起評估時，只用 3 鏡頭那幾支（球員 0：0、4、9；球員 1：1、5、8），5 鏡頭多出來的鏡頭不列入平均。
- **影格間隔**：所有指標都在 `crops_1103` 的 stride 5 影格上計算（10 fps，間隔 0.1 秒），跟訓練一致。

## 4. 困難幀子集

用參考答案的關節加速度大小（**含**根關節的移動，所以跳躍、跨步也算）當作每一幀的動作分數，取整個測試集分數最高的 10%（`--hard_frac`）。門檻對整個測試集只算一次，不是每個 rally 各取 10%。

## 5. Gaussian 平滑對照組

把模型的預測關節沿時間軸做 Gaussian 平滑（`--smooth NAME:SIGMA`），用來回答「時序模組是否比單純的後處理平滑更好」。

- σ 的單位是樣本（1 個樣本 = 0.1 秒）。
- 只在連續的影格內平滑，不跨越中斷處。
- **σ 的選法待決定**。建議在驗證集上選定後固定，不拿測試集來挑。若採用，驗證集推論要加 `DATASET.SPLIT.VAL_PER_RALLY 0`，否則每個 rally 只取 5 幀，沒有連續的影格。
- `--smooth` 可以重複多次（例如 `baseline_v3:0.25 baseline_v3:0.5 baseline_v3:1`），一次比較多個 σ。

## 6. 參考答案

`lib/eval/reference.py` 的 `SOURCES` 決定參考答案的來源：

| 來源 | 內容 |
|---|---|
| `1103` | `1103_smpl`：資料集裡已經跑好的 MAMMA 最佳化重建（已轉成 SMPL），也就是推論輸出裡的 `gt_joints` |

`1103_smpl` 就是簡報裡「跟 optimization 方法比較」的那個重建結果，不需要另外跑 MAMMA。

**解讀時要注意**：模型都是在 `1103_smpl` 上 fine-tune 的，參考答案同時也是訓練標註，評分會偏向模型學到的標註風格。這是實驗設計本身的性質，報告時要說明。

## 7. 輸出檔案

| 檔案 | 內容 |
|---|---|
| `summary.csv`、`summary.md` | 每個模型 × 子集（all / hard）一列，另有參考答案自己的 Accel |
| `per_frame.npz` | 每一幀的 `match`、`rally`、`player`、`frame`、`score`（動作分數）、`hard`，以及 `<模型>/<指標>` |
| `args.json` | 執行時的參數 |

## 8. 程式位置

| 檔案 | 內容 |
|---|---|
| `eval_badminton.py` | 主程式：讀推論結果、找共同影格、算指標、輸出表格 |
| `lib/eval/metrics.py` | MPJPE、PA-MPJPE、Accel、Accel Error，影格中斷處理 |
| `lib/eval/smoothing.py` | Gaussian 平滑 |
| `lib/eval/hard_frames.py` | 困難幀子集 |
| `lib/eval/reference.py` | 參考答案來源 |
| `tools/plot_results.py` | 圖表 |
| `tools/compare_models.py` | 兩兩比較模型：逐檔案的差距、信賴區間、較好的檔案比例 |
| `tests/test_eval_metrics.py` | 用已知答案的例子驗證以上程式 |
