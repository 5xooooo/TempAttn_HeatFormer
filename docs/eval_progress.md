# 評估（C）進度與初步結果

更新：2026-11-25（加入 `control_v3`、`control_v5`）。評估程式的用法和指標定義見 [evaluation.md](evaluation.md)。

## 1. 進度

| 項目 | 狀態 | 說明 |
|---|---|---|
| 測試集推論 | ✅ | 5 個 3 鏡頭模型和 2 個 5 鏡頭模型（`ft_B_1103_v1`、`control_v5`），都用 `infer_badminton.py` 和 `crops_1103`（stride 5），格式相同 |
| 評估程式 | ✅ | MPJPE、PA-MPJPE、Accel、Accel Error、困難幀子集；共同影格、共同鏡頭 |
| 驗證評估程式 | ✅ | 16 個單元測試；`tools/check_eval.py` 在完整測試集上用逐幀迴圈重算，全部一致 |
| Gaussian 平滑對照組 | ⚠️ 暫定 | σ 目前在測試集上試 0.5 和 1，正式結果要改在驗證集上選 |
| 圖 | ✅ | 指標：`figures/metrics_ref1103.png`；訓練曲線：`figures/val_curves.png` |
| MAMMA 參考答案 | ✅ | 不需要另外跑：資料集的 `1103_smpl` 就是 MAMMA 的重建結果（組員確認） |
| 重建結果視覺化（mesh） | ⬜ | |
| attention 權重視覺化 | ⬜ | 需要在 `lib/models/temporal.py` 加一個預設關閉的開關，待討論 |

## 2. 評估設定

- **測試集**：`250111_1`、`250111_2`，107 個 rally × 2 位球員，共 214 個檔案。
- **參考答案**：`1103_smpl`，也就是資料集裡已經跑好的 MAMMA 重建（已轉成 SMPL），在推論輸出裡是 `gt_joints`。
- **影格**：`crops_1103` 的 stride 5（10 fps，間隔 0.1 秒），跟訓練一致。所有模型都在共同的 24,440 幀上評分。
- **鏡頭**：誤差是在各鏡頭的座標系裡算的，所以 5 鏡頭模型只在 3 鏡頭那幾支（球員 0：0、4、9；球員 1：1、5、8）上評分。
- **困難幀**：參考答案動作最快的 10%（2,393 幀），門檻對整個測試集只算一次。

## 3. 初步結果（參考答案：1103_smpl，即 MAMMA 重建）

![metrics](../figures/metrics_ref1103.png)

**怎麼讀這張圖**

- **兩排**：上排是全部幀（24,440 幀），下排是困難幀（參考答案動作最快的 10%，2,393 幀）。同一個模型在兩排的差距，代表它在快速動作上退步多少。
- **七列**：七個模型，訓練方式見下表。`5view`、`baseline_v3` 用隨機 2 幀 × 40,000 步訓練；其餘五個都用連續 8 幀 × 10,000 步。**要比 attention、平滑項、dropout 的效果，請跟 `control_v3` 比**；要比鏡頭數，請比 `control_v3` 和 `control_v5`。
- **四欄**：

| 欄 | 量什麼 | 怎麼看 |
|---|---|---|
| MPJPE | 扣掉骨盆後，每個關節離參考答案多遠 | 越低越好 |
| PA-MPJPE | 先把整個姿勢對齊參考答案（縮放、旋轉、平移），只看姿勢本身的誤差 | 越低越好 |
| Accel | 預測本身的加速度有多大，也就是有多抖 | **不是越低越好**：越接近虛線（參考答案自己的 Accel）越好。高於虛線代表比真實動作抖，低於虛線代表平滑過頭 |
| Accel Error | 每一幀、每個關節，預測和參考答案的**加速度向量相減**後的大小，再平均 | 越低越好。看的是加速、減速的時機和方向是否跟真實動作一致 |

- **Accel Error 不是 Accel 欄減掉虛線**：Accel 只看大小，Accel Error 逐幀、逐關節比較方向和大小，所以兩者的數字不能直接相減。例如 baseline_v3 的 Accel 比虛線多 748，Accel Error 卻是 2995。
- **一起看 Accel 和 Accel Error**：好的結果要 Accel 接近虛線、Accel Error 又低。只看 Accel 低可能是平滑過頭，快速動作被抹平。

**全部幀（24,440 幀）**

| 模型 | 鏡頭 | 訓練資料 | attention | MPJPE (mm) | PA-MPJPE (mm) | Accel (mm/s²) | Accel Error (mm/s²) |
|---|:-:|---|---|---:|---:|---:|---:|
| 5view（`ft_B_1103_v1`） | 5 | 隨機 2 幀 | ✗ | 19.6 | 14.2 | 5622 | 2582 |
| baseline_v3 | 3 | 隨機 2 幀 | ✗ | 22.2 | 16.4 | 5756 | 2995 |
| control_v5 | 5 | 連續 8 幀 | ✗ | 22.7 | 15.9 | 5791 | 2964 |
| control_v3 | 3 | 連續 8 幀 | ✗ | 25.7 | 18.3 | 6029 | 3453 |
| temporal_v3 | 3 | 連續 8 幀 | ✓ | 25.3 | 18.2 | 5996 | 3412 |
| smooth_v3 | 3 | 連續 8 幀 | ✓ + 平滑項 | 24.8 | 17.9 | 5553 | 2919 |
| smooth_drop_v3 | 3 | 連續 8 幀 | ✓ + 平滑項 + dropout | 26.1 | 18.5 | 5563 | 3020 |
| 參考答案自己的 Accel | | | | | | 5008 | |

**困難幀（2,393 幀）**

| 模型 | 鏡頭 | 訓練資料 | attention | MPJPE (mm) | PA-MPJPE (mm) | Accel (mm/s²) | Accel Error (mm/s²) |
|---|:-:|---|---|---:|---:|---:|---:|
| 5view（`ft_B_1103_v1`） | 5 | 隨機 2 幀 | ✗ | 23.9 | 17.4 | 9041 | 3644 |
| baseline_v3 | 3 | 隨機 2 幀 | ✗ | 27.0 | 20.0 | 9151 | 4150 |
| control_v5 | 5 | 連續 8 幀 | ✗ | 27.7 | 19.4 | 9306 | 4230 |
| control_v3 | 3 | 連續 8 幀 | ✗ | 31.0 | 22.0 | 9532 | 4812 |
| temporal_v3 | 3 | 連續 8 幀 | ✓ | 30.6 | 21.9 | 9492 | 4756 |
| smooth_v3 | 3 | 連續 8 幀 | ✓ + 平滑項 | 29.8 | 21.4 | 8855 | 4057 |
| smooth_drop_v3 | 3 | 連續 8 幀 | ✓ + 平滑項 + dropout | 31.5 | 22.2 | 8861 | 4212 |
| 參考答案自己的 Accel | | | | | | 8216 | |

MPJPE、PA-MPJPE、Accel Error 越低越好；Accel 越接近參考答案自己的 Accel 越好，太低代表平滑過頭。

**Gaussian 平滑對照組**（把 baseline_v3 的預測沿時間平滑，不是新模型，不在圖上）

| | 幀 | MPJPE | PA-MPJPE | Accel | Accel Error |
|---|---|---:|---:|---:|---:|
| σ=0.5 | 全部 | 21.8 | 16.5 | 4686 | 2298 |
| σ=1 | 全部 | 29.2 | 23.7 | 2882 | 2918 |
| σ=0.5 | 困難 | 27.1 | 20.9 | 7295 | 3338 |
| σ=1 | 困難 | 41.0 | 35.1 | 4042 | 5108 |

σ 是在測試集上試的，只能當參考。

## 4. 觀察

成對比較：先對每個 rally／球員檔案取平均，再看差值（前者 − 後者，負值代表前者較好）。「較好的檔案」是 214 個檔案中前者較好的比例；方括號是對檔案做 bootstrap 的 95% 信賴區間，只反映測試檔案的抽樣，**不包含訓練隨機性**。

| 比較（全部幀） | MPJPE 差 (mm) | 較好的檔案 | Accel Error 差 (mm/s²) | 較好的檔案 |
|---|---:|---:|---:|---:|
| temporal_v3 − control_v3（attention） | −0.38 [−0.42, −0.33] | 91% | −40 [−46, −33] | 85% |
| smooth_v3 − control_v3（attention + 平滑項） | −0.80 [−0.86, −0.74] | 96% | −511 [−528, −493] | 100% |
| smooth_drop_v3 − control_v3（再加 dropout） | +0.49 [+0.40, +0.59] | 21% | −413 [−430, −397] | 100% |
| control_v3 − control_v5（少 2 支鏡頭） | +2.92 [+2.75, +3.09] | 0% | +471 [+441, +502] | 0% |
| control_v3 − baseline_v3（訓練設定） | +3.55 [+3.44, +3.67] | 0% | +438 [+420, +456] | 0% |
| control_v5 − 5view（訓練設定） | +3.06 [+2.97, +3.16] | 0% | +370 [+357, +382] | 0% |

1. **之前「時序模型比 baseline 差 3 mm」來自訓練設定，不是 attention**。同樣沒有 attention，`control_v3` 比 `baseline_v3` 差 3.6 mm；設定相同時，加 attention 反而好約 0.4 mm（逐幀平均 25.7 → 25.3）。
2. **attention 的效果小，但在測試檔案間一致**：MPJPE 好 0.4 mm，PA-MPJPE 只好 0.1 mm，困難幀的 PA-MPJPE 沒有可分辨的差異（−0.04 [−0.12, +0.03]）。
3. **attention 加平滑項效果較明顯**：MPJPE 好約 0.9 mm（逐幀平均），Accel Error 少 534。
4. **少 2 支鏡頭的代價約 3.0 mm**（`control_v5` 22.7 → `control_v3` 25.7）。補回的比例（逐幀平均）：temporal_v3 約 13%，smooth_v3 約 29%。
5. **smooth_v3 的 Accel Error 略低於 5 鏡頭的 control_v5**（2919 對 2964；困難幀 4057 對 4230），但位置誤差仍較差，也仍高於舊設定的 5view（2582）。
6. **view dropout** 在 3 支鏡頭都在時位置較差。它的效果要用 `--drop_view` 才看得出來，還沒測。
7. **連續 8 幀的訓練設定本身較弱**：`baseline_v3`（22.2 mm）的 MPJPE 仍優於所有序列訓練的 3 鏡頭模型，`5view` 也優於 `control_v5`。
8. **簡單後處理**：baseline_v3 加 Gaussian σ=0.5 的 Accel Error（2298）低於所有模型，但困難幀的 PA-MPJPE 變差（20.0 → 20.9 mm）。

**注意**
- 每個設定**只訓練過一次**，attention 的 0.4 mm 可能落在換隨機種子的變動範圍內。
- **平滑項和 attention 的功勞分不開**：沒有「有平滑項、沒有 attention」的模型。
- 平滑項的訓練目標就是跟參考答案的加速度一致，所以 Accel Error 進步是預期中的。
- 參考答案 `1103_smpl`（MAMMA 重建）同時也是訓練標註，評分會偏向模型學到的標註風格。所有模型都受影響，解讀絕對數字時要記得。

## 5. 時序模型為什麼看起來變差（已用 control 釐清）

`baseline_v3` 和 `temporal_v3` 除了 attention，訓練設定也不同：

| 條件 | baseline_v3 | control_v3 | temporal_v3 |
|---|---|---|---|
| 時序 attention | 無 | 無 | 有 |
| 每步讀的資料 | 隨機 2 幀 | 連續 8 幀 | 連續 8 幀 |
| 更新次數 | 40,000 | 10,000 | 10,000 |
| 學習率 ×0.2 | 第 30,000 步 | 第 7,500 步 | 第 7,500 步 |
| 看過的影格總數 | 8 萬 | 8 萬 | 8 萬 |

組員訓練的 `control_v3` 跟 `temporal_v3` 的設定檔除了輸出路徑只差 `ATTENTION`；`control_v5` 跟 `control_v3` 只差鏡頭。驗證集 MPJPE（`outputs/runs/<模型>/log.csv`）：

| 訓練步數 | baseline_v3 | control_v3 | temporal_v3 |
|---:|---:|---:|---:|
| 2,000 | 35.1 | 33.3 | 32.9 |
| 4,000 | 31.2 | 31.0 | 30.1 |
| 6,000 | 30.0 | 27.8 | 27.5 |
| 8,000 | 28.7 | 25.2 | 25.1 |
| 10,000 | 27.6 | 24.6（結束） | 24.4（結束） |
| 40,000 | 21.0（結束） | — | — |

![validation curves](../figures/val_curves.png)

- `control_v3` 和 `temporal_v3` 用同一批驗證幀，曲線幾乎重疊；第 5,000 步時 temporal_v3 還較差（28.7 對 28.3）。
- **更正**：先前用「相同更新次數下時序模型領先 baseline」推測時序模組有用。`control_v3` 沒有 attention 也同樣領先，所以那個領先大多來自每步看 8 幀，不是 attention。（`baseline_v3` 的驗證幀不同，只能看趨勢。）
- 序列訓練為什麼較弱（更新次數少、或 8 幀彼此相似），目前的實驗還分不出來。

**還能不能繼續訓練**：可以。8 幀訓練的四個模型到第 10,000 步都還在下降（最後 1,000 步：control_v5 −0.35、control_v3 −0.14、temporal_v3 −0.20、smooth_v3 −0.25 mm），沒有看到驗證誤差回升。大部分進步發生在降學習率前後，之後變慢，所以延長時要**從頭訓練並把降學習率延後**（例如 20,000 步、第 15,000 步降；訓練程式不支援續訓），而且 control 和時序模型要一起延長才能比較。曲線間的差距一直很小，不能預期延長後 attention 的優勢會變大。

## 6. 下一步

1. **分開平滑項和 attention**：訓練「連續 8 幀 + 平滑項、不開 attention」，跟 smooth_v3 比（B 的工作，由組員決定）。
2. **多個隨機種子**：確認 attention 的 0.4 mm 是否超過訓練變動。
3. **改善序列訓練設定**：例如每步多段序列，或延長到 20,000 步（見 §5，control 和時序模型一起延長）。
4. **Gaussian σ 改在驗證集上選**（`DATASET.SPLIT.VAL_PER_RALLY 0`）。
5. **進一步分析時序模組**：attention 權重、各關節的誤差；drop_view 測試。
6. **mesh 視覺化**：挑有快速揮拍和跳躍的 rally。

## 7. 重現

推論結果和評估輸出放在 repo 外：`/train-data-5-hdd/ctchang/final_project/results/`（`infer/<模型>_all/`、`eval/all7/`）。推論腳本：`infer/run_infer_v3.sh`、`run_infer_5view.sh`、`run_infer_control.sh`。

```bash
R=/train-data-5-hdd/ctchang/final_project/results
P="5view=$R/infer/5view_all baseline_v3=$R/infer/baseline_v3_all control_v5=$R/infer/control_v5_all control_v3=$R/infer/control_v3_all
   temporal_v3=$R/infer/temporal_v3_all smooth_v3=$R/infer/smooth_v3_all smooth_drop_v3=$R/infer/smooth_drop_v3_all"
python eval_badminton.py --ref 1103 --out $R/eval/all7 --pred $P
python tools/check_eval.py --eval $R/eval/all7 --pred $P
python tools/compare_models.py --eval $R/eval/all7 --pair temporal_v3:control_v3 smooth_v3:control_v3 \
    smooth_drop_v3:control_v3 control_v3:control_v5 control_v3:baseline_v3 control_v5:5view      # §4 的成對比較
python tools/plot_results.py summary --eval $R/eval/all7 --out figures/metrics_ref1103.png
python tools/plot_results.py curves --runs /train-data-5-hdd/chlin/TempAttn_HeatFormer_loss/outputs/runs \
    --models baseline_v3 control_v5 control_v3 temporal_v3 smooth_v3 \
    --zoom control_v5 control_v3 temporal_v3 smooth_v3 --out figures/val_curves.png
```

Gaussian 對照組：在 `eval_badminton.py` 加 `--smooth baseline_v3:0.5 baseline_v3:1`（先前的輸出在 `eval/all5/`）。

權重：`control_v3`、`control_v5` 和其他 3 鏡頭模型在 `/train-data-5-hdd/chlin/TempAttn_HeatFormer_loss/outputs/runs/`；5view 是 `/train-data-5-hdd/chenglin/heatformer_finetune/runs/ft_B_1103_v1/best.pth`（`configs/badminton_baseline.yaml` 預設就是 5 鏡頭）。
