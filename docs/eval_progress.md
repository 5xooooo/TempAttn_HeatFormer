# 評估（C）進度與結果

更新：2026-12-01（加入第二批 5 個模型，共 12 個）。評估程式的用法和指標定義見 [evaluation.md](evaluation.md)。

## 1. 進度

| 項目 | 狀態 | 說明 |
|---|---|---|
| 測試集推論 | ✅ | 12 個模型（§2），都用 `infer_badminton.py` 和 `crops_1103`（stride 5），格式相同 |
| 評估程式 | ✅ | MPJPE、PA-MPJPE、Accel、Accel Error、困難幀子集；共同影格、共同鏡頭 |
| 驗證評估程式 | ✅ | 16 個單元測試；`tools/check_eval.py` 在完整測試集上用逐幀迴圈重算 12 個模型，全部一致 |
| 成對比較 | ✅ | `tools/compare_models.py`：逐檔案差值、信賴區間、較好的檔案比例 |
| Gaussian 平滑對照組 | ⚠️ 暫定 | σ 在測試集上試 0.5 和 1，正式結果要改在驗證集上選 |
| 圖 | ✅ | 指標：`figures/metrics_official_init.png`、`figures/metrics_from_baseline.png`；訓練曲線：`figures/val_curves_official_init.png`、`figures/val_curves_from_baseline.png` |
| MAMMA 參考答案 | ✅ | 不需要另外跑：資料集的 `1103_smpl` 就是 MAMMA 的重建結果（組員確認） |
| 重建結果視覺化（mesh） | ⬜ | |
| attention 權重視覺化 | ⬜ | 需要在 `lib/models/temporal.py` 加一個預設關閉的開關，待討論 |

## 2. 評估設定與模型

- **測試集**：`250111_1`、`250111_2`，107 個 rally × 2 位球員，共 214 個檔案。
- **參考答案**：`1103_smpl`，也就是資料集裡已經跑好的 MAMMA 重建（已轉成 SMPL），在推論輸出裡是 `gt_joints`。
- **影格**：`crops_1103` 的 stride 5（10 fps，間隔 0.1 秒），跟訓練一致。所有模型都在共同的 24,440 幀上評分。
- **鏡頭**：誤差是在各鏡頭的座標系裡算的，所以 5 鏡頭模型只在 3 鏡頭那幾支（球員 0：0、4、9；球員 1：1、5、8）上評分。
- **困難幀**：參考答案動作最快的 10%（2,393 幀），門檻對整個測試集只算一次。

**12 個模型**（訓練由組員進行，權重在 `/train-data-5-hdd/chlin/TempAttn_HeatFormer_loss/outputs/runs/`；5view 在 `/train-data-5-hdd/chenglin/heatformer_finetune/runs/ft_B_1103_v1/`）

| 組 | 模型 | 鏡頭 | 起點 | 訓練資料 × 步數 | attention | 平滑項 |
|---|---|:-:|---|---|:-:|:-:|
| 舊設定 | 5view（`ft_B_1103_v1`） | 5 | 官方權重 | 隨機 2 幀 × 40,000 | ✗ | — |
| 舊設定 | baseline_v3 | 3 | 官方權重 | 隨機 2 幀 × 40,000 | ✗ | — |
| A | control_v5 | 5 | 官方權重 | 連續 8 幀 × 10,000 | ✗ | — |
| A | control_v3 | 3 | 官方權重 | 連續 8 幀 × 10,000 | ✗ | — |
| A | temporal_v3 | 3 | 官方權重 | 連續 8 幀 × 10,000 | ✓ | — |
| A | control_smooth_v3 | 3 | 官方權重 | 連續 8 幀 × 10,000 | ✗ | 5 |
| A | smooth_v3 | 3 | 官方權重 | 連續 8 幀 × 10,000 | ✓ | 5 |
| B | initb_smooth_v3 | 3 | baseline_v3 | 連續 8 幀 × 10,000 | ✗ | 5 |
| B | initb_temporal_smooth_v3 | 3 | baseline_v3 | 連續 8 幀 × 10,000 | ✓ | 5 |
| B | initb_temporal_lr10_v3 | 3 | baseline_v3 | 連續 8 幀 × 10,000 | ✓（學習率 ×10） | 5 |
| B | initb_smooth20_v3 † | 3 | baseline_v3 | 連續 8 幀 × 10,000 | ✗ | 20 |
| 附錄 | smooth_drop_v3 | 3 | 官方權重 | 連續 8 幀 × 10,000 | ✓ | 5，加 view dropout |

- 8 幀訓練的模型都在第 7,500 步把學習率 ×0.2；舊設定在第 30,000 步。
- **只比同一組裡的模型**：A 組的起點和訓練設定都相同，只差 attention、平滑項或鏡頭；B 組都從 `baseline_v3` 接著訓練，總共訓練了 4 萬 + 1 萬步，比 `baseline_v3` 多，跟它比時進步可能只是訓練得比較久。
- † `initb_smooth20_v3` 的 `best.pth` 停在第 0 步，也就是 `baseline_v3` 本身：訓練程式只在驗證集 PA-MPJPE 比之前更好時才存 `best.pth`，而這組一直沒有超過起點（第 0 步 15.56，最後 15.58 mm）。所以這組用 `last.pth`（第 10,000 步）推論；其他模型都用 `best.pth`，而且都是最後一步存的。

## 3. 結果（參考答案：1103_smpl，即 MAMMA 重建）

**怎麼讀這兩張圖**

- **兩排**：上排是全部幀（24,440 幀），下排是困難幀（參考答案動作最快的 10%，2,393 幀）。同一個模型在兩排的差距，代表它在快速動作上退步多少。
- **顏色代表角色**：藍／紫是 5 鏡頭，橘／綠是沒有 attention、沒有平滑項的 3 鏡頭，紅是只有平滑項，黃是 attention + 平滑項。同一張圖裡不會有兩個模型同色。
- **四欄**：

| 欄 | 量什麼 | 怎麼看 |
|---|---|---|
| MPJPE | 扣掉骨盆後，每個關節離參考答案多遠 | 越低越好 |
| PA-MPJPE | 先把整個姿勢對齊參考答案（縮放、旋轉、平移），只看姿勢本身的誤差 | 越低越好 |
| Accel | 預測本身的加速度有多大，也就是有多抖 | **不是越低越好**：越接近虛線（參考答案自己的 Accel）越好。高於虛線代表比真實動作抖，低於虛線代表平滑過頭 |
| Accel Error | 每一幀、每個關節，預測和參考答案的**加速度向量相減**後的大小，再平均 | 越低越好。看的是加速、減速的時機和方向是否跟真實動作一致 |

- **Accel Error 不是 Accel 欄減掉虛線**：Accel 只看大小，Accel Error 逐幀、逐關節比較方向和大小，所以兩者的數字不能直接相減。例如 baseline_v3 的 Accel 比虛線多 748，Accel Error 卻是 2995。
- **一起看 Accel 和 Accel Error**：好的結果要 Accel 接近虛線、Accel Error 又低。只看 Accel 低可能是平滑過頭，快速動作被抹平。

### 圖 A：同樣訓練設定，attention × 平滑項

![A](../figures/metrics_official_init.png)

| | 沒有平滑項 | 有平滑項 |
|---|---|---|
| 沒有 attention | control_v3：25.7 mm／3453 | control_smooth_v3：25.2／2962 |
| 有 attention | temporal_v3：25.3／3412 | smooth_v3：24.8／2919 |

（MPJPE／Accel Error；5 鏡頭的 control_v5 是 22.7／2964）

### 圖 B：從 baseline_v3 接著訓練

![B](../figures/metrics_from_baseline.png)

### 完整數字

**全部幀（24,440 幀）**

| 模型 | 組 | MPJPE (mm) | PA-MPJPE (mm) | Accel (mm/s²) | Accel Error (mm/s²) |
|---|:-:|---:|---:|---:|---:|
| 5view | 舊 | 19.6 | 14.2 | 5622 | 2582 |
| baseline_v3 | 舊 | 22.2 | 16.4 | 5756 | 2995 |
| control_v5 | A | 22.7 | 15.9 | 5791 | 2964 |
| control_v3 | A | 25.7 | 18.3 | 6029 | 3453 |
| temporal_v3 | A | 25.3 | 18.2 | 5996 | 3412 |
| control_smooth_v3 | A | 25.2 | 18.0 | 5600 | 2962 |
| smooth_v3 | A | 24.8 | 17.9 | 5553 | 2919 |
| initb_smooth_v3 | B | 21.5 | 15.7 | 5481 | 2607 |
| initb_temporal_smooth_v3 | B | 21.1 | 15.6 | 5422 | 2571 |
| initb_temporal_lr10_v3 | B | 21.2 | 15.6 | 5446 | 2589 |
| initb_smooth20_v3 | B | 23.1 | 16.6 | 5251 | 2401 |
| smooth_drop_v3 | 附錄 | 26.1 | 18.5 | 5563 | 3020 |
| 參考答案自己的 Accel | | | | 5008 | |

**困難幀（2,393 幀）**

| 模型 | 組 | MPJPE (mm) | PA-MPJPE (mm) | Accel (mm/s²) | Accel Error (mm/s²) |
|---|:-:|---:|---:|---:|---:|
| 5view | 舊 | 23.9 | 17.4 | 9041 | 3644 |
| baseline_v3 | 舊 | 27.0 | 20.0 | 9151 | 4150 |
| control_v5 | A | 27.7 | 19.4 | 9306 | 4230 |
| control_v3 | A | 31.0 | 22.0 | 9532 | 4812 |
| temporal_v3 | A | 30.6 | 21.9 | 9492 | 4756 |
| control_smooth_v3 | A | 30.2 | 21.5 | 8897 | 4126 |
| smooth_v3 | A | 29.8 | 21.4 | 8855 | 4057 |
| initb_smooth_v3 | B | 25.6 | 18.7 | 8757 | 3577 |
| initb_temporal_smooth_v3 | B | 25.2 | 18.7 | 8680 | 3531 |
| initb_temporal_lr10_v3 | B | 25.4 | 18.7 | 8711 | 3555 |
| initb_smooth20_v3 | B | 27.3 | 19.7 | 8445 | 3308 |
| smooth_drop_v3 | 附錄 | 31.5 | 22.2 | 8861 | 4212 |
| 參考答案自己的 Accel | | | | 8216 | |

**Gaussian 平滑對照組**（把 baseline_v3 的預測沿時間平滑，不是新模型，不在圖上；數字來自 `eval/all5`）

| | 幀 | MPJPE | PA-MPJPE | Accel | Accel Error |
|---|---|---:|---:|---:|---:|
| σ=0.5 | 全部 | 21.8 | 16.5 | 4686 | 2298 |
| σ=1 | 全部 | 29.2 | 23.7 | 2882 | 2918 |
| σ=0.5 | 困難 | 27.1 | 20.9 | 7295 | 3338 |
| σ=1 | 困難 | 41.0 | 35.1 | 4042 | 5108 |

σ 是在測試集上試的，只能當參考。

## 4. 觀察

成對比較：先對每個 rally／球員檔案取平均，再看差值（前者 − 後者，負值代表前者較好）。「較好的檔案」是 214 個檔案中前者較好的比例；方括號是對檔案做 bootstrap 的 95% 信賴區間，只反映測試檔案的抽樣，**不包含訓練隨機性**。

**A 組：同樣訓練設定**

| 比較（全部幀） | MPJPE 差 (mm) | 較好的檔案 | Accel Error 差 (mm/s²) | 較好的檔案 |
|---|---:|---:|---:|---:|
| temporal_v3 − control_v3（只加 attention） | −0.38 [−0.42, −0.33] | 91% | −40 [−46, −33] | 85% |
| control_smooth_v3 − control_v3（只加平滑項） | −0.40 [−0.47, −0.32] | 74% | −467 [−484, −450] | 100% |
| smooth_v3 − control_smooth_v3（有平滑項時再加 attention） | −0.41 [−0.46, −0.36] | 87% | −44 [−50, −38] | 88% |
| smooth_v3 − control_v3（兩者都加） | −0.80 [−0.86, −0.74] | 96% | −511 [−528, −493] | 100% |
| control_v3 − control_v5（少 2 支鏡頭） | +2.92 [+2.75, +3.09] | 0% | +471 [+441, +502] | 0% |
| control_v3 − baseline_v3（訓練設定） | +3.55 [+3.44, +3.67] | 0% | +438 [+420, +456] | 0% |

**B 組：從 baseline_v3 接著訓練**

| 比較（全部幀） | MPJPE 差 (mm) | 較好的檔案 | Accel Error 差 (mm/s²) | 較好的檔案 |
|---|---:|---:|---:|---:|
| initb_temporal_smooth_v3 − initb_smooth_v3（attention） | −0.39 [−0.43, −0.35] | 91% | −33 [−38, −27] | 85% |
| initb_temporal_lr10_v3 − initb_smooth_v3（attention，學習率 ×10） | −0.29 [−0.32, −0.26] | 90% | −15 [−21, −10] | 70% |
| initb_smooth20_v3 − initb_smooth_v3（平滑項 20 對 5） | +1.63 [+1.57, +1.70] | 0% | −196 [−203, −188] | 99% |
| initb_smooth_v3 − baseline_v3（接著訓練 + 平滑項） | −0.55 [−0.63, −0.48] | 86% | −372 [−384, −359] | 100% |
| initb_temporal_smooth_v3 − 5view（跟 5 鏡頭比） | +1.48 [+1.33, +1.64] | 9% | −2 [−25, +22] | 54% |

1. **平滑項是時間表現的主要來源**：在 A 組，只加平滑項讓 Accel Error 少 467，只加 attention 只少 40。
2. **attention 對位置有小而一致的幫助，而且跟平滑項可以相加**：A 組沒有平滑項時 −0.38 mm，有平滑項時 −0.41 mm；B 組也是 −0.39 mm。三組比較都有約 87–91% 的檔案較好。PA-MPJPE 的改善更小（約 0.1 mm），困難幀的 PA-MPJPE 看不出差異。
3. **attention 學習率 ×10 沒有幫助**：比學習率不變的版本差（−0.29 對 −0.39 mm）。
4. **平滑項 20 是取捨**：Accel Error 2401 是所有模型最低（低於 5view 的 2582），Accel 也最接近參考答案；但 MPJPE 比平滑項 5 差 1.6 mm，甚至比起點 baseline_v3 差。
5. **目前最好的 3 鏡頭模型是 initb_temporal_smooth_v3**：MPJPE 21.1 mm，比 5view 差 1.5 mm；Accel Error 跟 5view 沒有可分辨的差異（2571 對 2582），困難幀上更低（3531 對 3644）。baseline_v3 到 5view 的差距約 2.5 mm，補回約 4 成，但其中有一部分來自多訓練了 1 萬步。
6. **少 2 支鏡頭的代價約 3.0 mm**（A 組 control_v5 → control_v3）。A 組 attention + 平滑項補回約 29%。
7. **連續 8 幀的訓練設定本身較弱**：同樣沒有 attention，`control_v3` 比 `baseline_v3` 差 3.55 mm。所以之前「時序模型比 baseline 差 3 mm」主要是訓練設定造成的，不是 attention。
8. **view dropout**（附錄 smooth_drop_v3）在 3 支鏡頭都在時較差（比 smooth_v3 的 MPJPE 多 1.30 mm、Accel Error 多 98），效果要用 `--drop_view` 才看得出來，還沒測。
9. **簡單後處理**：baseline_v3 加 Gaussian σ=0.5 的 Accel Error（2298）也很低，但困難幀的 PA-MPJPE 變差（20.0 → 20.9 mm）。

**注意**
- 每個設定**只訓練過一次**，attention 的 0.4 mm 可能落在換隨機種子的變動範圍內。
- 平滑項的訓練目標就是跟參考答案的加速度一致，所以 Accel Error 進步是預期中的。
- 參考答案 `1103_smpl`（MAMMA 重建）同時也是訓練標註，評分會偏向模型學到的標註風格。所有模型都受影響，解讀絕對數字時要記得。

## 5. 訓練過程（驗證集）

### 為什麼之前時序模型看起來比 baseline 差

`baseline_v3` 和 `temporal_v3` 除了 attention，訓練設定也不同：

| 條件 | baseline_v3 | control_v3 | temporal_v3 |
|---|---|---|---|
| 時序 attention | 無 | 無 | 有 |
| 每步讀的資料 | 隨機 2 幀 | 連續 8 幀 | 連續 8 幀 |
| 更新次數 | 40,000 | 10,000 | 10,000 |
| 學習率 ×0.2 | 第 30,000 步 | 第 7,500 步 | 第 7,500 步 |
| 看過的影格總數 | 8 萬 | 8 萬 | 8 萬 |

`control_v3` 跟 `temporal_v3` 的設定檔除了輸出路徑只差 `ATTENTION`；`control_v5` 跟 `control_v3` 只差鏡頭。驗證集 MPJPE（`outputs/runs/<模型>/log.csv`）：

| 訓練步數 | baseline_v3 | control_v3 | temporal_v3 |
|---:|---:|---:|---:|
| 2,000 | 35.1 | 33.3 | 32.9 |
| 4,000 | 31.2 | 31.0 | 30.1 |
| 6,000 | 30.0 | 27.8 | 27.5 |
| 8,000 | 28.7 | 25.2 | 25.1 |
| 10,000 | 27.6 | 24.6（結束） | 24.4（結束） |
| 40,000 | 21.0（結束） | — | — |

- **更正**：先前用「相同更新次數下時序模型領先 baseline」推測時序模組有用。`control_v3` 沒有 attention 也同樣領先，所以那個領先大多來自每步看 8 幀，不是 attention。（`baseline_v3` 的驗證幀不同，只能看趨勢。）
- 序列訓練為什麼較弱（更新次數少、或 8 幀彼此相似），目前的實驗還分不出來。

### 訓練曲線

![A curves](../figures/val_curves_official_init.png)

![B curves](../figures/val_curves_from_baseline.png)

- **A 組**：有平滑項的兩條（紅、黃）在降學習率後明顯低於沒有平滑項的兩條；有無 attention 的兩條幾乎重疊。
- **B 組**：前 7,500 步都比起點 baseline_v3（21.0 mm）差，降學習率後才低於起點，最後約 19.5–19.7 mm。平滑項 20 從頭到尾都沒有低於起點（最後 21.2 mm），這就是它的 `best.pth` 停在第 0 步的原因。
- **還能不能繼續訓練**：可以。所有 8 幀訓練的模型到第 10,000 步都還在下降，沒有看到驗證誤差回升。大部分進步發生在降學習率之後，所以延長時要**從頭訓練並把降學習率延後**（例如 20,000 步、第 15,000 步降；訓練程式不支援續訓），而且要比較的模型要一起延長。

## 6. 下一步

1. **多個隨機種子**：確認 attention 約 0.4 mm 的改善是否超過訓練變動，例如 initb_smooth_v3 和 initb_temporal_smooth_v3 各再跑 2 次。
2. **平滑項權重**：5 和 20 之間（例如 10）可能有更好的取捨。
3. **延長訓練**：例如 20,000 步、第 15,000 步降學習率（見 §5），比較的模型一起延長。
4. **Gaussian σ 改在驗證集上選**（`DATASET.SPLIT.VAL_PER_RALLY 0`）。
5. **進一步分析時序模組**：attention 權重、各關節的誤差；drop_view 測試。
6. **mesh 視覺化**：挑有快速揮拍和跳躍的 rally。

## 7. 重現

推論結果和評估輸出放在 repo 外：`/train-data-5-hdd/ctchang/final_project/results/`（`infer/<模型>_all/`、`eval/all12_last/`）。推論腳本：`infer/run_infer_v3.sh`、`run_infer_5view.sh`、`run_infer_control.sh`、`run_wave2.sh`、`run_smooth20_last.sh`。attention 關閉的模型用 `configs/badminton_baseline.yaml` 逐幀推論；attention 開啟的用 `configs/badminton_temporal.yaml`。

```bash
R=/train-data-5-hdd/ctchang/final_project/results
P=""; for m in 5view baseline_v3 control_v5 control_v3 temporal_v3 smooth_v3 smooth_drop_v3 control_smooth_v3 \
               initb_smooth_v3 initb_temporal_smooth_v3 initb_temporal_lr10_v3; do P="$P $m=$R/infer/${m}_all"; done
P="$P initb_smooth20_v3=$R/infer/initb_smooth20_v3_last_all"          # last.pth，見 §2
python eval_badminton.py --ref 1103 --out $R/eval/all12_last --pred $P
python tools/check_eval.py --eval $R/eval/all12_last --pred $P
python tools/compare_models.py --eval $R/eval/all12_last --pair temporal_v3:control_v3 control_smooth_v3:control_v3 \
    smooth_v3:control_smooth_v3 smooth_v3:control_v3 control_v3:control_v5 control_v3:baseline_v3 \
    initb_temporal_smooth_v3:initb_smooth_v3 initb_temporal_lr10_v3:initb_smooth_v3 initb_smooth20_v3:initb_smooth_v3 \
    initb_smooth_v3:baseline_v3 initb_temporal_smooth_v3:5view            # §4 的成對比較

A="control_v5 control_v3 temporal_v3 control_smooth_v3 smooth_v3"
B="initb_smooth_v3 initb_temporal_smooth_v3 initb_temporal_lr10_v3 initb_smooth20_v3"
RUNS=/train-data-5-hdd/chlin/TempAttn_HeatFormer_loss/outputs/runs
python tools/plot_results.py summary --eval $R/eval/all12_last --models $A --out figures/metrics_official_init.png \
    --title 'A. Same training (official init, 8-frame windows, 10k updates): attention x smoothness loss'
python tools/plot_results.py summary --eval $R/eval/all12_last --models 5view baseline_v3 $B --out figures/metrics_from_baseline.png \
    --title 'B. Continued from baseline_v3 (8-frame windows, +10k updates); 5view and baseline_v3 for reference'
python tools/plot_results.py curves --runs $RUNS --models $A --zoom $A --out figures/val_curves_official_init.png \
    --title 'A. Same training (official init): validation MPJPE'
python tools/plot_results.py curves --runs $RUNS --models $B --zoom $B --start 'start = baseline_v3' \
    --out figures/val_curves_from_baseline.png --title 'B. Continued from baseline_v3: validation MPJPE'
```

Gaussian 對照組：在 `eval_badminton.py` 加 `--smooth baseline_v3:0.5 baseline_v3:1`（先前的輸出在 `eval/all5/`）。
