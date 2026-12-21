# TempAttn_HeatFormer：實驗結果總整理

整理日期：2026-12-21（取代 12/18 版）。測試集數字都來自 `docs/results/sweep1221_all`（198 個檔案）與 `docs/results/sweep1221_gap8`（188 個檔案），成對比較用 `tools/compare_models.py` 重算。第四輪（ablation、換 seed）還在跑，見 §5。

---

## 0. 一頁摘要

| 問題 | 目前答案 |
|---|---|
| 時序模型能不能贏過單幀 baseline？ | **能。** 從官方權重訓練、兩邊都看 160k 幀時，`smooth_T4_gap4_extend` 20.1 mm 對 `baseline_v3_extend` 20.4 mm：**−0.25 mm**，困難幀 **−0.73 mm**，Accel Error −52，信賴區間都不含 0。時序模型的更新次數只有 baseline 的一半。 |
| 關鍵設定 | **T4、取幀間隔 0.4 s、attention、平滑項 3.5**，加上足夠的訓練量 |
| 影響最大的因素 | **取幀間隔**：0.1 → 0.2 → 0.4 → 0.8 s 一路進步（−0.72、−0.52、−0.25 mm）。交換測試確認改善來自訓練時的取樣，不是推論時的視窗 |
| attention 有沒有用？ | 有，穩定但小：4 種視窗下 **−0.38 ~ −0.71 mm**，信賴區間都不含 0，88–97% 的檔案變好 |
| 之前時序模型為什麼輸？ | **更新次數太少**。同樣 80k 幀，T8 只有 10k 次更新，baseline 有 40k 次。T4 只訓練 10k 步比 20k 步差 2.64 mm |
| 模型訓練夠了嗎？ | **不夠**。每個模型再延長 80k 幀都進步 1.8–2.0 mm，幾乎所有檔案都變好 |
| 和 Gaussian 後處理比 | 全部幀打平，**困難幀 −1.11 mm**：後處理會把快速動作抹平 |
| 和 5 鏡頭比 | `smooth_T4_gap4_extend` 只差 +0.46 mm，困難幀分不出（+0.14，信賴區間含 0） |
| 還沒確定的 | 主要結論只有一個 seed（雜訊約 0.2 mm）；最終設定下 attention 和平滑項各貢獻多少。第四輪正在回答這兩題 |

**一句話**：把取幀間隔拉大到 0.4 s 以上、給足訓練量後，時序模型在同樣資料量下贏過單幀 baseline，在快速動作上的優勢最明顯。

---

## 1. 設定

### 1.1 資料與評估

| 項目 | 設定 |
|---|---|
| 資料 | `crops_1103`：影片 50 fps，每 5 幀取 1 幀（10 fps，相鄰兩幀 0.1 s），GT 是 `1103_smpl` |
| 鏡頭 | 3 鏡頭：球員 0 用 0、4、9，球員 1 用 1、5、8（`5view` 是 5 鏡頭） |
| 測試集 | `250111_1`、`250111_2`。評分用所有模型共同的 **198 個檔案（rally × 球員）、24,174 幀** |
| 為什麼是 198 | T16 和 0.4 s 間隔的視窗分別橫跨 1.5 s 和 1.2 s，16 個太短的檔案放不下任何視窗。0.8 s 間隔（橫跨 2.4 s）只剩 188 個，所以另外評分 |
| 困難幀 | 參考答案動作最快的 10%（2,371 幀） |
| 指標 | MPJPE、PA-MPJPE（mm，越低越好）；Accel Error（mm/s²，越低越好） |

### 1.2 名詞

- **T**：一個訓練視窗的幀數。**取幀間隔**：視窗裡相鄰兩幀相隔幾秒（0.1 s 是連續幀，0.4 s 是每 4 幀取 1 幀）。例：T4×0.4s 的視窗橫跨 1.2 s。
- **訓練預算**：每一段都固定看 **80k 幀**，步數 = 80k ÷ 每步幀數。所以 T 越小，更新次數越多：baseline（每步隨機 2 幀）40k 步，T4 20k 步，T8 10k 步。
- **extend（延長訓練）**：從一個 run 的最後權重接著再看 80k 幀，累計 160k 幀，起點仍然是官方權重。checkpoint 只存權重，所以 Adam 和學習率重新開始，第二段換 seed。
- **成對比較**：A − B，**負值代表 A 較好**。先對每個檔案取平均再相減，方括號是對檔案做 bootstrap 的 95% 信賴區間（只反映測試檔案的抽樣，不包含訓練的隨機性）。「較好」是 A 較好的檔案比例。

### 1.3 模型

除了 B 組，所有模型都從官方權重開始；學習率都在每一段的 3/4 處 ×0.2；平滑項欄的數字是 smoothness loss 權重。

| 組 | 模型 | 視窗 | attention | 平滑項 | 累計步數 | 累計幀數 |
|---|---|---|:-:|:-:|---:|---:|
| 舊 | 5view（5 鏡頭） | 隨機 2 幀 | ✗ | — | 40k | 80k |
| 舊 | baseline_v3 | 隨機 2 幀 | ✗ | — | 40k | 80k |
| A | control_v5（5 鏡頭）／control_v3 | T8×0.1s | ✗ | — | 10k | 80k |
| A | temporal_v3 | T8×0.1s | ✓ | — | 10k | 80k |
| A | control_smooth_v3 | T8×0.1s | ✗ | 5 | 10k | 80k |
| A | smooth_v3（seed 0）／smooth_v3_s1（seed 1） | T8×0.1s | ✓ | 5 | 10k | 80k |
| A | smooth_drop_v3 | T8×0.1s，加 view dropout | ✓ | 5 | 10k | 80k |
| B | initb_smooth_v3／initb_temporal_smooth_v3 | 從 baseline_v3 接 T8×0.1s | ✗／✓ | 5 | 40k + 10k | 160k |
| B | initb_temporal_lr10_v3／initb_smooth20_v3 | 同上 | ✓（lr ×10）／✗ | 5／20 | 40k + 10k | 160k |
| 視窗 | smooth_T4_v3／control_smooth_T4_v3 | T4×0.1s | ✓／✗ | 5 | 20k | 80k |
| 視窗 | smooth_gap2_v3／control_smooth_gap2_v3 | T8×0.2s | ✓／✗ | 3.5 | 10k | 80k |
| 視窗 | smooth_T4_gap2_v3／control_smooth_T4_gap2_v3 | T4×0.2s | ✓／✗ | 3.5 | 20k | 80k |
| 視窗 | smooth_T16_v3 | T16×0.1s | ✓ | 5 | 5k | 80k |
| 第三輪 | smooth_T4_10k_v3 | T4×0.1s | ✓ | 5 | 10k | 40k |
| 第三輪 | smooth_gap2_sm5_v3 | T8×0.2s | ✓ | 5 | 10k | 80k |
| 第三輪 | temporal_T2_gap2_40k_v3 | T2×0.2s | ✓ | 0（T2 用不了） | 40k | 80k |
| 第三輪 | smooth_T4_gap4_v3 | T4×0.4s | ✓ | 3.5 | 20k | 80k |
| 第三輪 | smooth_T4_gap8_v3 | T4×0.8s | ✓ | 3.5 | 20k | 80k |
| 延長 | baseline_v3_extend | 隨機 2 幀 | ✗ | — | 40k + 40k | 160k |
| 延長 | smooth_T4_gap2_extend | T4×0.2s | ✓ | 3.5 | 20k + 20k | 160k |
| 延長 | smooth_T4_gap4_extend | T4×0.4s | ✓ | 3.5 | 20k + 20k | 160k |

- 0.2 s 以上用平滑項 3.5：間隔變大後，每步的平滑項約大 1.4 倍，5 ÷ 1.4 ≈ 3.5 讓它在 loss 中的比重不變。§3.2 確認權重 3.5 和 5 沒有差別。
- 訓練時間（單張 3090）：T4 20k 步約 6.5 h，baseline 40k 步約 8 h。

---

## 2. 測試集結果（198 個檔案）

| 模型 | MPJPE | PA-MPJPE | Accel Error | 困難幀 MPJPE |
|---|---:|---:|---:|---:|
| 5view（5 鏡頭） | 19.6 | 14.2 | 2583 | 23.9 |
| **smooth_T4_gap4_extend** | **20.1** | **14.8** | 2737 | **24.0** |
| baseline_v3_extend + Gaussian σ0.5 | 20.1 | 15.1 | 2157 | 25.0 |
| baseline_v3_extend | 20.4 | 15.0 | 2786 | 24.6 |
| smooth_T4_gap2_extend | 20.5 | 15.2 | 2696 | 24.5 |
| initb_temporal_smooth_v3（B） | 21.1 | 15.6 | 2570 | 25.2 |
| initb_temporal_lr10_v3（B） | 21.2 | 15.6 | 2588 | 25.4 |
| initb_smooth_v3（B） | 21.5 | 15.7 | 2605 | 25.6 |
| baseline_v3 + Gaussian σ0.5 | 21.8 | 16.5 | 2297 | 27.1 |
| smooth_T4_gap4_v3 | 22.0 | 16.2 | 2964 | 26.5 |
| baseline_v3 | 22.1 | 16.4 | 2993 | 26.9 |
| temporal_T2_gap2_40k_v3 | 22.5 | 16.5 | 3069 | 27.4 |
| smooth_T4_gap2_v3 | 22.6 | 16.5 | 2924 | 27.1 |
| control_v5（5 鏡頭） | 22.7 | 15.9 | 2964 | 27.7 |
| control_smooth_T4_gap2_v3 | 23.0 | 16.7 | 2930 | 27.5 |
| initb_smooth20_v3（B） | 23.1 | 16.6 | 2400 | 27.2 |
| smooth_T4_v3 | 23.2 | 17.1 | 2776 | 28.3 |
| smooth_gap2_sm5_v3 | 23.3 | 16.9 | 2957 | 28.1 |
| smooth_gap2_v3 | 23.3 | 16.9 | 3016 | 28.2 |
| control_smooth_gap2_v3 | 23.6 | 17.1 | 3029 | 28.4 |
| control_smooth_T4_v3 | 24.0 | 17.4 | 2832 | 28.9 |
| smooth_v3_s1 | 24.6 | 17.9 | 2921 | 29.8 |
| smooth_v3 | 24.8 | 17.9 | 2918 | 29.7 |
| control_smooth_v3 | 25.2 | 18.0 | 2961 | 30.1 |
| temporal_v3 | 25.3 | 18.2 | 3410 | 30.5 |
| control_v3 | 25.7 | 18.2 | 3451 | 31.0 |
| smooth_T16_v3 | 25.8 | 18.5 | 3068 | 31.3 |
| smooth_T4_10k_v3 | 25.9 | 18.7 | 3084 | 31.7 |
| smooth_drop_v3 | 26.1 | 18.5 | 3020 | 31.4 |

- Gaussian 那兩列是對 baseline 的預測沿時間做 Gaussian 平滑，不是新模型。σ 是在測試集上試出來的，對 baseline 有利。
- `smooth_T4_gap8_v3` 只有 188 個檔案，在那 188 個檔案上是 21.8（同一組檔案上 `baseline_v3` 22.2、`smooth_T4_gap4_v3` 22.0），見 §3.2。

---

## 3. 結論（依問題）

### 3.1 主要結果：時序模型 vs 單幀 baseline

| 比較 | 累計幀數 | MPJPE [95% CI] | 較好 | 困難幀 | Accel Error |
|---|---:|---:|---:|---:|---:|
| **smooth_T4_gap4_extend − baseline_v3_extend** | 160k | **−0.25** [−0.34, −0.17] | 63% | **−0.73** | −52 |
| smooth_T4_gap2_extend − baseline_v3_extend | 160k | +0.21 [+0.14, +0.28] | 33% | −0.14 [−0.35, +0.07] | −91 |
| smooth_T4_gap4_v3 − baseline_v3 | 80k | −0.07 [−0.13, +0.01] | 59% | **−0.45** | −28 |
| smooth_T4_gap8_v3 − baseline_v3（188 個檔案） | 80k | **−0.34** [−0.42, −0.27] | 77% | **−0.99** | +0 |
| temporal_T2_gap2_40k_v3 − baseline_v3 | 80k | +0.33 [+0.26, +0.39] | 18% | +0.43 | +73 |
| smooth_T4_gap2_v3 − baseline_v3 | 80k | +0.46 [+0.37, +0.55] | 23% | +0.26 | −72 |

1. 160k 幀時，0.4 s 的時序模型全部幀、困難幀、加速度都贏。比較條件對 baseline 有利：它的更新次數是兩倍（80k 對 40k）。
2. 80k 幀時，0.4 s 打平、0.8 s 贏；0.2 s 以下都輸。
3. `temporal_T2_gap2_40k_v3` 和 baseline_v3 的更新次數、幀數、loss 完全一樣，只差「成對取 0.2 s 的 2 幀 + attention」，還是輸 0.33 mm：只有 2 幀時能用的時間資訊太少，而且 T2 用不了平滑項。

### 3.2 取幀間隔：影響最大的因素

| 比較 | MPJPE [95% CI] | 較好 | 困難幀 | Accel Error |
|---|---:|---:|---:|---:|
| smooth_gap2_v3 − smooth_v3（T8：0.2 對 0.1 s） | −1.55 [−1.63, −1.47] | 99% | −1.62 | +93 |
| smooth_T4_gap2_v3 − smooth_T4_v3（T4：0.2 對 0.1 s） | −0.72 [−0.81, −0.64] | 91% | −1.09 | +139 |
| smooth_T4_gap4_v3 − smooth_T4_gap2_v3（T4：0.4 對 0.2 s） | −0.52 [−0.59, −0.45] | 87% | −0.72 | +44 |
| smooth_T4_gap8_v3 − smooth_T4_gap4_v3（T4：0.8 對 0.4 s，188 個檔案） | −0.25 [−0.32, −0.17] | 74% | −0.57 | +29 |
| smooth_T4_gap4_extend − smooth_T4_gap2_extend（160k 幀） | −0.46 [−0.53, −0.39] | 86% | −0.60 | +39 |
| smooth_gap2_sm5_v3 − smooth_gap2_v3（平滑項 5 對 3.5） | −0.02 [−0.05, +0.01] | 56% | −0.12 | −54 |

**交換測試**（10 個 rally）：把兩組權重交換推論時的間隔。

| 權重 ＼ 推論間隔 | 0.1 s | 0.2 s |
|---|---:|---:|
| smooth_v3（0.1 s 訓練） | 24.4 | 24.7 |
| smooth_gap2_v3（0.2 s 訓練） | 22.7 | 22.7 |

1. 間隔每加倍一次都進步，到 0.8 s 還沒停，但增益越來越小。代價是 Accel Error 小幅變差（+30 ~ +140），仍比 baseline 平順或相當。
2. 交換測試：換權重改善 1.8–2.0 mm，換推論間隔只差 0.1–0.3 mm（而且是 0.1 s 稍好）。**改善在訓練時的取樣**：視窗內的幀越分散，每一步看到的姿勢越多樣，接近 baseline 隨機取樣的效果，同時保留時間關係。
3. 0.2 s 的改善不是因為平滑權重比較低（3.5 和 5 只差 −0.02）。
4. 0.8 s 的視窗橫跨 2.4 s，較短的 rally 放不下，這是間隔不能無限拉大的實際限制。

### 3.3 視窗長度 T 和更新次數

| 比較 | 更新次數 | MPJPE [95% CI] | 較好 |
|---|---|---:|---:|
| smooth_T4_v3 − smooth_v3（T4 對 T8） | 20k 對 10k | −1.56 [−1.64, −1.49] | 99% |
| smooth_T16_v3 − smooth_v3（T16 對 T8） | 5k 對 10k | +1.01 [+0.93, +1.10] | 5% |
| **smooth_T4_10k_v3 − smooth_v3（T4 對 T8）** | **10k 對 10k** | **+1.08** [+0.99, +1.16] | 7% |
| smooth_T4_v3 − smooth_T4_10k_v3（同一設定，步數加倍） | 20k 對 10k | −2.64 [−2.72, −2.56] | 100% |

1. 固定看過的幀數時，T 越小越好；但**更新次數相同時，T4 反而比 T8 差**（它只看了一半的幀）。T 的效果其實是更新次數的效果。
2. 步數加倍就進步 2.64 mm：訓練量的影響遠大於視窗設計。
3. 之後的比較都在「同樣幀數」下做，並寫明更新次數；時序模型的更新次數一律比 baseline 少。

### 3.4 attention

| 比較（attention 開 − 關） | 視窗 | MPJPE [95% CI] | 較好 | 困難幀 | Accel Error |
|---|---|---:|---:|---:|---:|
| temporal_v3 − control_v3（沒有平滑項） | T8×0.1s | −0.39 [−0.43, −0.35] | 93% | −0.44 | −39 |
| smooth_v3 − control_smooth_v3 | T8×0.1s | −0.39 [−0.44, −0.34] | 88% | −0.31 | −42 |
| smooth_T4_v3 − control_smooth_T4_v3 | T4×0.1s | −0.71 [−0.77, −0.65] | 97% | −0.61 | −51 |
| smooth_gap2_v3 − control_smooth_gap2_v3 | T8×0.2s | −0.38 [−0.41, −0.34] | 94% | −0.30 | −14 |
| smooth_T4_gap2_v3 − control_smooth_T4_gap2_v3 | T4×0.2s | −0.42 [−0.46, −0.37] | 91% | −0.28 | −5 |
| initb_temporal_smooth_v3 − initb_smooth_v3（B 組） | T8×0.1s | −0.39 [−0.42, −0.35] | 92% | −0.36 | −32 |

1. 6 組獨立比較都是 −0.38 ~ −0.71 mm，方向和大小都很一致，比換 seed 的差距（0.23 mm，§3.7）大。
2. **attention 關掉，拉大間隔的改善也一樣在**：control_smooth_T4_gap2_v3 − control_smooth_v3 = −2.26 mm。間隔的效果和 attention 是分開疊加的。
3. 0.4 s 延長後的設定還沒有 attention 關的對照，第四輪正在跑（§5）。

### 3.5 平滑項與 Gaussian 後處理

| 比較 | MPJPE [95% CI] | 困難幀 | Accel Error |
|---|---:|---:|---:|
| control_smooth_v3 − control_v3（只加平滑項） | −0.43 [−0.51, −0.36] | −0.80 | **−477** |
| initb_smooth20_v3 − initb_smooth_v3（權重 20 對 5） | +1.64 [+1.58, +1.70] | +1.81 | −198 |
| baseline_v3+gauss0.5 − baseline_v3 | −0.33 [−0.37, −0.29] | **+0.29** | −681 |
| smooth_T4_gap4_extend − baseline_v3_extend+gauss0.5 | +0.00 [−0.09, +0.10] | **−1.11** [−1.33, −0.88] | +566 |

1. 平滑項是加速度改善的主要來源（−477，100% 的檔案），權重 5 不犧牲位置、權重 20 就開始犧牲。
2. Gaussian 後處理讓困難幀**變差**（+0.29）：它把快速動作抹平。時序模型和它比，全部幀打平，困難幀好 1.11 mm。時序模型的 Accel Error 比後處理高，但後處理的加速度其實比參考答案還小（過度平滑）。

### 3.6 延長訓練：模型都還沒收斂

| 比較 | MPJPE [95% CI] | 較好 | 困難幀 |
|---|---:|---:|---:|
| baseline_v3_extend − baseline_v3 | −1.77 [−1.84, −1.70] | 99% | −2.11 |
| smooth_T4_gap4_extend − smooth_T4_gap4_v3 | −1.95 [−2.02, −1.89] | 100% | −2.39 |
| smooth_T4_gap2_extend − smooth_T4_gap2_v3 | −2.01 | 100% | −2.51 |

- 三個模型延長後的改善差不多（1.8–2.0 mm），baseline 沒有比較早收斂的跡象，而且它第二段多更新了一倍。
- val 曲線：接續後學習率和 Adam 重新開始，val 會先上升 1.5–2 mm，第二次降學習率後才明顯下降，三個模型形狀一樣。baseline_v3 第一段最後看起來平，是降學習率後的平台，不是收斂。
- 所以現在的比較是「同樣訓練量」下的比較，不是「都訓練到收斂」。

### 3.7 雜訊尺與鏡頭數

| 比較 | MPJPE [95% CI] | 較好 |
|---|---:|---:|
| smooth_v3_s1 − smooth_v3（只換 seed） | −0.23 [−0.31, −0.15] | 65% |
| control_v3 − control_v5（少 2 支鏡頭） | +3.00 [+2.83, +3.17] | 0% |
| smooth_T4_gap4_extend − 5view | +0.46 [+0.29, +0.63] | 42% |

- 換 seed 就有 0.23 mm 的差，信賴區間也不含 0：**成對信賴區間不能代替多個 seed**。主要結論的 −0.25 mm 和這個差不多大，所以第四輪重跑了一組 seed。
- 少 2 支鏡頭差 3.0 mm；最好的 3 鏡頭時序模型已經把差距縮小到 0.46 mm。

---

## 4. 驗證集曲線怎麼看

- 訓練時的 val 每個 rally、每位球員只取中段 1 個視窗，視窗跟著訓練設定走，所以**不同 T 或間隔評的是不同的幀**，val 數字不能跨設定比（同一份官方權重在不同設定下就差 1.3 mm）。前端的「驗證組」欄標出哪些能比。
- 同一驗證組內，val 和 test 的排名一致；test 比 val 高約 1–2 mm。val 會低估 attention 的效果（只看到 test 的 0.1–0.4 倍），判斷要看測試集的成對比較。
- extend 的曲線在前端會接在原本的 run 後面畫，接續點有一條實線標「接續」。

---

## 5. 進行中與下一步

**第四輪（12/21 16:00 開始，預估 12/22 上午完成）**：都從官方權重訓練 80k 幀，再延長到 160k 幀，兩段都會推論。

| GPU | run | 回答的問題 |
|---|---|---|
| 0 | control_smooth_T4_gap4_v3 → control_smooth_T4_gap4_extend | 最終設定下 attention 關掉差多少 |
| 1 | temporal_T4_gap4_v3 → temporal_T4_gap4_extend | 最終設定下平滑項（0 對 3.5）的貢獻 |
| 2 | smooth_T4_gap4_v3_s1 → smooth_T4_gap4_s1_extend | 主要結論換 seed 是否重現 |
| 3 | baseline_v3_s1 → baseline_v3_s1_extend | 同上（baseline 那邊） |

**之後的選項**：attention 和平滑項都關的 `control_T4_gap4`（純粹的取樣效果）；推論時改用其他間隔或 T；0.8 s 延長訓練；再延長一段看收斂後差距是否維持；5 鏡頭版本。

---

## 6. 怎麼看、怎麼重現

| 東西 | 位置 |
|---|---|
| 前端 | `python tools/exp_dashboard/server.py --port 8765`（在 repo 根目錄、`source env.sh` 之後），瀏覽器開 `http://127.0.0.1:8765`；遠端用 `ssh -L 8765:127.0.0.1:8765`。「實驗分組」分頁每組都有問題、結論和即時算出的成對比較 |
| 測試集摘要 | `docs/results/sweep1221_all`、`docs/results/sweep1221_gap8`（`args.json` 列出每個模型的推論資料夾） |
| 每幀結果 | `/train-data-5-hdd/chenglin/TempAttn_HeatFormer/outputs/eval/sweep1221_all/per_frame.npz`（約 20 MB） |
| 成對比較 | `python tools/compare_models.py --eval outputs/eval/sweep1221_all --pair A:B` |
| 訓練／推論指令 | `tools/runs/*.sh`（README 列出每個腳本跑了哪些 run） |
| 12/19 之後的權重與推論 | `/train-data1/chenglin/TempAttn_runs/<模型>/`、`/train-data1/chenglin/TempAttn_infer/<模型>_all/`；視窗 sweep 的部分在 `/train-data-5-hdd/chenglin/TempAttn_HeatFormer/outputs/runs/` |
| A、B 組與 baseline_v3 | 權重 `/train-data-5-hdd/chlin/TempAttn_HeatFormer_loss/outputs/runs/`，推論 `/train-data-5-hdd/ctchang/final_project/results/infer/` |

---

## 附錄：12/18 的細部分析（A、B 組模型）

只讀既有推論結果做的分析，模型是當時的 A、B 組，數字以 214 個檔案為準。

- **各關節**：誤差最大的是手腕、手肘、腳踝（25–38 mm），髖關節最小（約 17 mm）。少 2 支鏡頭的損失集中在手腕（+4.3 ~ +5.6 mm）和腳踝。attention 改善最一致的是**膝蓋和腳踝**（−0.4 ~ −1.4 mm）；手腕、手肘在 A、B 兩組的方向不一致。
- **動作快慢**：attention 對位置的改善在各速度都差不多（約 −0.3 ~ −0.4 mm），比較像把連續幾幀的資訊平均；平滑項的位置改善集中在最快的 10%（−0.86 mm）。
- **球員**：3 鏡頭時球員 1 比球員 0 差約 2.7 mm（5 鏡頭時只差 1.1 mm），球員 1 的鏡頭組合（1、5、8）比較差，換鏡頭可能也有幫助。
