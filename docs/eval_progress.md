# 評估（C）進度與初步結果

更新：2026-11-15。評估程式的用法和指標定義見 [evaluation.md](evaluation.md)。

## 1. 進度

| 項目 | 狀態 | 說明 |
|---|---|---|
| 測試集推論 | ✅ | 4 個 3 鏡頭模型和 5 鏡頭 `ft_B_1103_v1`，都用 `infer_badminton.py` 和 `crops_1103`（stride 5），格式相同 |
| 評估程式 | ✅ | MPJPE、PA-MPJPE、Accel、Accel Error、困難幀子集；共同影格、共同鏡頭 |
| 驗證評估程式 | ✅ | 14 個單元測試；`tools/check_eval.py` 在完整測試集上用逐幀迴圈重算，全部一致 |
| Gaussian 平滑對照組 | ⚠️ 暫定 | σ 目前在測試集上試 0.5 和 1，正式結果要改在驗證集上選 |
| 指標圖 | ✅ | `figures/metrics_ref1103.png` |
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
- **七列**：前五列是模型（5 鏡頭和四個 3 鏡頭模型）；最後兩列不是新模型，而是把 baseline_v3 的預測沿時間做 Gaussian 平滑（`gauss0.5`、`gauss1` 是 σ = 0.5、1 個樣本），當作對照組。
- **四欄**：

| 欄 | 量什麼 | 怎麼看 |
|---|---|---|
| MPJPE | 扣掉骨盆後，每個關節離參考答案多遠 | 越低越好 |
| PA-MPJPE | 先把整個姿勢對齊參考答案（縮放、旋轉、平移），只看姿勢本身的誤差 | 越低越好 |
| Accel | 預測本身的加速度有多大，也就是有多抖 | **不是越低越好**：越接近虛線（參考答案自己的 Accel）越好。高於虛線代表比真實動作抖，低於虛線代表平滑過頭 |
| Accel Error | 每一幀、每個關節，預測和參考答案的**加速度向量相減**後的大小，再平均 | 越低越好。看的是加速、減速的時機和方向是否跟真實動作一致 |

- **Accel Error 不是 Accel 欄減掉虛線**：Accel 只看大小，Accel Error 逐幀、逐關節比較方向和大小，所以兩者的數字不能直接相減。例如 baseline_v3 的 Accel 比虛線多 748，Accel Error 卻是 2995。
- **一起看 Accel 和 Accel Error**：好的結果要 Accel 接近虛線、Accel Error 又低。`gauss1` 的 Accel 很低（抖動很少），但 Accel Error 沒有變好、MPJPE 大增，代表快速動作被抹平了。

**全部幀（24,440 幀）**

| 模型 | MPJPE (mm) | PA-MPJPE (mm) | Accel (mm/s²) | Accel Error (mm/s²) |
|---|---:|---:|---:|---:|
| 5view（`ft_B_1103_v1`） | **19.6** | **14.2** | 5622 | 2582 |
| baseline_v3 | 22.2 | 16.4 | 5756 | 2995 |
| temporal_v3 | 25.3 | 18.2 | 5996 | 3412 |
| smooth_v3 | 24.8 | 17.9 | 5553 | 2919 |
| smooth_drop_v3 | 26.1 | 18.5 | 5563 | 3020 |
| baseline_v3 + Gaussian σ=0.5 | 21.8 | 16.5 | 4686 | **2298** |
| baseline_v3 + Gaussian σ=1 | 29.2 | 23.7 | 2882 | 2918 |
| 參考答案自己的 Accel | | | 5008 | |

**困難幀（2,393 幀）**

| 模型 | MPJPE (mm) | PA-MPJPE (mm) | Accel (mm/s²) | Accel Error (mm/s²) |
|---|---:|---:|---:|---:|
| 5view（`ft_B_1103_v1`） | **23.9** | **17.4** | 9041 | 3644 |
| baseline_v3 | 27.0 | 20.0 | 9151 | 4150 |
| temporal_v3 | 30.6 | 21.9 | 9492 | 4756 |
| smooth_v3 | 29.8 | 21.4 | 8855 | 4057 |
| smooth_drop_v3 | 31.5 | 22.2 | 8862 | 4212 |
| baseline_v3 + Gaussian σ=0.5 | 27.1 | 20.9 | 7295 | **3338** |
| baseline_v3 + Gaussian σ=1 | 41.0 | 35.1 | 4042 | 5108 |
| 參考答案自己的 Accel | | | 8216 | |

MPJPE、PA-MPJPE、Accel Error 越低越好；Accel 越接近參考答案自己的 Accel 越好，太低代表平滑過頭。

## 4. 觀察

1. **少 2 支鏡頭的代價**：MPJPE 從 19.6 升到 22.2 mm（+2.6 mm），困難幀 +3.1 mm。
2. **時序模組目前沒有補回差距**：temporal_v3 比 baseline_v3 多 3.1 mm。在同一批幀、同一組鏡頭上比較後依然成立，跟組員在驗證集上看到的一致（24.41 對 21.01 mm）。這個差距非常穩定：把 214 個 rally／球員檔案分開算，temporal_v3 **每一個都比 baseline_v3 差**（平均 +3.2 mm，對檔案 bootstrap 的 95% 信賴區間 +3.1～+3.3 mm）。
3. **平滑項有幫助**：smooth_v3 比 temporal_v3 的 MPJPE 少 0.5 mm、Accel Error 少 493，Accel Error 也低於 baseline。但位置準確度仍比 baseline 差。
4. **view dropout** 在 3 支鏡頭都在時稍差，這是預期的。它的效果要用 `--drop_view` 才看得出來，還沒測。
5. **簡單後處理比時序模型強**：baseline 加 Gaussian 平滑（σ=0.5），全部幀上 MPJPE 跟 baseline 相近，Accel Error 是所有模型最低。但在困難幀上位置稍差（PA-MPJPE 20.0 → 20.9 mm），因為快速動作被抹掉一些；這是時序模型理論上可以贏過單純平滑的地方。σ=1 就平滑過頭，困難幀 MPJPE 升到 41.0 mm。

**注意**
- 參考答案 `1103_smpl`（MAMMA 重建）同時也是訓練標註，評分會偏向模型學到的標註風格。這是實驗設計本身的性質，所有模型受到的影響相同，但解讀絕對數字時要記得。
- σ=0.5 是在測試集上挑的，只能當參考。

## 5. 時序模型為什麼變差（初步分析）

**兩組的訓練設定不只差在 attention**（`configs/badminton_baseline.yaml`、`configs/badminton_temporal.yaml`）：

| 條件 | baseline_v3 | temporal_v3 |
|---|---|---|
| 時序 attention | 無 | 有 |
| 每步讀的資料 | 隨機 2 幀 | 同一個 rally 的連續 8 幀 |
| 訓練步數（參數更新次數） | 40,000 | 10,000 |
| 學習率 ×0.2 | 第 30,000 步 | 第 7,500 步 |
| 看過的影格總數 | 8 萬 | 8 萬（相同） |

baseline_v3 是照 5 鏡頭 `ft_B_1103_v1` 的設定訓練的，所以 5 鏡頭對 3 鏡頭的比較只差鏡頭數；但它跟 temporal_v3 之間還差了資料形式、步數和學習率。目前的 3.1 mm 分不出來是 attention 造成的，還是訓練設定造成的。

組員訓練紀錄（`outputs/runs/<模型>/log.csv`）裡，驗證集 MPJPE 隨訓練步數的變化：

| 訓練步數 | baseline_v3 | temporal_v3 |
|---:|---:|---:|
| 2,000 | 35.1 | 32.9 |
| 4,000 | 31.2 | 30.1 |
| 6,000 | 30.0 | **27.5** |
| 8,000 | 28.7 | **25.1** |
| 10,000 | 27.6 | **24.4**（訓練結束） |
| 40,000 | **21.0**（訓練結束） | — |

學習率：時序模型在第 7,500 步降低（×0.2），baseline 在第 30,000 步。

**支持「更新次數不足」的**
1. **在相同的更新次數下，時序模型一直領先**：例如第 6,000 步是 27.5 對 30.0 mm，這時兩邊都還沒降學習率。第 8,000 步以後的差距有一部分來自時序模型較早降學習率，比較時以第 6,000 步以前為準。
2. **時序模型的更新次數只有 baseline 的四分之一**：設定上是讓兩邊看到的影格總數一樣（baseline 40,000 步 × 2 幀，時序模型 10,000 步 × 8 幀）。
3. **時序模型結束時還在進步**：最後 2,000 步降了 0.7 mm。
4. **baseline 在後段進步很多**：第 30,000 步降低學習率後，從 24.1 降到 21.0 mm。時序模型沒有對應的長時間訓練。

**不支持或無法判斷的**
1. **用看過的影格總數比，時序模型比較差**：兩邊最後看過的影格一樣多，時序模型的 MPJPE 較高。不過一段 8 幀是連續的、彼此很相似，實際的資訊量沒有到 baseline 的 4 倍，所以哪一種比法比較公平沒有定論。
2. **降學習率後進步變慢**：不能確定再訓練下去還會進步多少。

**推測**：時序模型目前變差，**可能**是更新次數不足，不一定是時序模組沒用。這還只是推測，需要實驗驗證。

**限制**：兩邊驗證用的幀不同（baseline 逐幀，時序模型 8 幀一段），這張表只能看趨勢。不過測試集同一批幀上的差距（3.1 mm）跟驗證集最後的差距（3.4 mm）接近，兩邊驗證集的難度應該差不多。

**驗證方式（建議的順序，B 的工作，由組員決定）**
1. **餵序列的 baseline（controlled baseline）**：用 `badminton_temporal.yaml` 的設定（`SEQ_LEN 8`、`BATCH_SIZE 1`、10,000 步、第 7,500 步降學習率），只把 `MODEL.TEMPORAL.ATTENTION` 設成 False。`badminton_baseline.yaml` 的 `SEQ_LEN` 註解也提到這種 control run。它跟 temporal_v3 只差 attention：
   - 它比 temporal_v3 差 → attention 有用，目前輸給 baseline_v3 是訓練設定的問題，再做第 2 步。
   - 它跟 temporal_v3 差不多或更好 → attention 目前沒幫助，應先檢查 attention 的設計。

   沒有 attention，每步比時序模型快，成本較低。
2. **時序模型訓練更久**：訓練到跟 baseline_v3 相同的 40,000 次更新。約 2 秒一步，一個模型約 22 小時。

兩者都用同一套評估比較，只要多加一組 `--pred`。

## 6. 下一步

1. **釐清時序模型變差的原因**：先跑餵序列的 baseline（只關掉 attention），需要時再把時序模型訓練到 40,000 步，用同一套評估比較（見 §5）。
2. **Gaussian σ 改在驗證集上選**（`DATASET.SPLIT.VAL_PER_RALLY 0`）。
3. **進一步分析時序模組**：看 attention 權重、各關節和困難幀的誤差。
4. **mesh 視覺化**：挑有快速揮拍和跳躍的 rally。

## 7. 重現

推論結果和評估輸出放在 repo 外：`/train-data-5-hdd/ctchang/final_project/results/`（`infer/<模型>_all/`、`eval/all5/`）。

```bash
R=/train-data-5-hdd/ctchang/final_project/results
python eval_badminton.py --ref 1103 --out $R/eval/all5 \
    --pred 5view=$R/infer/5view_all baseline_v3=$R/infer/baseline_v3_all temporal_v3=$R/infer/temporal_v3_all \
           smooth_v3=$R/infer/smooth_v3_all smooth_drop_v3=$R/infer/smooth_drop_v3_all \
    --smooth baseline_v3:0.5 baseline_v3:1
python tools/check_eval.py --eval $R/eval/all5 --pred <同上的 --pred>
python tools/plot_results.py summary --eval $R/eval/all5 --out figures/metrics_ref1103.png
```

5 鏡頭推論的指令：`configs/badminton_baseline.yaml`（預設就是 5 鏡頭）加 `--weights /train-data-5-hdd/chenglin/heatformer_finetune/runs/ft_B_1103_v1/best.pth`。
