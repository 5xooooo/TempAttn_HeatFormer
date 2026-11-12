# 模型改動：和官方 HeatFormer 的差異

給要讀或修改模型程式的組員。這份只講模型本身，訓練與推論腳本的差異看 [settings.md](settings.md)，設計理由看 [temporal_notes.md](temporal_notes.md)。

## 總覽

官方的 `lib/models/HeatFormer.py` **完全沒有修改**。加了 temporal attention 的模型是它的子類別 `HeatFormerTemporal`，放在 `lib/models/HeatFormer_temporal.py`。

| 檔案 | 狀態 | 內容 |
|---|---|---|
| `lib/models/HeatFormer.py` | 沒有修改 | 官方原版。`MODEL.TEMPORAL.ENABLE: False` 時建出來的就是它 |
| `lib/models/HeatFormer_temporal.py` | 新增 | 子類別 `HeatFormerTemporal`，以及載入官方權重的函式 |
| `lib/models/temporal.py` | 新增 | temporal attention 模組 `TemporalAttention` |
| `lib/models/build.py` | 新增 | 依設定決定建哪個 class、用哪個 fuser、怎麼載權重 |

`HeatFormerTemporal.forward` 是從官方 `forward` 複製後再改的。和官方相比有下面七處差異，其中**只有第 1 項改變計算結果**。第 2 項是可選模式，預設和官方相同。第 3 到 6 項不影響輸出。第 7 項只影響訓練。

| # | 改動 | 影響 |
|---|---|---|
| 1 | 加入 temporal attention | 改變計算。剛載入官方權重時是恆等映射 |
| 2 | 根關節對齊可選 GT 或三角測量 | 預設 GT，和官方相同 |
| 3 | 多輸出 `transl`、`pgt` 欄位 | 只是多存資料 |
| 4 | 凍結模組分批呼叫 | 數值相同，只省記憶體 |
| 5 | 視角數從輸入讀取 | 數值相同 |
| 6 | `.squeeze()` 改成 `.flatten(1)` | 數值相同 |
| 7 | 訓練時凍結模組維持 eval 模式 | 只影響訓練，推論相同 |

`calculate_loss`、decoder、`decpose_smpl` / `decshape_smpl`、SMPL 更新、heatmap 產生方式，以及所有子模組，都直接沿用官方程式。

## 1. 加入 temporal attention

### 插入位置

neural optimizer 每一輪迭代裡，decoder 先在 5 個視角之間做 cross-attention，輸出每個視角的特徵 `xc`，接著由 `decpose_smpl` / `decshape_smpl` 算出 pose 和 shape 的更新量。temporal attention 插在這兩步之間：

```
官方：Decoder（跨視角） → xc → decpose_smpl / decshape_smpl → 更新 SMPL
新版：Decoder（跨視角） → xc → TemporalAttention（跨時間） → decpose_smpl / decshape_smpl → 更新 SMPL
```

`forward` 裡算完 `xc`（query type 3 分支的最後一行）之後加了這一行：

```diff
                     xc = rearrange(self.avgpool_smpl(query_out).flatten(1), '(b v) c -> b v c',  b=batch_size)
+
+                # ---- temporal attention: xc is (B*T, V, C), mixed along T for each view ----
+                xc = self.temporal(xc, seq_len)
 
                 global_orient = rearrange(pose, '(b v) p -> b v p', b=batch_size)[:, :, :6]
```

`forward` 的參數也多了 `seq_len`：

```diff
-    def forward(self, target, eval=False, epoch=0):
+    def forward(self, target, eval=False, epoch=0, seq_len=None):
```

### 資料排列

時間軸在進模型前已經併進 batch 軸，所以模型收到的每個 tensor 都是 `(B·T, V, ...)`。排列順序是同一段的 T 幀相鄰，也就是 `(b t)`。`seq_len` 告訴模組 T 是多少，模組內部再把它拆開：

```
xc: (B·T, V, C)  →  (B·V, T, C)  →  attention 沿 T  →  (B·V, T, C)  →  (B·T, V, C)
```

併軸和拆軸的工具是 `lib/utils/temporal_utils.py` 的 `fold_time` / `unfold_time`。

### 模組結構（`lib/models/temporal.py`）

```python
x = rearrange(xc, '(b t) v c -> (b v) t c', t=seq_len)
h = self.proj_in(self.norm(x)) + self.pos_embed[:, :seq_len]   # LayerNorm → Linear 2304→512 → 位置編碼
h, _ = self.attn(h, h, h, need_weights=False)                  # 8-head self-attention，沒有 mask
x = x + self.proj_out(h)                                       # Linear 512→2304，殘差
```

| 性質 | 說明 |
|---|---|
| attention 範圍 | 每個視角各自在自己的 T 幀之間做 attention，不跨視角。跨視角仍由原版 decoder 負責 |
| 方向 | 雙向，沒有 mask，每一幀都看得到前後幀 |
| 迭代間共用 | 3 輪迭代用同一個模組、同一組參數 |
| 初始為恆等 | `proj_out` 的權重和 bias 初始化為零，所以剛建好時輸出等於輸入 |
| 參數量 | 約 345 萬，是唯一新增的參數 |
| T 可變 | 位置編碼表長度為 `MAX_LEN`（預設 64）。訓練和推論可以用不同的 T |
| 跳過條件 | `seq_len` 為 `None` 或 1、或模組關閉時，直接回傳輸入 |

模組在建構子裡建立，寬度和 head 數來自設定 `MODEL.TEMPORAL`：

```python
context_dim = self.decpose_smpl.in_features        # 2304 = ViT 1280 + HeatEncoder 1024
tcfg = cfg.MODEL.TEMPORAL
self.temporal = TemporalAttention(dim=context_dim, hidden_dim=tcfg.DIM, heads=tcfg.HEADS,
                                  max_len=tcfg.MAX_LEN, enable=tcfg.ENABLE)
```

### 載入官方權重

官方 checkpoint 沒有 temporal 模組的權重，所以不能用 `strict=True` 載入。`load_heatformer_state_dict` 用 `strict=False` 載入後會做兩項檢查，任何一項不符合就直接報錯：

- checkpoint 裡的每個權重都必須被用到，不允許多出來的 key。
- 缺少的 key 只能是 `temporal.` 開頭的。

所以除了 temporal 模組，其他權重一定和官方完全相同。

## 2. 根關節對齊：GT 或三角測量

每輪迭代要把 SMPL 估計放回相機座標，才能畫下一輪用的 heatmap，這需要一個根關節位置。官方 `HeatFormer.py` 固定用 GT，官方另一個檔案 `HeatFormer_pseudo_gt.py` 改用 fuser 三角測量的結果。新版把兩者合在一起，用 `MODEL.TEMPORAL.ALIGN` 切換：

```diff
             out_dict = self.run_fuser(target)
             if self.cfg.MODEL.FUSE_TYPE == 'NO':
                 j2d = out_dict['j2d_NoFuse']
+                pgt = out_dict.get('j3d_NoFuse')
             elif self.cfg.MODEL.FUSE_TYPE == 'SCORE':
                 j2d = out_dict['j2d_ScoreFuse']
+                pgt = out_dict.get('j3d_ScoreFuse')
+
+            if self.align == 'pgt':
+                ref_3d = pgt
+            else:
+                ref_3d = target['c_3d']
```

後面兩處原本寫死 `target['c_3d']` 的地方改用 `ref_3d`：

```diff
-                gt_3d = rearrange(target['c_3d'], 'b v j c -> (b v) j c')
+                ref_3d_flat = rearrange(ref_3d, 'b v j c -> (b v) j c')
 ...
-                transl = gt_3d[:, 0] - pred_3d[:, 0]
+                transl = ref_3d_flat[:, 0] - pred_3d[:, 0]
```

```diff
                 heatmap_cur_smpl, pose, betas, cam, smpl_init = self.smpl.make_init_heatmap(
                     K=target['camera_param']['K'],
-                    joints_3d_cam=target['c_3d'],
+                    joints_3d_cam=ref_3d,
```

| `ALIGN` | 根關節來源 | 對應官方 | fuser |
|---|---|---|---|
| `'gt'`（預設） | GT 3D 關節 | `HeatFormer.py` | `adafuse.py` |
| `'pgt'` | 三角測量的 3D 關節 | `HeatFormer_pseudo_gt.py` | `adafuse_for_eval_mm.py`（會做三角測量） |

fuser 的切換在 `build.py` 的 `build_submodules`。`'gt'` 在推論時也會用到 GT 位置，沒有 GT 的場景要用 `'pgt'`。

## 3. 多輸出 `transl`、`pgt` 欄位

```diff
                 transl = ref_3d_flat[:, 0] - pred_3d[:, 0]
                 regress_3d = pred_3d + transl.unsqueeze(1)
+                preds['transl'] = transl
+                if self.align == 'pgt':
+                    preds['pgt'] = pgt
```

`transl` 是把 root-relative 的 SMPL 輸出移到相機座標所需的平移量，推論後要渲染或算絕對位置時會用到。`eval=True` 且使用 `'pgt'` 時，`smpl_init` 也會多一個 `pgt`。這些都只是多存資料，不影響計算。

## 4. 凍結模組分批呼叫

一段 8 到 16 幀、每幀 5 個視角，一次送進凍結模組會超過 24 GB。其中 fuser 的 epipolar fusion 每幀約需 3.5 GB。所以改成分批呼叫：

| 官方 | 新版 | 每批大小 |
|---|---|---|
| `self.fuser(target)` | `self.run_fuser(target)` | `MODEL.TEMPORAL.FUSER_CHUNK` 幀，預設 2 |
| `self.img_backbone(x)` | `self.run_frozen(self.img_backbone, x)` | `MODEL.TEMPORAL.IMAGE_CHUNK` 張，預設 20 |
| `self.fuse_encoder(x)`（兩處） | `self.encode_heatmap(x)` | 同上 |

這些模組是凍結的，而且處於 eval 模式，每張圖的輸出不受同一批其他圖影響，所以分批的結果和一次送完相同，單元測試有驗證。兩個細節：

- fuser 內部的 `.squeeze()` 不能處理單幀，所以 `run_fuser` 會避免最後一批只剩 1 幀，改成把最後 3 幀放在同一批。
- HeatEncoder 設成可訓練時，`encode_heatmap` 直接呼叫原模組，不分批。

## 5. 視角數從輸入讀取

官方在建構子設定 `self.n_views = cfg.DATASET.NUM_VIEWS`，forward 裡用它來 rearrange。新版改用 forward 開頭從輸入 shape 讀到的 `n_view`，三種 query type 共 9 行：

```diff
-                    kv_x = rearrange(kv_x, '(b v) c h w -> b v c h w', v=self.n_views)
+                    kv_x = rearrange(kv_x, '(b v) c h w -> b v c h w', v=n_view)
```

實際使用時兩者一定相同。fuser 依 `NUM_VIEWS` 建構，視角數不符時 fuser 會先出錯，所以 `DATASET.NUM_VIEWS` 仍然必須等於 `DATASET.USE_VIEWS` 的長度。

## 6. `.squeeze()` 改成 `.flatten(1)`

```diff
-                    xc = rearrange(self.avgpool_smpl(query_out).squeeze(), '(b v) c -> b v c',  b=batch_size)
+                    xc = rearrange(self.avgpool_smpl(query_out).flatten(1), '(b v) c -> b v c',  b=batch_size)
```

query type 2 和 3 各有一處。pooling 後 shape 是 `(N, C, 1, 1)`。`.squeeze()` 在 N=1 時會連第 0 維一起壓掉，`.flatten(1)` 不會。N>1 時兩者結果相同。

query type 2 另外拿掉了 `.to(self.cfg.DEVICE)`，因為 `zeros_like` 本來就建在同一個 device 上。我們用 query type 3，這一處不會被執行到。

## 7. 訓練時凍結模組維持 eval 模式

這是唯一不在 `forward` 裡的行為改動：

```python
    FROZEN = ('fuser', 'img_backbone', 'GCEstimator')

    def train(self, mode=True):
        super().train(mode)
        for name in self.FROZEN:
            getattr(self, name).eval()
        if not self.fuse_encoder_train:
            self.fuse_encoder.eval()
        return self
```

官方沒有覆寫 `train()`，所以 trainer 呼叫 `model.train()` 時，凍結模組也會進入 train 模式。凍結模組雖然在 `torch.no_grad()` 裡、權重不會被梯度更新，但會有兩個副作用：

- ViT 的 drop path 會啟用，比例 0.55，同一張圖每次得到的特徵都不同。
- 2D 偵測器的 BatchNorm 改用當下 batch 的統計值，並持續更新 running stats，會慢慢偏離 checkpoint。

新版讓凍結模組在訓練時也保持推論時的行為。推論本來就是 eval 模式，所以推論結果不受影響。`train_badminton.py` 訓練原版模型時也用同樣的做法，兩組比較的條件一致。但這和官方 `train.py` 的行為不同。

## 怎麼確認沒有改壞

`tests/test_temporal_model.py` 裡有對應的測試：

| 測試 | 確認什麼 |
|---|---|
| 恆等測試 | 剛載入官方權重時，新版每一輪迭代的輸出都和官方 class 相同。同樣分批時差異為 0，和一次送完相比在 1e-5 以內 |
| 權重載入測試 | 只缺 temporal 權重，沒有多出來的 key |
| 訓練測試 | 原版和新版都能經官方 `Trainer` 跑 train / validate |

改了模型之後，跑一次 `python -m unittest discover -s tests` 確認這些測試仍然通過。
