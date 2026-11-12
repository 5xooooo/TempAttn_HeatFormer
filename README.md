# TempAttn_HeatFormer

在 [HeatFormer](https://github.com/kyotovision-public/HeatFormer)（CVPR 2025）上加入 temporal attention，用於羽球的多視角人體網格重建。

HeatFormer 一次只看一幀。我們在它的 neural optimizer 裡加了一層跨時間的 attention，讓每一幀能參考同一段影片前後幀的特徵。這個模組初始為恆等映射，所以沒訓練之前，輸出和原版完全一樣。設定關閉時，程式走的就是原版 HeatFormer。

## 快速開始

在實驗室共用主機上，第一次使用請照 [docs/setup.md](docs/setup.md) 設定，大約 20 分鐘。之後每次登入：

```bash
cd /train-data-5-hdd/$USER/TempAttn_HeatFormer
source env.sh        # 設定路徑、Python 環境，並挑一張空閒的 GPU

# 原版 HeatFormer + 官方權重，直接對 test 推論
python infer_badminton.py --cfg configs/badminton_baseline.yaml --split test --out outputs/infer/official

# 訓練 temporal attention（從官方權重開始）
python train_badminton.py --cfg configs/badminton_temporal.yaml --name temporal_v1

# 用訓練好的權重推論
python infer_badminton.py --cfg configs/badminton_temporal.yaml --split test \
    --weights outputs/runs/temporal_v1/best.pth --out outputs/infer/temporal_v1
```

## 文件

| 文件 | 內容 |
|---|---|
| [docs/setup.md](docs/setup.md) | 從零開始：取得程式碼、環境、資料，確認能跑，常見錯誤 |
| [docs/temporal.md](docs/temporal.md) | 使用說明：指令、資料格式、模型介面、推論輸出欄位 |
| [docs/settings.md](docs/settings.md) | 設定檔：和官方的差別、每個參數怎麼調、怎麼做 ablation |
| [docs/model_changes.md](docs/model_changes.md) | 模型改動：和官方 HeatFormer 的逐項程式差異 |
| [docs/temporal_notes.md](docs/temporal_notes.md) | 設計決定、測試結果、記憶體與速度、已知問題 |

## 目錄

```
configs/
  badminton_baseline.yaml     原版 HeatFormer（對照組）
  badminton_temporal.yaml     加 temporal attention
train_badminton.py            訓練入口
infer_badminton.py            推論入口，兩種模型輸出同一格式
env.sh                        共用主機的環境設定
lib/models/temporal.py              temporal attention 模組
lib/models/HeatFormer_temporal.py   加了 temporal attention 的 HeatFormer
lib/dataset/badminton*.py           羽球資料（逐幀、序列）
tests/                        單元測試：python -m unittest discover -s tests
tools/                        開發用的檢查腳本
outputs/                      所有輸出（不進 git）
```

原版 HeatFormer 的檔案大多沒有修改，包括 `train.py`、`eval.py`、`eval_BEHAVE.py`、`asset/`、`environment/` 原有的檔案和原版模型程式。只有三個檔案加了預設關閉的分支：`lib/core/config.py` 加了新的設定項，`lib/core/trainer.py` 和 `lib/dataset/data_loaders.py` 只在開啟 temporal 或選用羽球資料時才走新的路徑。原版在 Human3.6M / MPI-INF-3DHP 上的用法請看[原版 README](https://github.com/kyotovision-public/HeatFormer#readme)。

## 致謝與授權

本專案基於 Yuto Matsubara 與 Ko Nishino 的 HeatFormer，原始程式以 MIT License 釋出，見 [LICENSE](LICENSE)。使用本專案請引用原論文：

```bibtex
@InProceedings{Ymatsubara_2025_CVPR,
    author    = {Matsubara, Yuto and Nishino, Ko},
    title     = {HeatFormer: A Neural Optimizer for Multiview Human Mesh Recovery},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2025},
}
```

SMPL 模型受其[授權條款](https://smpl.is.tue.mpg.de/)約束，不包含在本 repo 中。
