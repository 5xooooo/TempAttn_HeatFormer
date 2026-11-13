# 從零開始：在共用主機上跑起來

給第一次要在實驗室共用主機上跑這個專案的組員。照順序做完 §1 到 §3，大約 20 分鐘，就能確認環境沒問題。

## 0. 需要哪些東西

程式碼要自己 clone 一份，其他東西都直接讀 chenglin 的目錄，**不用複製**。這些目錄其他帳號可以讀，但不能寫，所以不會改壞。硬碟已經用了九成以上，請不要複製資料。

| 東西 | 位置（`/train-data-5-hdd/chenglin/` 底下） | 大小 | 怎麼取得 |
|---|---|---|---|
| 程式碼 | GitHub `5xooooo/TempAttn_HeatFormer` | 小 | 自己 clone（§1） |
| Python 環境（Python 3.8、torch 1.12、CUDA 11.3） | `heatformer_ws/venv` | 4.3 GB | 直接用，`env.sh` 會設定 |
| SMPL 模型與 joint regressor | `heatformer_ws/HeatFormer/data/base_data` | 115 MB | 直接讀 |
| 官方權重 `model_best_iter3.pth.tar` | `heatformer_ws/HeatFormer/lib/models/pretrain/` | 4 GB | 直接讀 |
| 羽球資料 | `heatformer_finetune/crops_1103` | 62 GB | 直接讀 |

## 1. 一次性設定

**1. 取得 repo 權限。** repo 是 private。請 chenglin 在 GitHub 把你加成 collaborator，然後到信箱或 GitHub 通知接受邀請。

**2. 在主機上建立 SSH key 並加到 GitHub。** 已經有的話可以跳過。

```bash
ssh-keygen -t ed25519            # 一路按 Enter
cat ~/.ssh/id_ed25519.pub        # 複製輸出，貼到 GitHub → Settings → SSH and GPG keys → New SSH key
ssh -T git@github.com            # 看到 "Hi <你的帳號>!" 就成功
```

**3. clone 到自己的目錄。**

```bash
mkdir -p /train-data-5-hdd/$USER && cd /train-data-5-hdd/$USER
git clone git@github.com:5xooooo/TempAttn_HeatFormer.git
cd TempAttn_HeatFormer
git config user.name "<你的名字>"
git config user.email "<你的 GitHub email>"
```

## 2. 每次登入後

```bash
cd /train-data-5-hdd/$USER/TempAttn_HeatFormer
source env.sh
```

`env.sh` 會做三件事：

- 設定路徑用的環境變數，指向上表的共用檔案。
- 把共用 venv 的 `python` 放到最前面，之後直接打 `python` 就好。
- 設定 `GLIBC_TUNABLES`。主機的 glibc 升級過，沒有這個 torch 會載入失敗。

`env.sh` 不會幫你選 GPU。每次執行時用 `--gpu` 指定一張，見 §3。

成功時的輸出長這樣：

```
[env.sh] repo   /train-data-5-hdd/<你的帳號>/TempAttn_HeatFormer
[env.sh] python /train-data-5-hdd/chenglin/heatformer_ws/venv/bin/python
[env.sh] data, checkpoint and SMPL files found
```

如果出現 `missing:`，代表那個檔案找不到，先檢查路徑。

想改用別的資料或權重，在 `source env.sh` **之前** export 對應的變數即可，例如 `export HEATFORMER_CKPT=/my/ckpt.pth.tar`。

## 3. 確認能跑

三個檢查合計大約 10 分鐘：單元測試約 7 分鐘，推論約 1.5 分鐘，訓練約 1.5 分鐘。

每個指令都要指定一張 GPU。先執行 `nvidia-smi`，找一張記憶體用量接近 0 的卡，下面以 0 號為例。訓練和推論用 `--gpu` 指定。單元測試沒有命令列參數，改用 `CUDA_VISIBLE_DEVICES` 指定。

```bash
# (1) 單元測試：真實資料 + 官方權重，全部要 OK
CUDA_VISIBLE_DEVICES=0 python -m unittest discover -s tests

# (2) 推論 1 條 test rally（官方權重、原版模型）
python infer_badminton.py --cfg configs/badminton_baseline.yaml --split test --max_rallies 1 --out outputs/check_infer --gpu 0

# (3) temporal 模型訓練 4 步，並做一次小驗證
python train_badminton.py --cfg configs/badminton_temporal.yaml --name check_train \
    --max_steps 4 --val_every 4 --val_max 4 --log_every 1 --gpu 0
```

各自成功的樣子：

- 單元測試最後一行是 `OK`，共 33 個。
- 推論最後印出兩行 `saved outputs/check_infer/250111_1/1_01_00_0.npz ...` 和 `..._1.npz ...`，兩位球員各一個檔案。球員 0 用官方權重時是 MPJPE 104.4 mm、PA-MPJPE 42.7 mm。
- 訓練最後印出 `done. best PA-MPJPE ...`，`outputs/runs/check_train/` 裡有 `best.pth`、`last.pth`、`log.csv`、`config.yaml`。

過程中的 `WARNING: You are using a SMPL model, with only 10 shape coefficients.` 是正常的，可以忽略。檢查完可以刪掉 `outputs/check_infer` 和 `outputs/runs/check_train`。

三個都過，環境就沒問題了。接下來怎麼訓練、推論、調參數，看 [temporal.md](temporal.md) §0 和 [settings.md](settings.md)。

## 4. 共用主機上的規則

- **一個實驗只用一張 GPU，而且要自己指定。** 開跑前用 `nvidia-smi` 找空閒的卡，再用 `--gpu N` 指定。沒指定時程式會直接報錯，不會自己挑卡。別人的程序不要動。
- **輸出都寫在自己 repo 的 `outputs/` 底下。** 這個資料夾已經被 `.gitignore` 排除。
- **不要 commit 權重、資料、影片、圖片或 `outputs/`。** `.gitignore` 已經擋掉大部分，`git add` 前還是看一下 `git status`。
- **在自己的分支上工作。** 用 `git checkout -b feat/<內容>` 開分支，push 後開 PR，不要直接 push 到 `main`，也不要 force push。
- **長時間的訓練用 `tmux` 或 `nohup` 跑。** 這樣斷線也不會中斷。訓練 20000 步大約要 18 小時，跑之前先和組員確認 GPU。
- **共用的 venv 不能裝套件。** 需要新套件時找 chenglin，或照 §6 自己建一個 venv。

## 5. 常見錯誤

| 錯誤訊息 | 原因與處理 |
|---|---|
| `No GPU selected` | 沒有指定 GPU。加上 `--gpu N`，或先設定 `CUDA_VISIBLE_DEVICES=N` |
| `Choose a GPU for the tests` | 跑單元測試前沒有指定 GPU。在指令前面加 `CUDA_VISIBLE_DEVICES=N` |
| `cannot enable executable stack` | 沒有 `source env.sh`，少了 `GLIBC_TUNABLES` |
| `ModuleNotFoundError: No module named 'torch'` | 用到系統的 python。先 `source env.sh`，再用 `which python` 確認 |
| `CUDA out of memory` | 那張卡有人在用，或 `SEQ_LEN` 超過 10（單張 3090 的訓練上限）。換一張卡，或把 `SEQ_LEN` 調小 |
| `Permission denied` | 程式想寫進共用目錄。檢查 `--out` / `--out_root` 是否指到自己的 repo |
| `fatal: Could not read from remote repository` | SSH key 沒加到 GitHub，或還沒被加成 collaborator |

## 6. 不在這台主機上跑

需要自己準備三樣東西：

1. **環境。** 套件版本在 `environment/requirements_badminton.txt`，檔頭有安裝指令。`pytorch3d` 和幾個 `git+` 套件可能要從原始碼編譯。
2. **SMPL 模型與 base data。** SMPL 依授權要自己到 [SMPL](https://smpl.is.tue.mpg.de/) 和 [SMPLify](https://smplify.is.tue.mpg.de/) 網站註冊下載。其他 base data 的下載連結在[原版 HeatFormer README](https://github.com/kyotovision-public/HeatFormer#data-preparation) 的 Data preparation 段落。這些檔案不能放進 repo，也不能轉傳。
3. **權重與資料。** 官方權重的下載連結在[原版 README](https://github.com/kyotovision-public/HeatFormer#training) 的 Training 段落。羽球資料請找 chenglin。

沒有羽球資料也能先跑通流程：在指令最後加 `DATASET.BADMINTON_FAKE True`，就會用隨機資料。
