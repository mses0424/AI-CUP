# AI CUP 2026 圍棋棋力與風格預測：競賽一，從圍棋棋譜集辨識玩家

給定一位玩家的查詢棋局，從對應的候選池中找出下棋者，輸出 Top-5。

| 測試集 | 每題盤數 | 候選池 | 執色 |
|---|---|---|---|
| 原測試集 | 5–20 盤 | 400 位候選，每人 100 盤 | 只有黑棋 |
| 新增測試集 | 1、2、3、5 盤 | 600 位候選，每人 10 盤 | 黑白混合 |

**最終上傳**（最後一次上傳，即計分版本）的 Public 分數是 **0.8543667**，Public 排行榜第 27/136 名。上傳檔在 [results/submission_player.csv](results/submission_player.csv)。

## 方法概要

每題對每位候選算出數個分數來源，逐題標準化後加權融合，最後做 CSLS 修正，取前五名。

| 來源 | 內容 | 主要程式 |
|---|---|---|
| 檢索 `ret` | 9 組稀疏 n-gram 特徵（手順前綴、定式、棋形、落點、應手、對手指紋），以 Dirichlet 平滑語言模型打分，不需訓練 | [gostyle/retrieval.py](gostyle/retrieval.py) |
| 神經 `mean`、`kde` | 風格編碼器：每手一個 token，經 Transformer、注意力池化與 BNNeck 得到棋局向量 | [gostyle/model.py](gostyle/model.py)、[pipeline/train.py](pipeline/train.py) |
| 棋力似然 `pp` | 凍結的棋力條件落子骨幹，加上玩家偏好頭，算查詢棋局每手的對數似然 | [gostyle/playerpol.py](gostyle/playerpol.py)、[pipeline/playerpol_score.py](pipeline/playerpol_score.py) |

最終上傳檔各部分的組成：

| 部分 | 編碼器 | 其他來源 | 融合設定 |
|---|---|---|---|
| `pub_`、`priv_`（原測試集） | 基底編碼器 | 檢索 | [configs/fusion.json](configs/fusion.json) |
| `priv2_`（新增，Private） | U1：基底編碼器以該池候選全部 10 盤微調 | 檢索、`pp` | [configs/fusion_pool_pp.json](configs/fusion_pool_pp.json)（ret 0.5、mean 3、kde 1、pp 1.5，CSLS k=10、λ=0.75） |
| `pub2_`（新增，Public） | U1，與大型編碼器（寬 512、10 層）的同設定微調版平均 | 檢索、`pp` | 同上 |

規則遵守：

- **Public 與 Private 兩個候選池各自微調、各自打分，從不混用。**
- 融合權重只在「候選池自我驗證」上調整：每位候選 8 盤當候選、1–2 盤當查詢，不使用測試題答案。
- 測試題沒有人工標註，也沒有拿來當偽標籤。

## 資料夾結構

```
├── run_final.sh          重現流程的總腳本（各階段見下方）
├── requirements.txt
├── configs/              融合權重設定（json）
├── gostyle/              共用函式庫：資料格式、圍棋規則、模型、檢索、打分
├── pipeline/             最終方法用到的所有執行程式（資料處理 → 訓練 → 預測）
├── rank_trunk/           棋力條件落子骨幹的訓練程式（獨立的小專案，有自己的 gostyle/）
├── experiments/          報告中「沒有成功的嘗試」與賽後實驗，不影響最終結果
├── weights/              模型權重（不在 Git 內，見 weights/README.md 的雲端連結）
├── scores/               棋力似然 pp 的正式分數；selfcheck/ 為自我驗證的各來源分數
├── results/              最終上傳檔 submission_player.csv
├── report/               報告圖表的分析與繪圖程式、圖檔、報告 Word 產生器
└── tests/                規則回放、D4 變換、資料隔離的單元測試
```

### gostyle/（函式庫）

| 模組 | 內容 |
|---|---|
| `store.py` | GameStore：把棋譜存成 numpy 陣列（落點、顏色、提子、氣數、旗標、玩家、棋力），可 memmap 讀取 |
| `engine.py` | 以 numba 實作的圍棋規則回放（提子、氣數、劫） |
| `data.py` | 訓練批次取樣（每批 P 位玩家 × K 盤）、整批 D4 變換、開局遮蔽與截斷 |
| `model.py` | 風格編碼器 `GoStyleEncoder`、BNNeck、Sub-center ArcFace、玩家原型對比損失 |
| `policy.py` | 分棋力落子模型（產生落子品質特徵） |
| `policy_v2.py`、`playerpol.py` | 棋力條件落子骨幹與玩家偏好頭 |
| `retrieval.py` | 9 組稀疏特徵與 Dirichlet 平滑打分 |
| `scoring.py` | 官方評分（第 r 名得 e^−(r−1)）、逐題標準化、mean／kde 分數、讀取正式題 |
| `tasks.py` | 驗證切分（fold）與本機模擬題 |
| `rerank.py` | 前 20 名重排序器（只用於 experiments/） |

### pipeline/（執行程式，請在專案根目錄執行）

| 程式 | 輸入 | 輸出 |
|---|---|---|
| `preprocess.py` | `data/raw/*.csv` | `data/processed/<store>/`（`--ver 2` 處理新增測試集，store 名稱加 2） |
| `inspect_test_data.py` | `data/processed/` | 測試集分布、重複與洩漏檢查（印出） |
| `train_policy.py` | 訓練集 store | `runs/policy/policy.pt` |
| `policy_features.py` | store、落子模型 | `<store>/policy.npy`（每手落子品質） |
| `train.py` | 訓練集與候選池清單（`--pseudo`） | `runs/<name>/last.pt`、`log.jsonl` |
| `make_pool_split.py` | 候選池 store | 候選池訓練清單 json（`--all` 為 10 盤全給，否則 8 盤） |
| `pool_selfcheck.py` | 編碼器、候選池 | 自我驗證分數，`--dump` 存各來源分數 npz |
| `tune_fusion_pool.py` | 自我驗證分數 npz | 融合權重與 CSLS 參數 |
| `train_playerpol.py` | 訓練集、骨幹 | `runs/<name>/head.pt` |
| `playerpol_score.py` | 偏好頭、候選池與測試題 | `scores/src_pp_<mode>_<pool>.npz`（鍵 `pp`、`rank`） |
| `predict.py` | 編碼器、融合設定、額外分數（`--extra`） | 單一部分的答案 csv |
| `make_submission.py` | 四個部分的 csv | `submission_player.csv`（1,600 列，並檢查格式、前綴與重複） |

## 環境

| 項目 | 版本 |
|---|---|
| 作業系統 | Ubuntu 24.04 |
| GPU | 2 × RTX 2080 Ti（11GB）。每個模型都能在單張上訓練 |
| 套件 | Python 3.13、PyTorch 2.5.1（CUDA 12.1）、NumPy 2.2、pandas、SciPy、numba |

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
```

`tests/` 另外需要 `sgfmill`；`report/build.py` 需要 `python-docx`。

## 執行

把官方 CSV（訓練集、11/04 測試集、11/11 新增測試集）放進 `data/raw/`（可含子資料夾，程式會遞迴搜尋）：

```bash
mkdir -p data/raw
# 需要的檔名：train_*.csv、player_identification_candidates_{public,private}.csv、
# player_identification_test_{public,private}.csv，以及新增測試集的 candidates2／test2 版本
```

### A. 用已訓練模型直接產生上傳檔（約 1 小時）

1. 依 [weights/README.md](weights/README.md) 下載模型並解壓縮。
2. 依序執行：

```bash
bash run_final.sh prepare     # CSV → GameStore
bash run_final.sh features    # 落子品質特徵（weights/policy.pt）
bash run_final.sh release     # 產生 submissions/submission_player.csv
```

- `release` 預設直接讀 `scores/` 的 pp 分數；加 `RECOMPUTE_PP=1` 會用 `weights/pp_a_head.pt` 重算。
- 已驗證：以 PyTorch 2.5.1 執行時，產生的 `pub_`、`priv_`、`priv2_` 三部分與計分上傳檔逐字相同，Private 排行榜用到的兩部分都包含在內。改用較新版 PyTorch（實測 2.15）時，因浮點運算的細微差異，少數題目分數接近的第 2–5 名會互換順序，第 1 名完全相同。
- `pub2_` 部分少了已不存在的大型編碼器，因此會是「U1 + pp」版本，與計分版本不同。

### B. 從頭訓練

| 階段 | 指令 | 耗時（單張 2080 Ti） | 產出 |
|---|---|---|---|
| 1 | `bash run_final.sh prepare` | 數分鐘 | `data/processed/*` |
| 2 | `bash run_final.sh policy` | 約 2.5 小時 | `runs/policy/` 與各資料集的落子品質特徵 |
| 3 | `bash run_final.sh base` | 約 12 小時 | 基底編碼器 `runs/final/last.pt` |
| 4 | `bash run_final.sh old` | 約 30 分 | `submissions/public.csv`、`private.csv` |
| 5 | `bash run_final.sh pool` | 4 × 約 3.5 小時 | `runs/u1_*`；`runs/u1s2_*` 只有 `submit_ens2` 會用到 |
| 6 | `bash run_final.sh policy_fold0` | 約 2.5 小時 | 排除驗證玩家的落子特徵 `data/processed_fold0/` |
| 7 | `bash run_final.sh big` | 約 2–3 天 | 大型編碼器與 `runs/u1big_public2` |
| 8 | `bash run_final.sh trunk` | 約 40 小時 | `rank_trunk/models/policy_v4big_last.pt` |
| 9 | `bash run_final.sh pp` | 約 2 小時 | `runs/pp_a/head.pt`、`runs/src_pp_real_*.npz` |
| 10 | `bash run_final.sh submit` | 約 30 分 | `submissions/submission_player.csv` |

其他階段：

- `bash run_final.sh selfcheck`：重跑候選池自我驗證與融合權重調整。
- `bash run_final.sh submit_ens2`：產生 Public 0.857 的版本（兩池都用 U1 兩個種子平均 + pp）。它不是最後一次上傳，所以不是計分版本。

補充：

- 大型編碼器第一段 lr 2e-4，約第 4 萬步後發散，取驗證最佳的 `best.pt`；第二段起加入梯度裁剪與溫度下限。
- 偏好頭依 30,000 步的學習率排程訓練，取第 5,000 步的存檔（`--stop-at 5000`）。
- 訓練可用 `--resume` 接續。

### 報告圖表

```bash
python report/analysis.py     # 讀 scores/selfcheck/ → report/analysis.json
python report/make_figs.py    # → report/figures/fig1–6
```

## 外部資源與揭露

- **外部資源**：未使用外部棋譜。最終上傳檔也未使用 KataGo 或其他預訓練權重，所有模型都只用官方訓練資料從頭訓練。
- **資料**：官方資料（日本棋院幽玄網站棋譜，主辦單位已取得授權）不包含在本 repo 內，請向競賽主辦單位取得。
- **生成式 AI**：程式碼、實驗腳本與報告初稿由生成式 AI（Anthropic Claude Code）協助撰寫，依競賽規則揭露。
- **參考文獻**：
  - McIlroy-Young, R., Wang, R., Kleinberg, J., Sen, S., & Anderson, A. (2021). Detecting individual decision-making style: Exploring behavioral stylometry in chess. *NeurIPS 34*.
  - McIlroy-Young, R., Wang, R., Sen, S., Kleinberg, J., & Anderson, A. (2022). Learning models of individual behavior in chess. *KDD 2022*, 1253–1263.
  - Deng, J., Guo, J., Liu, T., Gong, M., & Zafeiriou, S. (2020). Sub-center ArcFace. *ECCV 2020*, 741–757.
  - Conneau, A., Lample, G., Ranzato, M., Denoyer, L., & Jégou, H. (2018). Word translation without parallel data (CSLS). *ICLR 2018*.
  - Luo, H., Gu, Y., Liao, X., Lai, S., & Jiang, W. (2019). Bag of tricks and a strong baseline for deep person re-identification (BNNeck). *CVPRW 2019*.
