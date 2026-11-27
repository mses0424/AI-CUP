# experiments/：沒有採用的實驗

這裡是報告「陸、分析與結論」中提到的實驗程式，**不影響最終上傳檔**，重現最終結果不需要執行。

- 請在專案根目錄執行，例如 `python experiments/sim_repeat.py`。
- 多數程式讀取的是當時的中間檔（`runs/` 下的模型與分數），需要先依各檔開頭的說明產生。

| 程式 | 內容 | 結論 |
|---|---|---|
| `diag_v2.py` | 診斷新增測試集比訓練集模擬題難的原因 | 真實候選池本身較難，不是資料分布偏移 |
| `sim_repeat.py` | 模擬新增測試集「答案可重複」的題目結構 | 用於比較打分方法 |
| `exp_scoring_v2.py` | 新增題型的神經分數算法（同色原型、kde β、CSLS） | 採用 CSLS，其他無提升 |
| `exp_sizefusion.py` | 依查詢盤數分別調融合權重 | 留一驗證無提升 |
| `exp_qq.py` | 題目之間互相借證據 | +0.001，屬雜訊 |
| `exp_opponent.py` | 從對手視角產生的向量 | 單獨 0.30–0.36，但降低融合分數 |
| `train_rerank.py`、`rerank_eval.py` | 前 20 名的交叉注意力重排序器（使用 `gostyle/rerank.py`） | 自我驗證降分 |
| `rank_lik.py`、`exp_ranklik.py` | 只用棋力似然（沒有個人偏好）的分數來源 | 與 pp 相當，最終採用 pp |
| `deepfeat.py`、`train_deep.py` | 賽後實驗：凍結骨幹的每手 200 維深層特徵加上新的 Transformer | 自我驗證融合 +0.006～+0.015，未上傳驗證 |
