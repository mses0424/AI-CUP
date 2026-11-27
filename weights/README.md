# 模型權重

模型檔太大，沒有放進 Git，請從雲端下載。

- **下載連結：<https://drive.google.com/file/d/1-FOk2jRePEiJPqy4uiZx-I6c1HKmk4hS/view?usp=sharing>**
- 壓縮檔：`aicup2026-go-player-id_weights.zip`（約 316MB）。SHA-256：`1470a432470ceceb06ed51914a1f39737a538d7dacf552491858325868757589`

在專案根目錄解壓縮，檔案會放到 `weights/`：

```bash
unzip aicup2026-go-player-id_weights.zip
sha256sum -c weights/SHA256SUMS
```

| 檔案 | 內容 | 用在 |
|---|---|---|
| `final.pt` | 基底風格編碼器（寬 384、6 層，含 EMA 權重與 ArcFace 分類頭） | 原測試集 `pub_`、`priv_` |
| `u1_public2.pt` | 基底編碼器以 Public 候選池 10 盤微調（U1，種子 2026） | 新增測試集 `pub2_` |
| `u1_private2.pt` | 基底編碼器以 Private 候選池 10 盤微調（U1，種子 2026） | 新增測試集 `priv2_` |
| `policy.pt` | 分棋力落子模型（8 塊、64 通道），用來產生落子品質特徵 | `run_final.sh features` |
| `policy_v4big_last.pt` | 棋力條件落子骨幹（15 塊、192 通道＋6 個棋力塊） | 棋力似然 pp |
| `pp_a_head.pt` | 玩家偏好頭（第 5,000 步），內部記錄的骨幹路徑為 `weights/policy_v4big_last.pt` | 棋力似然 pp |

說明：

- 編碼器存檔只保留推論需要的 `cfg`、`ema`、`head`、`players`，訓練用的最佳化器狀態已移除。我們已驗證預測結果與原始存檔逐字相同。
- 計分版本的 `pub2_` 另外平均了大型編碼器 `u1big_public2`，它的權重已不在，可依 `run_final.sh big` 重新訓練，再放到 `weights/u1big_public2.pt`。
