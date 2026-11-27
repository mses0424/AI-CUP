"""報告「陸、分析與結論」的數據（在專案根目錄執行：python report/analysis.py）：候選池自我驗證（每池 600 題，一半 1 盤、一半 2 盤）。"""
import json, sys
import numpy as np
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
sys.path[:0] = [ROOT, ROOT + "/pipeline"]
from gostyle.scoring import contest_score, standardize
from predict import combine

f = json.load(open("configs/fusion_pool.json"))
def csls(s): return s - f["csls_lambda"] * np.sort(s, 0)[-f["csls_k"]:].mean(0)[None]
def rank_of_true(s, ans): return (s > s[np.arange(len(ans)), ans][:, None]).sum(1) + 1

out = {}
for P in ("public2", "private2"):
    z = np.load(f"scores/selfcheck/src_ftpool_a_cand_{P}.npz"); ans = z["answers"]; sizes = z["sizes"]
    base = combine({k: z[k] for k in ("ret", "mean", "kde")}, f["weights"])
    pp = np.load(f"scores/selfcheck/src_pp_selfcheck_{P}.npz")["pp"]
    fused = csls(base + 0.36 * base.std() * standardize(pp))
    S = {"ret": z["ret"], "mean": z["mean"], "kde": z["kde"], "pp": pp, "fused": fused}
    res = {}
    for k, v in S.items():
        _, per = contest_score(v, ans); r = rank_of_true(v, ans)
        res[k] = {"all": per.mean(), "1": per[sizes == 1].mean(), "2": per[sizes == 2].mean(),
                  "top1": (r == 1).mean(), "top5": (r <= 5).mean(), "top20": (r <= 20).mean(), "ranks": r.tolist()}
    res["sizes"] = sizes.tolist()
    out[P] = res
    print(P, {k: {m: round(v[m], 4) for m in ("all", "1", "2", "top1", "top5", "top20")} for k, v in res.items() if k != "sizes"})
json.dump(out, open("report/analysis.json", "w"))
