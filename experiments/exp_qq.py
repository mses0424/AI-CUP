"""題目之間互相借證據（答案可重複的新題型）：兩題的候選分數形狀很像 → 很可能是同一人 → 互相加分。
S'_i = S_i + α Σ_j w_ij S_j，w 為與第 i 題最像的 k 題（依分數列的相關係數）做 softmax(β·r)。
    python experiments/exp_qq.py runs/simrep_s*.npz
"""
import os as _os, sys as _sys  # 讓 experiments/ 內的程式能 import gostyle 與 pipeline/ 的模組
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "pipeline")]
import itertools
import json
import sys

import numpy as np

from gostyle.scoring import contest_score, standardize
from predict import combine

f = json.load(open("configs/fusion_pool.json"))


def base_scores(z):
    s = combine({k: z[k] for k in ("ret", "mean", "kde")}, f["weights"])
    return standardize(s - f["csls_lambda"] * np.sort(s, 0)[-f["csls_k"]:].mean(0)[None])


def propagate(S, alpha, k, beta, iters=1, mode="corr"):
    Z = standardize(S)
    if mode == "corr":
        R = Z @ Z.T / Z.shape[1]
    else:  # 只看前 50 名候選的分數形狀
        top = np.argsort(-Z, 1)[:, :50]
        M = np.zeros_like(Z); np.put_along_axis(M, top, np.take_along_axis(Z, top, 1), 1)
        Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
        R = Mn @ Mn.T
    np.fill_diagonal(R, -np.inf)
    nb = np.argsort(-R, 1)[:, :k]
    r = np.take_along_axis(R, nb, 1)
    w = np.exp(beta * (r - r.max(1, keepdims=True))); w /= w.sum(1, keepdims=True)
    gate = r.max(1, keepdims=True)
    out = Z
    for _ in range(iters):
        out = Z + alpha * (w[..., None] * out[nb]).sum(1)
    return out


files = sys.argv[1:]
zs = [np.load(p) for p in files]
base = [base_scores(z) for z in zs]
b0 = np.mean([contest_score(S, z["answers"])[0] for S, z in zip(base, zs)])
print(f"基準（融合+CSLS）平均 {b0:.4f}")
res = []
for mode, alpha, k, beta, it in itertools.product(("corr", "top50"), (0.1, 0.2, 0.35, 0.5, 0.75), (1, 3, 5, 10), (5, 20), (1, 2)):
    sc = [contest_score(propagate(S, alpha, k, beta, it, mode), z["answers"])[0] for S, z in zip(base, zs)]
    res.append((np.mean(sc), np.min(np.array(sc) - [contest_score(S, z["answers"])[0] for S, z in zip(base, zs)]), mode, alpha, k, beta, it))
res.sort(reverse=True)
for r in res[:12]:
    print(f"{r[0]:.4f}（{r[0]-b0:+.4f}，最差一組 {r[1]:+.4f}） mode={r[2]} α={r[3]} k={r[4]} β={r[5]} iters={r[6]}")
