"""離線調 rank_lik 來源：τ（候選棋力後驗的溫度）與融合權重，在候選池自我驗證上看。
    python experiments/exp_ranklik.py public2
"""
import os as _os, sys as _sys  # 讓 experiments/ 內的程式能 import gostyle 與 pipeline/ 的模組
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "pipeline")]
import json
import sys

import numpy as np
from scipy.special import logsumexp

from gostyle.scoring import contest_score, standardize
from predict import combine


def rank_score(llc, llq, qid, n_q, tau, eps=0.0):
    pc = tau * llc.sum(1)                                   # (C, 10)
    lpc = pc - logsumexp(pc, 1, keepdims=True)
    if eps:
        lpc = np.logaddexp(lpc + np.log1p(-eps), np.log(eps / 10))
    q = np.zeros((n_q, 10))
    np.add.at(q, qid, llq)                                  # (Q, 10)
    return logsumexp(q[:, None, :] + lpc[None], 2)          # (Q, C)


def main():
    pool = sys.argv[1]
    r = np.load(f"runs/ranklik_selfcheck_{pool}.npz")
    z = np.load(f"runs/src_ftpool_a_cand_{pool}.npz")
    ans = z["answers"]
    assert (ans == r["answers"]).all()
    f = json.load(open("configs/fusion_pool.json"))
    base = combine({k: z[k] for k in ("ret", "mean", "kde")}, f["weights"])

    def fin(s):
        return contest_score(s - f["csls_lambda"] * np.sort(s, 0)[-f["csls_k"]:].mean(0)[None], ans)[0]
    print(f"{pool} 現有 {fin(base):.4f}")
    n_q = len(ans)
    for tau in (0.05, 0.1, 0.2, 0.5, 1.0):
        for eps in (0.0, 0.05):
            R = rank_score(r["llc"], r["llq"], r["qid"], n_q, tau, eps)
            line = "，".join(f"{w}×{fin(base + w * base.std() * standardize(R)):.4f}" for w in (0.1, 0.2, 0.3, 0.5))
            print(f"τ={tau} ε={eps}：單獨 {contest_score(R, ans)[0]:.4f}｜{line}", flush=True)


if __name__ == "__main__":
    main()
