"""依查詢盤數分別調融合權重（ret/mean/kde/head），在 sim_repeat 模擬題（1/2/3/5 盤）上比較全域權重。
留一組種子驗證，避免過度擬合。
    python experiments/exp_sizefusion.py runs/simrep_s*.npz
"""
import os as _os, sys as _sys  # 讓 experiments/ 內的程式能 import gostyle 與 pipeline/ 的模組
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "pipeline")]
import itertools
import json
import sys

import numpy as np

from gostyle.scoring import contest_score, standardize

f = json.load(open("configs/fusion_pool.json"))
KEYS = ("ret", "mean", "kde")
GRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]


def fused(z, wsize, lam=0.75, k=10):
    sizes = z["sizes"]
    S = np.zeros_like(z["mean"])
    for s, w in wsize.items():
        rows = sizes == s
        S[rows] = sum(w[key] * standardize(z[key][rows]) for key in KEYS)
    return S - lam * np.sort(S, 0)[-k:].mean(0)[None]


def score(zs, wsize, lam=0.75):
    return np.mean([contest_score(fused(z, wsize, lam), z["answers"])[0] for z in zs])


def tune(zs):
    g = {k: f["weights"][k] for k in KEYS}
    w = {s: dict(g) for s in (1, 2, 3, 5)}
    best = score(zs, w)
    for _ in range(2):
        for s, key, v in itertools.product((1, 2, 3, 5), KEYS, GRID):
            t = {**w, s: {**w[s], key: v}}
            sc = score(zs, t)
            if sc > best + 1e-6:
                best, w = sc, t
    return w, best


zs = [dict(np.load(p)) for p in sys.argv[1:]]
for z in zs:
    z["sizes"] = np.asarray(z["sizes"])
g = {s: {k: f["weights"][k] for k in KEYS} for s in (1, 2, 3, 5)}
print(f"全域權重 {f['weights']}：{score(zs, g):.4f}")
for s in (1, 2, 3, 5):
    print(f"  {s} 盤題目分數 " + " ".join(f"{contest_score(fused(z, g), z['answers'])[1][z['sizes'] == s].mean():.3f}" for z in zs))
w, b = tune(zs)
print(f"分盤數調參（全部種子）：{b:.4f}  {w}")
for i in range(len(zs)):
    tr = [z for j, z in enumerate(zs) if j != i]
    wi, _ = tune(tr)
    print(f"留出種子 {i}：分盤數 {score([zs[i]], wi):.4f} vs 全域 {score([zs[i]], g):.4f}")
