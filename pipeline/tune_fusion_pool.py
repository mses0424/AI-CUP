"""用候選池自我驗證的各來源分數（pool_selfcheck.py --dump）調新題型的融合權重與 CSLS。

兩池合在一起調一組共用權重（只調少數參數，600×2 題），再分池報告；不讀測試題答案。
CSLS：每個候選扣掉「它對所有查詢的前 k 名平均分數」×λ，壓低跟誰都像的候選。
    python pipeline/tune_fusion_pool.py runs/src_ftpool_a_cand_public2.npz runs/src_ftpool_a_cand_private2.npz
"""
import os as _os, sys as _sys  # 讓 pipeline/ 內的程式能 import 專案根目錄的 gostyle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import itertools
import json
import sys

import numpy as np

from gostyle.scoring import contest_score, standardize
from predict import combine

SOURCES = ("ret", "mean", "kde", "head")


def csls(s, k, lam):
    if lam == 0:
        return s
    k = min(k, len(s))
    return s - lam * np.sort(s, 0)[-k:].mean(0)[None]


def load(path):
    z = np.load(path)
    return {k: z[k] for k in SOURCES if k in z.files}, z["answers"]


def total(pools, weights, k, lam):
    return [contest_score(csls(combine(src, weights), k, lam), ans)[0] for src, ans in pools]


def main():
    pools = [load(p) for p in sys.argv[1:]]
    names = [p.split("_cand_")[-1].replace(".npz", "") for p in sys.argv[1:]]
    keys = [k for k in SOURCES if all(k in s for s, _ in pools)]

    def show(label, w, k, lam):
        r = total(pools, w, k, lam)
        print(f"{label:34s}" + "".join(f"  {n} {v:.4f}" for n, v in zip(names, r)) + f"  平均 {np.mean(r):.4f}", flush=True)
        return np.mean(r)

    base = json.load(open("configs/fusion_v2.json"))["weights"]
    show("fusion_v2（無 head、無 CSLS）", base, 30, 0)
    for k in keys:
        show(f"只用 {k}", {k: 1.0}, 30, 0)
    grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    w, kk, lam = dict(base), 30, 0.0
    best = np.mean(total(pools, w, kk, lam))
    for _ in range(4):
        for key in keys:
            for v in grid:
                s = np.mean(total(pools, {**w, key: v}, kk, lam))
                if s > best + 1e-6:
                    best, w = s, {**w, key: v}
        for k2, l2 in itertools.product((10, 30, 60), (0.0, 0.25, 0.5, 0.75, 1.0)):
            s = np.mean(total(pools, w, k2, l2))
            if s > best + 1e-6:
                best, kk, lam = s, k2, l2
    show(f"調好 {w} k={kk} λ={lam}", w, kk, lam)
    # 留一池驗證：用一池調、另一池看，估計過度擬合
    if len(pools) == 2:
        for i in range(2):
            wi, ki, li = dict(base), 30, 0.0
            bi = total([pools[i]], wi, ki, li)[0]
            for _ in range(3):
                for key in keys:
                    for v in grid:
                        s = total([pools[i]], {**wi, key: v}, ki, li)[0]
                        if s > bi + 1e-6:
                            bi, wi = s, {**wi, key: v}
                for k2, l2 in itertools.product((10, 30, 60), (0.0, 0.25, 0.5, 0.75, 1.0)):
                    s = total([pools[i]], wi, k2, l2)[0]
                    if s > bi + 1e-6:
                        bi, ki, li = s, k2, l2
            o = 1 - i
            print(f"用 {names[i]} 調、在 {names[o]} 驗證：{total([pools[o]], wi, ki, li)[0]:.4f}"
                  f"（fusion_v2 {total([pools[o]], base, 30, 0)[0]:.4f}）", flush=True)
    json.dump({"weights": w, "csls_k": kk, "csls_lambda": lam}, open("runs/fusion_pool_tuned.json", "w"), indent=1)


if __name__ == "__main__":
    main()
