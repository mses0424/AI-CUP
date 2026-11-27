"""實驗：對手訊號。把目標執色反過來，用同一個模型從「對手」角度嵌入每盤棋；
若查詢棋局的對手與某候選某盤的對手很像（可能是同一位常下的對手），就是另一條線索。
在候選池自我驗證（與 pool_selfcheck 相同切分）上量：對手分數單獨、以及加到現有融合後。
    python experiments/exp_opponent.py --ckpt runs/final/last.pt
"""
import os as _os, sys as _sys  # 讓 experiments/ 內的程式能 import gostyle 與 pipeline/ 的模組
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "pipeline")]
import argparse
import copy
import json

import numpy as np
import torch

from gostyle.scoring import contest_score, embed_problem, standardize
from gostyle.store import load_store
from pool_selfcheck import pool_problem
from predict import combine, load_model


def l2n(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/final/last.pt")
    ap.add_argument("--tta", type=int, default=2)
    args = ap.parse_args()
    model, _ = load_model(args.ckpt, "cuda")
    f = json.load(open("configs/fusion_pool.json"))
    for pool in ("public2", "private2"):
        st = load_store(f"data/processed/cand_{pool}", mmap=False)
        flip = copy.copy(st)
        flip.target_color = 1 - st.target_color
        players = np.unique(st.player)
        prob = pool_problem(flip, players)  # 同 seed → 與自我驗證同切分
        sizes = [len(q) for q in prob.q_games]
        cuts = np.cumsum([0] + sizes)
        acc = {"opp_mean": [], "opp_max": [], "opp_kde": []}
        for g in range(args.tta):
            gal, q = embed_problem(model, prob, g, device="cuda")
            gal, q = gal.float().numpy(), q.float().numpy()
            c = gal.reshape(-1, gal.shape[-1]).mean(0)
            gal, q = l2n(gal - c), l2n(q - c)
            sim = np.einsum("nd,cgd->ncg", q, gal)                       # (查詢盤, 候選, 盤)
            per = lambda x: np.stack([x[a:b].mean(0) for a, b in zip(cuts[:-1], cuts[1:])])
            acc["opp_max"].append(standardize(per(sim.max(2))))
            acc["opp_kde"].append(standardize(per(np.logaddexp.reduce(16 * sim, axis=2))))
            qm = l2n(np.stack([q[a:b].mean(0) for a, b in zip(cuts[:-1], cuts[1:])]))
            acc["opp_mean"].append(standardize(qm @ l2n(gal.mean(1)).T))
        opp = {k: np.mean(v, 0) for k, v in acc.items()}
        z = np.load(f"runs/src_ftpool_a_cand_{pool}.npz")
        assert (z["answers"] == prob.answers).all()
        base = combine({k: z[k] for k in ("ret", "mean", "kde")}, f["weights"])
        def fin(s):
            return contest_score(s - f["csls_lambda"] * np.sort(s, 0)[-10:].mean(0)[None], z["answers"])[0]
        print(f"== {pool}：現有融合+CSLS {fin(base):.4f}", flush=True)
        for k, v in opp.items():
            print(f"   {k} 單獨 {contest_score(v, z['answers'])[0]:.4f}；" + "，".join(
                f"+{w}× {fin(standardize(base) + w * v):.4f}" for w in (0.25, 0.5, 1.0, 2.0)), flush=True)
        np.savez(f"runs/src_opp_{pool}.npz", **opp)


if __name__ == "__main__":
    main()
