"""棋力似然來源：用凍結的 go_rank v4big 骨幹，算每盤棋（己方所有手）在 10 個棋力下的對數似然。

存下每盤的 (10,) 向量，之後離線組合：
    分數(q, c) = logsumexp_r [ Σ_{q 的棋} LL(r) + log p(r | c) ]，p(r|c) ∝ exp(τ · Σ_{c 的棋} LL(r))
--mode selfcheck 與 pool_selfcheck 同切分；--mode real 用正式候選與查詢（兩池分開）。
    python experiments/rank_lik.py --pool public2 --mode selfcheck
"""
import os as _os, sys as _sys  # 讓 experiments/ 內的程式能 import gostyle 與 pipeline/ 的模組
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "pipeline")]
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from gostyle.playerpol import load_trunk, positions, trunk_pass
from gostyle.scoring import problem_from_files
from gostyle.store import load_store
from pool_selfcheck import pool_problem


@torch.no_grad()
def game_ll(net, store, games, dev, max_len=240, chunk=32):
    out = torch.zeros(len(games), 10, device=dev)
    for i in range(0, len(games), chunk):
        planes, legal, target, gi = positions(store, games[i:i + chunk], max_len=max_len, device=dev)
        for j in range(0, len(target), 1024):
            _, base = trunk_pass(net, planes[j:j + 1024], legal[j:j + 1024])
            lp = F.log_softmax(base, -1).gather(2, target[j:j + 1024, None, None].expand(-1, 10, 1))[..., 0]
            out.index_add_(0, gi[j:j + 1024] + i, lp)
    return out.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunk", default="../go_rank/models/policy_v4big_last.pt")
    ap.add_argument("--pool", default="public2")
    ap.add_argument("--mode", choices=["selfcheck", "real"], default="selfcheck")
    args = ap.parse_args()
    dev = "cuda"
    net = load_trunk(args.trunk, dev)
    if args.mode == "selfcheck":
        st = load_store(f"data/processed/cand_{args.pool}", mmap=False)
        prob = pool_problem(st, np.unique(st.player))
    else:
        prob = problem_from_files("data/processed", args.pool)
    C, G = prob.cand_games.shape
    llc = game_ll(net, prob.cand_store, prob.cand_games.ravel(), dev).reshape(C, G, 10)
    print("候選完成", flush=True)
    flat = np.concatenate(prob.q_games)
    qid = np.repeat(np.arange(len(prob.q_games)), [len(q) for q in prob.q_games])
    llq = game_ll(net, prob.q_store, flat, dev)
    out = f"runs/ranklik_{args.mode}_{args.pool}.npz"
    np.savez(out, llc=llc, llq=llq, qid=qid,
             answers=np.asarray(prob.answers) if prob.answers is not None else np.zeros(0))
    print(f"存到 {out}", flush=True)


if __name__ == "__main__":
    main()
