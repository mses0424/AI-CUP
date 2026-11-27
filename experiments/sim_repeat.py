"""模擬新增測試集的「重複答案」結構：600 位候選、400 題（1/2/3/5 盤各 100），答案可重複。
用 fold0 玩家（模型沒看過）出題，存各來源分數，供 CPU 測試「題目之間互相借證據」的方法。
    python experiments/sim_repeat.py --ckpts runs/fold0_L240/best.pt --seeds 0 1 2 --out runs/simrep
"""
import os as _os, sys as _sys  # 讓 experiments/ 內的程式能 import gostyle 與 pipeline/ 的模組
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "pipeline")]
import argparse
import json

import numpy as np

from gostyle.retrieval import retrieval_score, score_namespaces
from gostyle.scoring import Problem
from gostyle.store import load_store
from gostyle.tasks import assign_folds
from predict import neural_sources


def make_problem(store, hd, players_all, seed, n_cand=600, n_q=400):
    rng = np.random.default_rng(seed)
    order = np.argsort(store.player, kind="stable")
    sp = store.player[order]
    ok = hd <= 1
    pools = {}
    for p in rng.permutation(players_all):
        g = order[np.searchsorted(sp, p, "left"):np.searchsorted(sp, p, "right")]
        g = rng.permutation(g[ok[g]])
        if len(g) >= 40:
            pools[p] = g
        if len(pools) == n_cand:
            break
    players = np.array(list(pools))
    gallery = np.stack([pools[p][:10] for p in players])
    rest = [list(pools[p][10:]) for p in players]
    sizes = np.repeat([1, 2, 3, 5], n_q // 4)
    answers = rng.integers(len(players), size=n_q)
    qs = [np.array([rest[a].pop() for _ in range(s)]) for a, s in zip(answers, sizes)]
    return Problem(store, gallery, players, store, qs, [f"q{i}" for i in range(n_q)], answers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--fusion", default="configs/fusion_pool.json")
    ap.add_argument("--tta", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    fusion = json.load(open(args.fusion))
    store = load_store("data/processed_fold0/train", mmap=False)
    hd = np.load("data/processed_fold0/train/hd.npy")
    players = np.array(assign_folds(store, 3, 2026)[0])
    for seed in args.seeds:
        prob = make_problem(store, hd, players, seed)
        src = {"ret": retrieval_score(score_namespaces(prob), fusion["ns_weights"])}
        src.update(neural_sources(prob, args.ckpts, args.tta, args.device))
        np.savez(f"{args.out}_s{seed}.npz", answers=prob.answers, sizes=[len(q) for q in prob.q_games], **src)
        print(f"seed {seed}：{len(prob.cand_ids)} 位候選、{len(prob.q_games)} 題、不同答案 {len(set(prob.answers))} 位", flush=True)


if __name__ == "__main__":
    main()
