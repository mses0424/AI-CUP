"""用候選池自己做驗證題：每位候選留出 2 盤當查詢（1 或 2 盤），其餘 8 盤當候選庫，在全池中找人。

不需要答案，量的是「真實測試玩家」的難度；同樣做法套在訓練集 fold 0 玩家上可直接比較。
官方 Q&A Q10 允許把候選池用於校正等用途，只要兩池不混用、全程自動。
    python pipeline/pool_selfcheck.py --ckpts runs/final/last.pt
"""
import os as _os, sys as _sys  # 讓 pipeline/ 內的程式能 import 專案根目錄的 gostyle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import json

import numpy as np

from gostyle.retrieval import retrieval_score, score_namespaces
from gostyle.scoring import Problem, contest_score, standardize
from gostyle.store import load_store
from gostyle.tasks import assign_folds
from predict import combine, neural_sources


def pool_problem(store, players, seed=0, n_gal=8, n_hold=2, n_total=10):
    rng = np.random.default_rng(seed)
    order = np.argsort(store.player, kind="stable")
    sp = store.player[order]
    gal, qs = [], []
    for i, p in enumerate(players):
        g = order[np.searchsorted(sp, p, "left"):np.searchsorted(sp, p, "right")]
        g = rng.permutation(g)[:n_total]
        gal.append(g[:n_gal])
        qs.append(g[n_gal:n_gal + 1 + (i % n_hold)])  # 一半 1 盤、一半 2 盤
    return Problem(store, np.stack(gal), np.asarray(players), store, qs,
                   [f"self_{i}" for i in range(len(players))], np.arange(len(players)))


def evaluate(problem, ckpts, fusion, tta, device="cuda", dump=None):
    ns = score_namespaces(problem)
    src = {"ret": retrieval_score(ns, fusion["ns_weights"])}
    src.update(neural_sources(problem, ckpts, tta, device))
    sizes = np.array([len(q) for q in problem.q_games])
    if dump:
        np.savez(dump, answers=problem.answers, sizes=sizes, **src)
    out = {}
    for k, v in list(src.items()) + [("融合", combine(src, fusion["weights"]))]:
        _, per = contest_score(v, problem.answers)
        out[k] = (per.mean(), per[sizes == 1].mean(), per[sizes == 2].mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", default=["runs/final/last.pt"])
    ap.add_argument("--fusion", default="configs/fusion_v2.json")
    ap.add_argument("--tta", type=int, default=2)
    ap.add_argument("--stores", nargs="*", default=["cand_public2", "cand_private2"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dump", default=None, help="把各來源分數存成 npz（檔名後加池名），供 CPU 調融合")
    ap.add_argument("--fold0", action="store_true", help="也在訓練集 fold 0 玩家上做同樣的題（請配 fold0 模型）")
    args = ap.parse_args()
    fusion = json.load(open(args.fusion))
    jobs = []
    if args.fold0:
        train = load_store("data/processed_fold0/train", mmap=False)
        players = np.array(assign_folds(train, 3, 2026)[0])
        jobs.append(("訓練集 fold0 玩家", train, players))
    for name in args.stores:
        st = load_store(f"data/processed/{name}", mmap=False)
        jobs.append((name, st, np.unique(st.player)))
    for name, st, players in jobs:
        dump = f"{args.dump}_{name}.npz" if args.dump else None
        res = evaluate(pool_problem(st, players), args.ckpts, fusion, args.tta, args.device, dump)
        print(f"== {name}（{len(players)} 人）" + "".join(
            f"\n   {k:5s} 全部 {a:.4f}｜1 盤 {b:.4f}｜2 盤 {c:.4f}" for k, (a, b, c) in res.items()), flush=True)


if __name__ == "__main__":
    main()
