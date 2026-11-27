"""融合所有分數來源並輸出答案。模擬題與正式題走同一條路徑。

本機模擬（有答案，可調融合權重）：
    python pipeline/predict.py --sim-fold 0 --ckpts runs/fold0/best.pt --tune --fusion configs/fusion.json
正式題：
    python pipeline/predict.py --split public --ckpts runs/final/last.pt --fusion configs/fusion.json \
        --out submissions/public.csv
    python pipeline/make_submission.py   # 合併 public、private 成上傳檔
只用檢索分支（不需模型）：
    python pipeline/predict.py --sim-fold 0
"""
import os as _os, sys as _sys  # 讓 pipeline/ 內的程式能 import 專案根目錄的 gostyle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from gostyle.model import GoStyleEncoder, ModelConfig
from gostyle.retrieval import N_NS, retrieval_score, score_namespaces
from gostyle.scoring import (contest_score, embed_problem, head_scores, neural_scores,
                             problem_from_files, problem_from_tasks, report, sinkhorn, standardize)
from gostyle.store import canonical_players, load_store
from gostyle.tasks import build_tasks, build_tasks_v2

SOURCES = ("mean", "kde", "head", "ret")


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = GoStyleEncoder(ModelConfig(**ck["cfg"]))
    model.load_state_dict(ck["ema"])
    return model.to(device).eval(), ck


def neural_sources(problem, ckpts, tta, device):
    """對每個模型、每個 D4 變換分別算分（查詢與候選套同一變換），標準化後平均。"""
    sizes = [len(q) for q in problem.q_games]
    acc = {"mean": [], "kde": [], "head": []}
    for path in ckpts:
        model, ck = load_model(path, device)
        for g in range(tta):
            gal, qemb = embed_problem(model, problem, g, device=device)
            s = neural_scores(gal, qemb, sizes, device=device)
            acc["mean"].append(standardize(s["mean"]))
            acc["kde"].append(standardize(s["kde"]))
            print(f"  {os.path.basename(path)} d4={g}: mean={_show(s['mean'], problem)} "
                  f"kde={_show(s['kde'], problem)}")
            if g == 0 and "head" in ck:
                h = _head_source(ck, problem, qemb, sizes)
                if h is not None:
                    acc["head"].append(standardize(h))
    return {k: np.mean(v, 0) for k, v in acc.items() if v}


def _head_source(ck, problem, qemb, sizes):
    """候選玩家若在訓練時就是分類類別，分類頭權重本身就是一個原型。"""
    index = {p: i for i, p in enumerate(ck["players"])}
    ids = canonical_players(problem.cand_ids).tolist()
    if any(p not in index for p in ids):
        return None
    w = ck["head"]["weight"][[index[p] for p in ids]]
    w = torch.nn.functional.normalize(w, dim=-1)
    cos = torch.einsum("bd,nkd->bnk", qemb.float(), w).amax(-1).numpy()
    return head_scores(cos, sizes)


def _show(scores, problem):
    return "-" if problem.answers is None else f"{contest_score(scores, problem.answers)[0]:.4f}"


def combine(sources, weights):
    return sum(weights.get(k, 0.0) * standardize(v) for k, v in sources.items())


def tune_grid(sources, answers):
    """座標上升法調融合權重。"""
    weights = {k: 1.0 for k in sources}
    grid = [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    best = contest_score(combine(sources, weights), answers)[0]
    for _ in range(4):
        for k in sources:
            for v in grid:
                trial = {**weights, k: v}
                s = contest_score(combine(sources, trial), answers)[0]
                if s > best + 1e-6:
                    best, weights = s, trial
    return weights, best


def tune_namespaces(ns_scores, answers):
    weights = np.ones(N_NS)
    grid = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    best = contest_score(retrieval_score(ns_scores, weights), answers)[0]
    for _ in range(3):
        for i in range(N_NS):
            for v in grid:
                trial = weights.copy()
                trial[i] = v
                s = contest_score(retrieval_score(ns_scores, trial), answers)[0]
                if s > best + 1e-6:
                    best, weights = s, trial
    return weights, best


def write_submission(path, qids, cand_ids, scores):
    top5 = np.argsort(-scores, axis=1)[:, :5]
    df = pd.DataFrame(np.asarray(cand_ids)[top5], columns=[f"top_{i}" for i in range(1, 6)])
    df.insert(0, "question_id", qids)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False)
    print(f"已寫入 {path}（{len(df)} 題）")


def write_pseudo(path, problem, scores, threshold, source):
    """把高信心題目寫成偽標籤，交給 train.py --pseudo 當額外訓練資料。"""
    s = standardize(scores)
    top2 = -np.sort(-s, axis=1)[:, :2]
    margin = top2[:, 0] - top2[:, 1]
    pick = np.flatnonzero(margin >= threshold)
    best = s.argmax(1)
    games, players = [], []
    for q in pick:
        games += problem.q_games[q].tolist()
        players += [str(problem.cand_ids[best[q]])] * len(problem.q_games[q])
    with open(path, "w") as f:
        json.dump({"store": source, "games": games, "players": players}, f)
    msg = f"偽標籤：{len(pick)}/{len(s)} 題 → {path}"
    if problem.answers is not None and len(pick):
        msg += f"，模擬準確率 {(best[pick] == problem.answers[pick]).mean():.4f}"
    print(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--sim-fold", type=int, default=None)
    ap.add_argument("--split", choices=["public", "private", "public2", "private2"], default=None,
                    help="public2／private2 = 11/11 新增測試集（preprocess.py --ver 2）")
    ap.add_argument("--sim-v2", action="store_true", help="模擬新增測試集題型：候選 10 盤、查詢 1/2/3/5 盤、黑白混合")
    ap.add_argument("--sim-seed", type=int, default=2026, help="--sim-v2 的抽題種子；換種子可做調參外的驗證")
    ap.add_argument("--ckpts", nargs="*", default=[])
    ap.add_argument("--tta", type=int, default=2, help="D4 變換數，1–8")
    ap.add_argument("--tune", action="store_true", help="在模擬題上調融合權重並寫入 --fusion")
    ap.add_argument("--fusion", default=None)
    ap.add_argument("--sinkhorn", action="store_true", help="假設題目與候選一一對應（需先由 Public 驗證）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pseudo-out", default=None)
    ap.add_argument("--pseudo-threshold", type=float, default=1.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="外部分數來源 名稱=檔案.npz:鍵（如 pprank=runs/src_pp_real_public2.npz:rank），權重寫在 fusion 的 weights")
    args = ap.parse_args()

    if (args.sim_fold is None) == (args.split is None):
        ap.error("--sim-fold 與 --split 需且只能指定一個")
    if args.sim_fold is not None:
        store = load_store(os.path.join(args.processed, "train"), mmap=False)
        if args.sim_v2:
            hd = np.load(os.path.join(args.processed, "train", "hd.npy"))
            problem = problem_from_tasks(store, build_tasks_v2(store, args.sim_fold, hd, seed=args.sim_seed))
        else:
            problem = problem_from_tasks(store, build_tasks(store, args.sim_fold))
        source = "train"
    else:
        problem = problem_from_files(args.processed, args.split)
        source = f"test_{args.split}"
    sizes = [len(q) for q in problem.q_games]

    fusion = {}
    if args.fusion and os.path.exists(args.fusion) and not args.tune:
        with open(args.fusion) as f:
            fusion = json.load(f)
    ns_weights = fusion.get("ns_weights")

    print("檢索分支")
    ns_scores = score_namespaces(problem)
    if problem.answers is not None:
        for i, s in enumerate(ns_scores):
            print(f"  namespace {i}: {_show(s, problem)}")
        if args.tune:
            ns_weights, best = tune_namespaces(ns_scores, problem.answers)
            ns_weights = ns_weights.tolist()
            print(f"  調整後 ns 權重 {ns_weights} -> {best:.4f}")
    sources = {"ret": retrieval_score(ns_scores, ns_weights)}

    if args.ckpts:
        print("神經分支")
        sources.update(neural_sources(problem, args.ckpts, args.tta, args.device))

    for item in args.extra:
        name, rest = item.split("=", 1)
        path, key = rest.rsplit(":", 1)
        sources[name] = np.load(path)[key]
        assert sources[name].shape == sources["ret"].shape, (name, sources[name].shape)
    weights = fusion.get("weights") or {k: 1.0 for k in sources}
    if args.tune:
        if problem.answers is None:
            ap.error("--tune 只能用於模擬題")
        weights, best = tune_grid(sources, problem.answers)
        print(f"融合權重 {weights} -> {best:.4f}")
        if args.fusion:
            with open(args.fusion, "w") as f:
                json.dump({"weights": weights, "ns_weights": ns_weights}, f, indent=1)

    scores = combine(sources, weights)
    if fusion.get("csls_lambda"):  # 扣掉跟所有查詢都像的候選（hubness），在候選池自我驗證上調得
        k = min(int(fusion["csls_k"]), len(scores))
        scores = scores - fusion["csls_lambda"] * np.sort(scores, 0)[-k:].mean(0)[None]
        print(f"CSLS k={k} λ={fusion['csls_lambda']}")
    if args.sinkhorn:
        scores = sinkhorn(standardize(scores))
    if problem.answers is not None:
        for k, v in sources.items():
            print(f"[{k}] {report(v, problem.answers, sizes)}")
        print(f"[融合] {report(scores, problem.answers, sizes)}")
        plain = standardize(combine(sources, weights))
        print(f"[融合+sinkhorn，假設一一對應] {report(sinkhorn(plain), problem.answers, sizes)}")
    if args.out:
        write_submission(args.out, problem.q_ids, problem.cand_ids, scores)
    if args.pseudo_out:
        write_pseudo(args.pseudo_out, problem, scores, args.pseudo_threshold, source)


if __name__ == "__main__":
    main()
