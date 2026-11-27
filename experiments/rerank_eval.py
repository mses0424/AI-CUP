"""用候選池自我驗證（與 pool_selfcheck 相同切分）評估第二階段重新排序。

第一階段：ftpool 模型的融合+CSLS 分數（pool_selfcheck --dump 存的 runs/src_ftpool_a_cand_*.npz）。
第二階段：只對每題前 K 名，用重新排序模型（凍結的 fold0 編碼器 + CrossScorer）打分，
最後分數 = 第一階段（標準化）+ w × 第二階段（在前 K 名內標準化）。w=0 即原本結果。
    python experiments/rerank_eval.py --rr runs/rr_a/best.pt
"""
import os as _os, sys as _sys  # 讓 experiments/ 內的程式能 import gostyle 與 pipeline/ 的模組
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "pipeline")]
import argparse
import json

import numpy as np
import torch

from gostyle.rerank import CrossScorer, first_stage, game_tokens, pack
from gostyle.scoring import contest_score, standardize
from gostyle.store import load_store
from pool_selfcheck import pool_problem
from predict import combine, load_model


def first_stage_scores(pool, fusion):
    z = np.load(f"runs/src_ftpool_a_cand_{pool}.npz")
    s = combine({k: z[k] for k in ("ret", "mean", "kde")}, fusion["weights"])
    s = s - fusion["csls_lambda"] * np.sort(s, 0)[-fusion["csls_k"]:].mean(0)[None]
    return standardize(s), z["answers"]


@torch.no_grad()
def rerank_scores(trunk, scorer, prob, top, d4s=(0,), device="cuda"):
    """回傳 (題數, K) 的第二階段分數（多個 D4 平均）。"""
    gal_idx = prob.cand_games.ravel()
    q_all = np.concatenate(prob.q_games)
    out = np.zeros(top.shape)
    for d4 in d4s:
        toks, atts, embs = [], [], []
        for idx, st in ((gal_idx, prob.cand_store), (q_all, prob.q_store)):
            for i in range(0, len(idx), 256):
                x, a, e = game_tokens(trunk, st, idx[i:i + 256], d4, device)
                toks.append(x.half().cpu()); atts.append(a.cpu()); embs.append(e.cpu())
        T = max(t.shape[1] for t in toks)
        X = torch.cat([torch.nn.functional.pad(t, (0, 0, 0, T - t.shape[1])) for t in toks])
        A = torch.cat([torch.nn.functional.pad(a, (0, T - a.shape[1])) for a in atts])
        E = torch.cat(embs)
        center = E.mean(0).to(device)
        G = prob.cand_games.shape[1]
        q_off = len(gal_idx) + np.cumsum([0] + [len(q) for q in prob.q_games])
        for qi in range(len(prob.q_games)):
            qrows = list(range(q_off[qi], q_off[qi + 1]))
            groups = [list(range(c * G, (c + 1) * G)) for c in top[qi]]
            rows = qrows + [r for g in groups for r in g]
            x = X[rows].to(device).float()
            a = A[rows].to(device)
            e = E[rows].to(device)
            nq = len(qrows)
            local = [list(range(nq + j * G, nq + (j + 1) * G)) for j in range(len(groups))]
            qx, qm = pack(x, a, [list(range(nq))])
            gx, gm = pack(x, a, local)
            base = first_stage(e, list(range(nq)), local, center)
            N = len(groups)
            out[qi] += scorer(qx.expand(N, -1, -1), qm.expand(N, -1), gx, gm, base).float().cpu().numpy()
    return out / len(d4s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rr", required=True)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--tta", type=int, default=1)
    args = ap.parse_args()
    ck = torch.load(args.rr, map_location="cpu", weights_only=False)
    trunk, _ = load_model(ck["args"]["trunk"], "cuda")
    scorer = CrossScorer(trunk.cfg.d_model, ck["args"]["d"], 8, ck["args"]["layers"]).cuda().eval()
    scorer.load_state_dict(ck["scorer"])
    fusion = json.load(open("configs/fusion_pool.json"))
    for pool in ("public2", "private2"):
        st = load_store(f"data/processed/cand_{pool}", mmap=False)
        prob = pool_problem(st, np.unique(st.player))
        S, ans = first_stage_scores(pool, fusion)
        assert (ans == prob.answers).all()
        top = np.argsort(-S, 1)[:, :args.top]
        r = rerank_scores(trunk, scorer, prob, top, tuple(range(args.tta)))
        rz = (r - r.mean(1, keepdims=True)) / (r.std(1, keepdims=True) + 1e-9)
        sz = np.take_along_axis(S, top, 1)
        sz = (sz - sz.mean(1, keepdims=True)) / (sz.std(1, keepdims=True) + 1e-9)
        line = []
        for w in (0.0, 0.25, 0.5, 1.0, 2.0, 1e3):
            new = np.full_like(S, -1e9)
            np.put_along_axis(new, top, sz + w * rz, 1)
            line.append(f"w={w:g} {contest_score(new, ans)[0]:.4f}")
        print(f"{pool}（前 {args.top} 名內重新排序；w=1000 ≈ 只用第二階段）：" + "，".join(line), flush=True)
        np.savez(f"runs/rr_eval_{pool}.npz", top=top, r=r)


if __name__ == "__main__":
    main()
