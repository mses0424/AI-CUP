"""玩家條件落子模型打分：估每位候選的棋力 r_c、用其棋局擬合偏好向量 e_c，再算查詢棋局每手的對數似然。

輸出兩個來源（題數 × 候選數，已對每題加總所有己方手）：
    pp    ：骨幹在 r_c 下 + 個人偏好 H·e_c
    rank  ：只用骨幹在 r_c 下（無個人偏好），用來分辨增益來自棋力還是個人習慣
--mode selfcheck：與 pool_selfcheck 同切分（每人 8 盤擬合、留出 1–2 盤當查詢），並與 ftpool 的融合分數比較。
--mode real：每人全部 10 盤擬合，對正式查詢打分，存 npz 供 predict 融合。
    python pipeline/playerpol_score.py --head runs/pp_a/head.pt --pool public2 --mode selfcheck
"""
import os as _os, sys as _sys  # 讓 pipeline/ 內的程式能 import 專案根目錄的 gostyle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from gostyle.playerpol import PlayerHead, load_trunk, positions, trunk_pass
from gostyle.scoring import contest_score, problem_from_files, standardize
from gostyle.store import load_store
from pool_selfcheck import pool_problem
from predict import combine


def game_positions(net, store, games, max_moves, rng, dev, chunk_games=64):
    """逐批產生 (所屬盤序號, feat, 全棋力 logits, legal, target)。"""
    for i in range(0, len(games), chunk_games):
        g = games[i:i + chunk_games]
        planes, legal, target, gi = positions(store, g, per_game=max_moves, rng=rng, device=dev)
        for j in range(0, len(target), 1024):
            feat, base = trunk_pass(net, planes[j:j + 1024], legal[j:j + 1024])
            yield gi[j:j + 1024] + i, feat, base, target[j:j + 1024]


def estimate_ranks(net, store, cand_games, rng, dev, max_moves=80):
    C, G = cand_games.shape
    ll = torch.zeros(C * G, 10, device=dev)
    for gi, feat, base, target in game_positions(net, store, cand_games.ravel(), max_moves, rng, dev):
        lp = F.log_softmax(base, -1).gather(2, target[:, None, None].expand(-1, 10, 1))[..., 0]
        ll.index_add_(0, gi, lp)
    return ll.view(C, G, 10).sum(1).argmax(1)


def fit_prefs(net, head, store, cand_games, ranks, rng, dev, k, l2, steps=150, batch=24, max_moves=80):
    """每批 batch 位候選：收集其棋局的位置（骨幹在 r_c 下的 logits 與 H），以 Adam 擬合 e_c（MAP，L2 先驗）。"""
    C, G = cand_games.shape
    E = torch.zeros(C, k, device=dev)
    for s in range(0, C, batch):
        cs = np.arange(s, min(C, s + batch))
        games = cand_games[cs].ravel()
        Hs, bases, targets, owners = [], [], [], []
        planes, legal, target, gi = positions(store, games, per_game=max_moves, rng=rng, device=dev)
        own = torch.as_tensor(np.repeat(np.arange(len(cs)), G), device=dev)[gi]
        for j in range(0, len(target), 1024):
            rk = ranks[torch.as_tensor(cs, device=dev)[own[j:j + 1024]]]
            feat, base = trunk_pass(net, planes[j:j + 1024], legal[j:j + 1024], rk)
            with torch.no_grad():
                Hs.append(head(feat.float()))
            bases.append(base)
            targets.append(target[j:j + 1024])
            owners.append(own[j:j + 1024])
        H, base, target, own = torch.cat(Hs), torch.cat(bases), torch.cat(targets), torch.cat(owners)
        e = torch.zeros(len(cs), k, device=dev, requires_grad=True)
        opt = torch.optim.Adam([e], lr=0.05)
        n_per = torch.bincount(own, minlength=len(cs)).clamp(min=1).float()
        for _ in range(steps):
            logits = base + torch.einsum("nkp,nk->np", H, e[own])
            nll = F.cross_entropy(logits, target, reduction="none")
            loss = (torch.zeros(len(cs), device=dev).index_add_(0, own, nll) / n_per).sum() + l2 * (e ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        E[torch.as_tensor(cs, device=dev)] = e.detach()
    return E


@torch.no_grad()
def score_queries(net, head, store, q_games, ranks, E, rng, dev, max_moves=240):
    """回傳 (題數, 候選數) 的 pp 與 rank 對數似然總和。"""
    flat = np.concatenate(q_games)
    qid = np.repeat(np.arange(len(q_games)), [len(q) for q in q_games])
    C = len(ranks)
    pp = torch.zeros(len(flat), C, device=dev)
    rk = torch.zeros(len(flat), C, device=dev)
    for gi, feat, base, target in game_positions(net, store, flat, max_moves, rng, dev, chunk_games=32):
        H = head(feat.float())                                       # (N, k, 361)
        for j in range(0, len(target), 16):
            b = base[j:j + 16][:, ranks]                              # (n, C, 361)
            t = target[j:j + 16]
            lr_ = F.log_softmax(b, -1).gather(2, t[:, None, None].expand(-1, C, 1))[..., 0]
            lp = F.log_softmax(b + torch.einsum("nkp,ck->ncp", H[j:j + 16], E), -1).gather(
                2, t[:, None, None].expand(-1, C, 1))[..., 0]
            pp.index_add_(0, gi[j:j + 16], lp)
            rk.index_add_(0, gi[j:j + 16], lr_)
    q = torch.as_tensor(qid, device=dev)
    P = torch.zeros(len(q_games), C, device=dev).index_add_(0, q, pp)
    R = torch.zeros(len(q_games), C, device=dev).index_add_(0, q, rk)
    return P.cpu().numpy(), R.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--pool", default="public2")
    ap.add_argument("--mode", choices=["selfcheck", "real"], default="selfcheck")
    ap.add_argument("--l2", type=float, default=0.02)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = "cuda"
    ck = torch.load(args.head, map_location="cpu", weights_only=False)
    net = load_trunk(ck["args"]["trunk"], dev)
    head = PlayerHead(net.stem.out_channels, ck["args"]["k"]).to(dev).eval()
    head.load_state_dict(ck["head"])
    rng = np.random.default_rng(0)
    st = load_store(f"data/processed/cand_{args.pool}", mmap=False)
    if args.mode == "selfcheck":
        prob = pool_problem(st, np.unique(st.player))
    else:
        prob = problem_from_files("data/processed", args.pool)
    ranks = estimate_ranks(net, prob.cand_store, prob.cand_games, rng, dev)
    print(f"候選棋力估計分佈 {np.bincount(ranks.cpu().numpy(), minlength=10)}", flush=True)
    E = fit_prefs(net, head, prob.cand_store, prob.cand_games, ranks, rng, dev, ck["args"]["k"], args.l2)
    print(f"偏好向量平均長度 {E.norm(dim=1).mean().item():.3f}", flush=True)
    P, R = score_queries(net, head, prob.q_store, prob.q_games, ranks, E, rng, dev)
    out = args.out or f"runs/src_pp_{args.mode}_{args.pool}.npz"
    np.savez(out, pp=P, rank=R)
    if prob.answers is not None:
        ans = prob.answers
        print(f"pp 單獨 {contest_score(P, ans)[0]:.4f}｜rank 單獨 {contest_score(R, ans)[0]:.4f}", flush=True)
        z = np.load(f"runs/src_ftpool_a_cand_{args.pool}.npz")
        f = json.load(open("configs/fusion_pool.json"))
        base = combine({k: z[k] for k in ("ret", "mean", "kde")}, f["weights"])

        def fin(s):
            return contest_score(s - f["csls_lambda"] * np.sort(s, 0)[-f["csls_k"]:].mean(0)[None], ans)[0]
        print(f"現有融合+CSLS {fin(base):.4f}", flush=True)
        for name, src in (("pp", P), ("rank", R)):
            print(f"  + {name}：" + "，".join(f"{w}× {fin(standardize(base) + w * standardize(src)):.4f}"
                                             for w in (0.25, 0.5, 1.0, 2.0)), flush=True)


if __name__ == "__main__":
    main()
