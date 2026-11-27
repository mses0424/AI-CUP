"""訓練第二階段重新排序模型（gostyle/rerank.py）。

編碼器凍結（預設 fold0_L240：沒看過 fold0 玩家）；只用 fold0 玩家出題，與真實候選「模型沒看過」的情況一致。
每回合：一位玩家的 1–3 盤當查詢，候選 = 他另外 10 盤 + 15 位最像他的玩家各 10 盤，學會挑出正確者。
fold0 玩家再切 80/20：80% 訓練、20% 驗證（同時報「第一階段平均向量」在同樣題目上的準確率當基準）。
    python experiments/train_rerank.py --name rr_a
"""
import os as _os, sys as _sys  # 讓 experiments/ 內的程式能 import gostyle 與 pipeline/ 的模組
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "pipeline")]
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from gostyle.rerank import CrossScorer, first_stage, game_tokens, pack
from gostyle.scoring import embed_games
from gostyle.store import load_store
from gostyle.tasks import assign_folds
from predict import load_model


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--trunk", default="runs/fold0_L240/best.pt")
    ap.add_argument("--processed", default="data/processed_fold0")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--episodes", type=int, default=2, help="每步幾回合")
    ap.add_argument("--neg", type=int, default=15)
    ap.add_argument("--nb", type=int, default=50, help="困難負例從最像的前幾名裡抽")
    ap.add_argument("--gal", type=int, default=10)
    ap.add_argument("--max-q", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    return ap.parse_args()


def player_games(store, hd, players, need):
    order = np.argsort(store.player, kind="stable")
    sp = store.player[order]
    out = {}
    for p in players:
        g = order[np.searchsorted(sp, p, "left"):np.searchsorted(sp, p, "right")]
        if len(g) >= need:
            out[p] = g
    return out


def neighbors(trunk, store, games, k, rng):
    """每位玩家最多 30 盤的平均向量 → 互相最像的前 k 位（只在同一組玩家內找）。"""
    names = list(games)
    idx, own = [], []
    for i, p in enumerate(names):
        g = rng.permutation(games[p])[:30]
        idx += g.tolist()
        own += [i] * len(g)
    e = embed_games(trunk, store, np.array(idx)).float().numpy()
    own = np.array(own)
    e -= e.mean(0)
    P = np.stack([e[own == i].mean(0) for i in range(len(names))])
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    S = P @ P.T
    np.fill_diagonal(S, -2)
    return names, np.argsort(-S, 1)[:, :k]


def episode(rng, names, games, nb, args):
    a = rng.integers(len(names))
    n = int(rng.integers(1, args.max_q + 1))
    ga = rng.permutation(games[names[a]])
    q = ga[:n].tolist()
    cands = [ga[n:n + args.gal].tolist()]
    for j in rng.choice(nb[a][:args.nb], args.neg, replace=False):
        cands.append(rng.permutation(games[names[j]])[:args.gal].tolist())
    return q, cands


def run_episode(trunk, scorer, store, q, cands, d4, device, baseline=False):
    flat = q + [g for c in cands for g in c]
    x, att, emb = game_tokens(trunk, store, flat, d4, device)
    nq = len(q)
    qx, qm = pack(x, att, [list(range(nq))])
    starts = np.cumsum([nq] + [len(c) for c in cands])
    groups = [list(range(s - len(c), s)) for s, c in zip(starts[1:], cands)]
    gx, gm = pack(x, att, groups)
    base = first_stage(emb, list(range(nq)), groups, emb.mean(0))
    N = len(cands)
    logits = scorer(qx.expand(N, -1, -1), qm.expand(N, -1), gx, gm, base)
    return logits, (base.argmax().item() if baseline else None)


def main():
    args = get_args()
    run_dir = os.path.join("runs", args.name)
    os.makedirs(run_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(run_dir, "args.json"), "w"), indent=1)
    device = "cuda"
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    store = load_store(os.path.join(args.processed, "train"))
    hd = np.load(os.path.join(args.processed, "train", "hd.npy"))
    trunk, _ = load_model(args.trunk, device)
    trunk.requires_grad_(False)
    f0 = np.array(assign_folds(store, 3, 2026)[0])
    games = player_games(store, hd, f0, args.gal + args.max_q + 2)
    names_all = rng.permutation(list(games))
    n_val = len(names_all) // 5
    split = {"train": {p: games[p] for p in names_all[n_val:]}, "val": {p: games[p] for p in names_all[:n_val]}}
    nbs = {}
    for k, gset in split.items():
        nbs[k] = neighbors(trunk, store, gset, args.nb, rng)
        print(f"{k}：{len(gset)} 位玩家", flush=True)

    scorer = CrossScorer(trunk.cfg.d_model, args.d, 8, args.layers).to(device)
    opt = torch.optim.AdamW(scorer.parameters(), lr=args.lr, weight_decay=0.01)
    print(f"重新排序模型參數 {sum(p.numel() for p in scorer.parameters()) / 1e6:.2f}M", flush=True)
    log = open(os.path.join(run_dir, "log.jsonl"), "a")
    names, nb = nbs["train"]
    best, t0, meter = -1.0, time.time(), []
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / 500) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * step / args.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        scorer.train()
        loss = 0.0
        for _ in range(args.episodes):
            q, cands = episode(rng, names, split["train"], nb, args)
            logits, _ = run_episode(trunk, scorer, store, q, cands, int(rng.integers(8)), device)
            ep_loss = F.cross_entropy(logits[None], torch.zeros(1, dtype=torch.long, device=device))
            (ep_loss / args.episodes).backward()
            loss += ep_loss.item() / args.episodes
            meter.append((ep_loss.item(), logits.argmax().item() == 0))
        torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 100 == 0:
            m = np.array(meter[-200:], float)
            rec = {"step": step, "loss": round(float(m[:, 0].mean()), 4), "acc": round(float(m[:, 1].mean()), 4),
                   "speed": round(step / (time.time() - t0), 2)}
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % args.eval_every == 0 or step == args.steps:
            scorer.eval()
            vrng = np.random.default_rng(7)  # 每次驗證用同一組題
            vn, vnb = nbs["val"]
            hit, hit_b = [], []
            with torch.no_grad():
                for _ in range(300):
                    q, cands = episode(vrng, vn, split["val"], vnb, args)
                    logits, b = run_episode(trunk, scorer, store, q, cands, 0, device, baseline=True)
                    hit.append(logits.argmax().item() == 0)
                    hit_b.append(b == 0)
            rec = {"eval_step": step, "val_acc": float(np.mean(hit)), "val_base_acc": float(np.mean(hit_b))}
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            torch.save({"args": vars(args), "scorer": scorer.state_dict(), "step": step}, os.path.join(run_dir, "last.pt"))
            if rec["val_acc"] > best:
                best = rec["val_acc"]
                torch.save({"args": vars(args), "scorer": scorer.state_dict(), "step": step}, os.path.join(run_dir, "best.pt"))
    print("完成")


if __name__ == "__main__":
    main()
