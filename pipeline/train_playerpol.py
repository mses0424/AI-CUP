"""訓練玩家條件落子模型的「個人偏好」層（gostyle/playerpol.py）。骨幹凍結。

每步取若干玩家、每人幾盤、每盤幾手己方棋；以玩家真實棋力的骨幹 logits 為底，學 H 與每位玩家的偏好向量 e_p。
最後 2000 步的平均「加了偏好後 vs 只用棋力」的對數似然差 > 0，表示偏好層確實學到個人習慣。
    python pipeline/train_playerpol.py --name pp_a
"""
import os as _os, sys as _sys  # 讓 pipeline/ 內的程式能 import 專案根目錄的 gostyle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from gostyle.playerpol import PlayerHead, load_trunk, positions, trunk_pass
from gostyle.store import load_store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--trunk", default="../go_rank/models/policy_v4big_last.pt")
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--players", type=int, default=16)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--moves", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--l2", type=float, default=1e-3, help="偏好向量的 L2（相當於高斯先驗）")
    ap.add_argument("--min-games", type=int, default=20)
    ap.add_argument("--e-lr-mult", type=float, default=5.0, help="每位玩家很久才抽到一次，偏好向量用較大學習率")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stop-at", type=int, default=0, help="提前在此步停止（學習率排程仍依 --steps）；最終模型為 --steps 30000 的第 5000 步")
    args = ap.parse_args()
    run = os.path.join("runs", args.name)
    os.makedirs(run, exist_ok=True)
    json.dump(vars(args), open(os.path.join(run, "args.json"), "w"), indent=1)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    dev = "cuda"
    store = load_store(os.path.join(args.processed, "train"))
    net = load_trunk(args.trunk, dev)
    order = np.argsort(store.player, kind="stable")
    sp = store.player[order]
    names, starts = np.unique(sp, return_index=True)
    ends = np.r_[starts[1:], len(sp)]
    keep = np.flatnonzero((ends - starts >= args.min_games) & (store.rank[order[starts]] >= 0))
    print(f"玩家 {len(keep)} 位", flush=True)
    head = PlayerHead(net.stem.out_channels, args.k).to(dev)
    E = torch.nn.Embedding(len(keep), args.k).to(dev)
    torch.nn.init.normal_(E.weight, std=0.05)  # 全為 0 時 H 與 e 互相卡在零點（雙線性鞍點）
    opt = torch.optim.AdamW([{"params": head.parameters(), "weight_decay": 0.01, "mult": 1.0},
                             {"params": E.parameters(), "weight_decay": 0.0, "mult": args.e_lr_mult}], lr=args.lr)
    t0, meter = time.time(), []
    log = open(os.path.join(run, "log.jsonl"), "a")
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1, step / 500) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * step / args.steps)))
        for g in opt.param_groups:
            g["lr"] = lr * g["mult"]
        pi = rng.choice(len(keep), args.players, replace=False)
        games, owner = [], []
        for j, p in enumerate(pi):
            a, b = starts[keep[p]], ends[keep[p]]
            games += order[a + rng.choice(b - a, args.games, replace=False)].tolist()
            owner += [j] * args.games
        planes, legal, target, gi = positions(store, games, per_game=args.moves, rng=rng, device=dev)
        own = torch.as_tensor(owner, device=dev)[gi]
        ranks = torch.as_tensor(store.rank[np.asarray(games)], device=dev)[gi].long()
        feat, base = trunk_pass(net, planes, legal, ranks)
        H = head(feat.float())                                        # (N, k, 361)
        e = E(torch.as_tensor(pi, device=dev)[own])                   # (N, k)
        logits = base + torch.einsum("nkp,nk->np", H, e)
        loss = F.cross_entropy(logits, target)
        reg = args.l2 * (E.weight[torch.as_tensor(pi, device=dev)] ** 2).sum(1).mean()
        (loss + reg).backward()
        torch.nn.utils.clip_grad_norm_(list(head.parameters()) + list(E.parameters()), 5.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            gain = (F.log_softmax(logits, -1).gather(1, target[:, None]) - F.log_softmax(base, -1).gather(1, target[:, None])).mean()
        meter.append((loss.item(), gain.item()))
        if step % 200 == 0:
            m = np.array(meter[-200:])
            rec = {"step": step, "loss": round(float(m[:, 0].mean()), 4), "gain_per_move": round(float(m[:, 1].mean()), 4),
                   "e_norm": round(E.weight.norm(dim=1).mean().item(), 3), "speed": round(step / (time.time() - t0), 2)}
            print(rec, flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % 5000 == 0 or step == args.steps:
            torch.save({"args": vars(args), "head": head.state_dict(), "step": step}, os.path.join(run, "head.pt"))
        if args.stop_at and step >= args.stop_at:
            break
    print("完成")


if __name__ == "__main__":
    main()
