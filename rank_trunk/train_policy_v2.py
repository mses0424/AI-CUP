"""訓練第二版分棋力落子模型（排除驗證玩家），給 rank_features.py --version 2 用。

除了下一手準確率，也直接量「用似然判斷棋力」的本事：驗證玩家每人 20 盤，
己方棋步在各棋力下的對數機率相加後取最大，看猜中與相鄰一級的比例。
    CUDA_VISIBLE_DEVICES=0 python train_policy_v2.py

鑑別式微調（--disc）：除了下一手的交叉熵，再讓「同一盤己方棋步在 10 個棋力下的似然總和」
直接分類這盤的棋力。這正是 rank_features.py 拿來用的量，生成式訓練不保證它最會分辨棋力。
    CUDA_VISIBLE_DEVICES=0 python train_policy_v2.py --init models/policy_v2_last.pt --disc 0.5 \
        --steps 40000 --lr 2e-4 --n-games 64 --per-game 8 --out models/policy_v2d.pt
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, IterableDataset

from gostyle.data import collate_games
from gostyle.policy import PolicyNetV2, position_inputs_v2, rank_loglik_v2, to_device
from gostyle.rank import expected_score_decision, rank_score, validation_players
from gostyle.store import load_store


class GameBatches(IterableDataset):
    def __init__(self, store, games, n_games, max_len, seed):
        self.store, self.games, self.n_games, self.max_len, self.seed = store, games, n_games, max_len, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        while True:
            idx = rng.choice(self.games, self.n_games, replace=False)
            batch = collate_games(self.store, idx, self.max_len)
            batch["rank"] = self.store.rank[idx].astype(np.int64)
            yield {k: torch.from_numpy(v) for k, v in batch.items()}


def pick_self_moves(batch, per_game):
    noise = torch.rand(batch["mask"].shape, device=batch["mask"].device)
    noise[~(batch["mask"] & batch["is_self"])] = -1
    kth = noise.topk(per_game, dim=1).values[:, -1:]
    return noise >= kth.clamp(min=0)


def soft_targets(rank, smooth, n=10):
    t = F.one_hot(rank, n).float() * (1 - smooth)
    lo, hi = (rank - 1).clamp(min=0), (rank + 1).clamp(max=n - 1)
    t.scatter_add_(1, lo[:, None], torch.full_like(t[:, :1], smooth / 2))
    t.scatter_add_(1, hi[:, None], torch.full_like(t[:, :1], smooth / 2))
    return t


def all_rank_loglik(net, feat, legal, target):
    """(位置數, 10)：每個棋力條件下實際著手的對數機率；逐一棋力做 checkpoint 以省記憶體。"""
    n = len(target)
    out = []
    for r in range(net.n_ranks):
        rank = torch.full((n,), r, dtype=torch.long, device=feat.device)
        logits = checkpoint(net.logits, feat, rank, legal, use_reentrant=False)
        out.append(F.log_softmax(logits.float(), -1).gather(1, target[:, None])[:, 0])
    return torch.stack(out, 1)


@torch.no_grad()
def rank_check(net, store, games, labels, device, max_moves=160):
    """每位驗證玩家 20 盤，用己方棋步的似然總和猜棋力。"""
    net.eval()
    total = []
    for i in range(0, len(games), 32):
        idx = games[i:i + 32]
        batch = to_device(collate_games(store, idx, max_moves), device)
        sel = batch["mask"] & batch["is_self"]
        b, _ = sel.nonzero(as_tuple=True)
        with torch.autocast("cuda", dtype=torch.float16):
            planes, legal, target = position_inputs_v2(batch, sel)
            lp = rank_loglik_v2(net, planes, legal, target)
        total.append(torch.zeros(len(idx), lp.shape[1], device=device).index_add_(0, b, lp.float()).cpu())
    net.train()
    ll = torch.cat(total).numpy().reshape(-1, 20, 10).sum(1)
    prob = np.exp(ll - ll.max(1, keepdims=True))
    pred = expected_score_decision(prob / prob.sum(1, keepdims=True))
    return float((ll.argmax(1) == labels).mean()), float(rank_score(pred, labels).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/train")
    ap.add_argument("--out", default="models/policy_v2.pt")
    ap.add_argument("--steps", type=int, default=120000)
    ap.add_argument("--n-games", type=int, default=256)
    ap.add_argument("--per-game", type=int, default=4)
    ap.add_argument("--filters", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--rank-blocks", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1, help="資料抽樣與初始化的種子；不同種子的模型可做集成")
    ap.add_argument("--init", default=None, help="從既有權重接續（鑑別式微調用）")
    ap.add_argument("--disc", type=float, default=0.0, help="鑑別式損失的權重；0 = 原本的純生成式訓練")
    ap.add_argument("--disc-smooth", type=float, default=0.1, help="棋力標籤分給相鄰兩級的機率")
    ap.add_argument("--pct-start", type=float, default=0.03)
    args = ap.parse_args()
    device = "cuda"
    torch.manual_seed(args.seed)

    store = load_store(args.data)
    store.pol = None
    val = validation_players(store)
    games = np.flatnonzero(~np.isin(store.player, val))
    rng = np.random.default_rng(0)
    order = rng.permutation(games)
    hold, train_games = np.sort(order[:2000]), order[2000:]
    check_players = rng.choice(val, 200, replace=False)
    check_games = np.concatenate([rng.choice(np.flatnonzero(store.player == p), 20, replace=False)
                                  for p in check_players])
    check_labels = store.rank[check_games[::20]].astype(int)
    print(f"訓練盤 {len(train_games)}（已排除 {len(val)} 位驗證玩家）", flush=True)

    loader = DataLoader(GameBatches(store, train_games, args.n_games, 320, args.seed), batch_size=None,
                        num_workers=args.workers, persistent_workers=True, prefetch_factor=2, pin_memory=True)
    if args.init:
        ck0 = torch.load(args.init, map_location="cpu", weights_only=True)
        args.filters, args.blocks, args.rank_blocks = ck0["filters"], ck0["blocks"], ck0["rank_blocks"]
    net = PolicyNetV2(args.filters, args.blocks, args.rank_blocks).to(device)
    if args.init:
        net.load_state_dict(ck0["model"])
        print(f"從 {args.init}（第 {ck0.get('step')} 步）接續；鑑別式權重 {args.disc}", flush=True)
    print(f"參數 {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=args.pct_start)
    scaler = torch.amp.GradScaler("cuda")
    best = -1.0
    t0 = time.time()
    for step, batch in enumerate(loader, 1):
        batch = to_device(batch, device)
        sel = pick_self_moves(batch, args.per_game)
        b = sel.nonzero(as_tuple=True)[0]
        with torch.autocast("cuda", dtype=torch.float16):
            planes, legal, target = position_inputs_v2(batch, sel)
            if args.disc > 0:
                lp_all = all_rank_loglik(net, net.features(planes), legal, target)
            else:
                logits = net.logits(net.features(planes), batch["rank"][b], legal)
        if args.disc > 0:
            move_loss = -lp_all.gather(1, batch["rank"][b][:, None]).mean()
            game_ll = torch.zeros(len(batch["rank"]), lp_all.shape[1], device=device).index_add_(0, b, lp_all)
            disc_loss = -(soft_targets(batch["rank"], args.disc_smooth) * F.log_softmax(game_ll, -1)).sum(1).mean()
            loss = move_loss + args.disc * disc_loss
        else:
            loss = F.cross_entropy(logits.float(), target)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if step % args.log_every == 0:
            if args.disc > 0:
                gacc = (game_ll.argmax(1) == batch["rank"]).float().mean().item()
                print(f"step {step} move {move_loss.item():.4f} disc {disc_loss.item():.4f} 單盤棋力準確 {gacc:.3f} "
                      f"{step / (time.time() - t0):.2f} step/s", flush=True)
            else:
                acc = (logits.argmax(1) == target).float().mean().item()
                print(f"step {step} loss {loss.item():.4f} top1 {acc:.4f} {step / (time.time() - t0):.2f} step/s",
                      flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                v = to_device(collate_games(store, hold[:256], 320), device)
                v["rank"] = torch.from_numpy(store.rank[hold[:256]].astype(np.int64)).to(device)
                s = pick_self_moves(v, 16)
                vb = s.nonzero(as_tuple=True)[0]
                p, lg, tg = position_inputs_v2(v, s)
                vl = net.logits(net.features(p), v["rank"][vb], lg)
                vloss = F.cross_entropy(vl.float(), tg).item()
                vacc = (vl.argmax(1) == tg).float().mean().item()
            acc20, score20 = rank_check(net, store, check_games, check_labels, device)
            print(f"== step {step} 留出棋局 loss {vloss:.4f} top1 {vacc:.4f} | 驗證玩家 20 盤猜棋力 "
                  f"準確 {acc20:.3f} 得分 {score20:.3f}", flush=True)
            ck = {"model": net.state_dict(), "filters": args.filters, "blocks": args.blocks,
                  "rank_blocks": args.rank_blocks, "version": 2, "step": step,
                  "init": args.init, "disc": args.disc}
            torch.save(ck, args.out.replace(".pt", "_last.pt"))
            if score20 > best:
                best = score20
                torch.save(ck, args.out)
        if step >= args.steps:
            break


if __name__ == "__main__":
    main()
