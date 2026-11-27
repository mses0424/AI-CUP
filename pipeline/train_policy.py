"""訓練分棋力人類落子模型（給 policy_features.py 用）。

    CUDA_VISIBLE_DEVICES=1 python pipeline/train_policy.py --steps 40000
"""
import os as _os, sys as _sys  # 讓 pipeline/ 內的程式能 import 專案根目錄的 gostyle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from gostyle.data import collate_games
from gostyle.policy import PolicyNet, position_inputs, to_device
from gostyle.store import load_store
from gostyle.tasks import build_tasks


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


def run_step(net, batch, per_game):
    """每盤隨機抽 per_game 手己方棋（棋力標籤只對目標玩家成立）。"""
    noise = torch.rand(batch["mask"].shape, device=batch["mask"].device)
    noise[~(batch["mask"] & batch["is_self"])] = -1
    kth = noise.topk(per_game, dim=1).values[:, -1:]
    select = noise >= kth.clamp(min=0)
    b = select.nonzero(as_tuple=True)[0]
    planes, legal, target = position_inputs(batch, select)
    logits = net.logits(net.features(planes), batch["rank"][b], legal)
    return F.cross_entropy(logits.float(), target), (logits.argmax(1) == target).float().mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/train")
    ap.add_argument("--out", default="runs/policy")
    ap.add_argument("--exclude-fold", type=int, default=None)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--n-games", type=int, default=256)
    ap.add_argument("--per-game", type=int, default=4)
    ap.add_argument("--filters", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda"

    store = load_store(args.data)
    rng = np.random.default_rng(0)
    games = np.arange(len(store))
    if args.exclude_fold is not None:
        # 本機模擬的驗證玩家不能被落子模型看過，否則模擬題的特徵比正式賽更準
        games = games[~np.isin(store.player, build_tasks(store, args.exclude_fold)["players"])]
        print(f"排除 fold {args.exclude_fold} 驗證玩家後剩 {len(games)} 盤")
    order = rng.permutation(games)
    val_games, train_games = np.sort(order[:2000]), order[2000:]
    loader = DataLoader(GameBatches(store, train_games, args.n_games, 320, 1), batch_size=None,
                        num_workers=args.workers, persistent_workers=True, prefetch_factor=2, pin_memory=True)

    net = PolicyNet(args.filters, args.blocks).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda")

    t0 = time.time()
    for step, batch in enumerate(loader, 1):
        batch = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.float16):
            loss, acc = run_step(net, batch, args.per_game)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if step % args.log_every == 0:
            print(f"step {step} loss {loss.item():.4f} top1 {acc.item():.4f} "
                  f"{step / (time.time() - t0):.2f} step/s", flush=True)
        if step % 5000 == 0 or step == args.steps:
            torch.save({"model": net.state_dict(), "filters": args.filters, "blocks": args.blocks},
                       os.path.join(args.out, "policy.pt"))
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                v = collate_games(store, val_games[:256], 320)
                v["rank"] = store.rank[val_games[:256]].astype(np.int64)
                vl, va = run_step(net, to_device(v, device), 16)
            net.train()
            print(f"== val step {step} loss {vl.item():.4f} top1 {va.item():.4f}", flush=True)
        if step >= args.steps:
            break


if __name__ == "__main__":
    main()
