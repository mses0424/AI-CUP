"""用凍結的 go_rank v4big 骨幹，替每盤棋的己方每一手抽「深層特徵」，存成 fp16 memmap。

每手 200 維：
    0–191  骨幹共用特徵在實際落點上的向量（看全盤後對這一手的理解）
    192–196 實際落點在棋力 0/2/4/6/8 下的 log 機率（這手像哪個棋力的人下的）
    197    棋力 4 下的熵（局面難度）
    198    棋力 4 下實際落點的名次 log(1+rank)
    199    手數 / 240
每盤最多 120 手（=240 手內的己方棋）。輸出 {out}.npy (N,120,200) 與 {out}_len.npy (N,)。
    python experiments/deepfeat.py --store data/processed/cand_public2 --out runs/deep/cand_public2
    python experiments/deepfeat.py --store data/processed/train --games runs/deep/train_games.npy --out runs/deep/train
"""
import os as _os, sys as _sys  # 讓 experiments/ 內的程式能 import gostyle 與 pipeline/ 的模組
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "pipeline")]
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from gostyle.playerpol import load_trunk, positions

T, D = 120, 200
RANKS = (0, 2, 4, 6, 8)


@torch.no_grad()
def featurize(net, planes, legal, target):
    with torch.autocast("cuda", dtype=torch.float16):
        feat = net.features(planes)
        n = len(feat)
        tgt = target.clamp(max=360)
        point = feat.flatten(2).gather(2, tgt[:, None, None].expand(-1, feat.shape[1], 1))[..., 0].float()
        lps = []
        for r in RANKS:
            rk = torch.full((n,), r, dtype=torch.long, device=feat.device)
            lp = F.log_softmax(net.logits(feat, rk, legal).float(), -1)
            lps.append(lp.gather(1, target[:, None])[:, 0])
            if r == 4:
                ent = -(lp.exp() * lp.clamp(min=-30)).sum(1)
                place = (lp > lps[-1][:, None]).sum(1).float()
    return torch.cat([point, torch.stack(lps, 1).clamp(min=-30), ent[:, None], torch.log1p(place)[:, None]], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--games", default=None, help="要算的盤序號 .npy；不給就全部")
    ap.add_argument("--out", required=True)
    ap.add_argument("--trunk", default="../go_rank/models/policy_v4big_last.pt")
    ap.add_argument("--chunk", type=int, default=24)
    args = ap.parse_args()
    from gostyle.store import load_store
    st = load_store(args.store, mmap=False)
    games = np.load(args.games) if args.games else np.arange(len(st.player))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out = np.lib.format.open_memmap(args.out + ".npy", "w+", np.float16, (len(games), T, D))
    lens = np.zeros(len(games), np.int16)
    net = load_trunk(args.trunk, "cuda")
    for i in range(0, len(games), args.chunk):
        g = games[i:i + args.chunk]
        planes, legal, target, gi = positions(st, g, max_len=240)
        rows = []
        for j in range(0, len(target), 1024):
            rows.append(featurize(net, planes[j:j + 1024], legal[j:j + 1024], target[j:j + 1024]))
        f = torch.cat(rows)
        gi = gi.cpu().numpy()
        # positions() 依 (盤, 手) 排序；每盤內的序號 = 第幾手己方棋
        starts = np.r_[0, np.flatnonzero(np.diff(gi)) + 1]
        slot = np.arange(len(gi)) - np.repeat(starts, np.diff(np.r_[starts, len(gi)]))
        keep = slot < T
        ply = (2 * slot + 1) / 240.0
        f = torch.cat([f, torch.as_tensor(ply, device=f.device, dtype=f.dtype)[:, None]], 1)
        block = np.zeros((len(g), T, D), np.float16)
        block[gi[keep], slot[keep]] = f[torch.as_tensor(keep, device=f.device)].cpu().numpy().astype(np.float16)
        out[i:i + len(g)] = block
        np.add.at(lens, i + gi[keep], 1)
        if (i // args.chunk) % 50 == 0:
            print(f"{i + len(g)}/{len(games)}", flush=True)
    out.flush()
    np.save(args.out + "_len.npy", lens)
    print("完成", flush=True)


if __name__ == "__main__":
    main()
