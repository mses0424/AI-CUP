"""用落子模型為 store 的每一手己方棋算品質特徵，寫入 <store>/policy.npy。

    CUDA_VISIBLE_DEVICES=1 python pipeline/policy_features.py --stores train cand_public test_public
"""
import os as _os, sys as _sys  # 讓 pipeline/ 內的程式能 import 專案根目錄的 gostyle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import os

import numpy as np
import torch

from gostyle.data import collate_games
from gostyle.policy import PolicyNet, move_quality_bins, position_inputs, to_device
from gostyle.store import load_store


def process(net, store, path, max_moves, n_games, chunk, device):
    out = np.lib.format.open_memmap(os.path.join(path, "policy.npy"), mode="w+",
                                    dtype=np.uint8, shape=(len(store.pos), 3))
    order = np.argsort(store.lengths())
    for i in range(0, len(order), n_games):
        idx = order[i:i + n_games]
        batch = to_device(collate_games(store, idx, max_moves), device)
        select = batch["mask"] & batch["is_self"]
        b, t = select.nonzero(as_tuple=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            planes, legal, target = position_inputs(batch, select)
            bins = torch.cat([move_quality_bins(net, planes[j:j + chunk], legal[j:j + chunk],
                                                target[j:j + chunk]) for j in range(0, len(b), chunk)])
        token = store.offsets[idx[b.cpu().numpy()]] + t.cpu().numpy()
        out[token] = bins.cpu().numpy()
        if i % (n_games * 200) == 0:
            print(f"  {i}/{len(order)}", flush=True)
    out.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--stores", nargs="+", default=["train"])
    ap.add_argument("--ckpt", default="runs/policy/policy.pt")
    ap.add_argument("--max-moves", type=int, default=240)
    ap.add_argument("--n-games", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=4096)
    args = ap.parse_args()
    device = "cuda"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    net = PolicyNet(ck["filters"], ck["blocks"])
    net.load_state_dict(ck["model"])
    net = net.to(device).eval()
    for name in args.stores:
        path = os.path.join(args.processed, name)
        store = load_store(path)
        store.pol = None
        print(name, len(store))
        process(net, store, path, args.max_moves, args.n_games, args.chunk, device)


if __name__ == "__main__":
    main()
