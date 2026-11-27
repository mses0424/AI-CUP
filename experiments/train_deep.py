"""深層特徵風格模型：deepfeat.py 抽出的每手 200 維特徵 → Transformer → 棋局向量。

訓練資料 = 4000 位訓練玩家各 20 盤 + 該池候選（從頭就一起訓練，加權取樣）。兩池各自一個模型，不混用。
--mode selfcheck：候選只用 pool_problem 的 8 盤，對留出棋局打分，並與現有融合分數比較。
--mode real   ：候選全部 10 盤，對正式查詢打分，存 runs/src_deep_real_{pool}.npz（鍵 deep）供 predict --extra。
    python experiments/train_deep.py --pool public2 --mode selfcheck
"""
import os as _os, sys as _sys  # 讓 experiments/ 內的程式能 import gostyle 與 pipeline/ 的模組
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "pipeline")]
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gostyle.model import SubCenterArcFace, episode_loss
from gostyle.scoring import contest_score, problem_from_files, standardize
from gostyle.store import load_store

T, D = 120, 200


class DeepStyle(nn.Module):
    def __init__(self, d=256, layers=4, heads=8, emb=256, dropout=0.1, dim=D):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(dim, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Embedding(T, d)
        self.color = nn.Embedding(2, d)
        layer = nn.TransformerEncoderLayer(d, heads, 3 * d, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.attn = nn.Linear(d, 1)
        self.out = nn.Linear(2 * d, emb)
        self.rank_head = nn.Linear(emb, 10)

    def forward(self, x, mask, color):
        h = self.inp(x) + self.pos.weight[None, :x.shape[1]] + self.color(color)[:, None]
        h = self.norm(self.enc(h, src_key_padding_mask=~mask))
        a = self.attn(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(1)
        m = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return F.normalize(self.out(torch.cat([(h * a[..., None]).sum(1), m], 1)), dim=-1)


class Feats:
    """所有棋局的特徵，依全域序號取。
    feat=all  ：資料小就整批放 GPU；太大（--stream）就留在硬碟 memmap，每批讀取。
    feat=pca  ：192 維骨幹特徵投影到前 pca 個主成分（+8 個純量），逐段轉換後整批放 GPU。
    feat=scalar：只用 8 個純量。"""

    def __init__(self, parts, dev, feat="all", pca=64, stream=False):
        self.dev = dev
        self.len = torch.cat([torch.from_numpy(np.asarray(p[1]).astype(np.int64)) for p in parts]).to(dev)
        self.color = torch.cat([torch.from_numpy(np.asarray(p[2]).astype(np.int64)) for p in parts]).to(dev)
        s0 = torch.from_numpy(np.ascontiguousarray(parts[0][0][:8000])).to(dev)
        valid = torch.arange(T, device=dev)[None] < self.len[:8000, None]
        sample = s0[valid].float()
        del s0
        self.mu, self.sd = sample.mean(0), sample.std(0).clamp(min=1e-3)
        self.stream = feat == "all" and stream
        self.offsets = np.cumsum([0] + [len(p[0]) for p in parts])
        if self.stream:
            self.parts = [p[0] for p in parts]
            self.dim = D
            return
        if feat == "pca":
            z = ((sample[:, :192] - self.mu[:192]) / self.sd[:192])[::2]
            _, _, V = torch.linalg.svd(z - z.mean(0), full_matrices=False)
            proj = V[:pca].T
            zs = z @ proj
        out = []
        for p in parts:
            for i in range(0, len(p[0]), 4096):
                xi = torch.from_numpy(np.ascontiguousarray(p[0][i:i + 4096])).to(dev)
                if feat == "all":
                    out.append(xi)
                elif feat == "scalar":
                    out.append(xi[..., 192:].contiguous())
                else:
                    xi = xi.float()
                    zi = ((xi[..., :192] - self.mu[:192]) / self.sd[:192]) @ proj
                    out.append(torch.cat([zi, xi[..., 192:]], -1).half())
        self.x = torch.cat(out)
        del out
        if feat == "scalar":
            self.mu, self.sd = self.mu[192:], self.sd[192:]
        elif feat == "pca":
            self.mu = torch.cat([torch.zeros(pca, device=dev), self.mu[192:]])
            self.sd = torch.cat([zs.std(0).clamp(min=1e-3), self.sd[192:]])
        self.dim = self.x.shape[-1]

    def shape(self):
        return (int(self.offsets[-1]), T, self.dim)

    def _gather(self, idx):
        if not self.stream:
            return self.x[torch.as_tensor(idx, device=self.dev)]
        idx = np.asarray(idx)
        out = np.empty((len(idx), T, D), np.float16)
        part = np.searchsorted(self.offsets, idx, "right") - 1
        for k in np.unique(part):
            sel = np.flatnonzero(part == k)
            local = idx[sel] - self.offsets[k]
            order = np.argsort(local)
            out[sel[order]] = self.parts[k][local[order]]
        return torch.from_numpy(out).to(self.dev, non_blocking=True)

    def batch(self, idx, rng=None):
        x = (self._gather(idx).float() - self.mu) / self.sd
        idx = torch.as_tensor(np.asarray(idx), device=self.dev)
        L = self.len[idx]
        start = torch.zeros_like(L)
        if rng is not None:  # 擴增：隨機跳過開局、隨機截短
            skip = torch.as_tensor(rng.integers(0, 25, len(idx)), device=L.device)
            skip = torch.where(torch.as_tensor(rng.random(len(idx)) < 0.3, device=L.device), skip, 0)
            start = torch.minimum(skip, (L - 10).clamp(min=0))
            cut = torch.as_tensor(rng.integers(30, T + 1, len(idx)), device=L.device)
            L = torch.where(torch.as_tensor(rng.random(len(idx)) < 0.3, device=L.device), torch.minimum(L, cut), L)
        t = torch.arange(T, device=x.device)[None]
        mask = (t >= start[:, None]) & (t < L[:, None])
        x = x * mask[..., None]
        if rng is not None:
            x = F.dropout(x, 0.1)
        return x, mask, self.color[idx]


@torch.no_grad()
def embed(model, feats, idx, bs=512):
    model.eval()
    out = [model(*feats.batch(idx[i:i + bs])) for i in range(0, len(idx), bs)]
    model.train()
    return torch.cat(out)


def score(model, feats, cand_idx, q_idx):
    """cand_idx: (C, G) 全域序號；q_idx: 每題的全域序號清單 → (Q, C) 的 cos（平均向量）。"""
    C, G = cand_idx.shape
    g = embed(model, feats, cand_idx.ravel()).view(C, G, -1)
    proto = F.normalize(g.mean(1), dim=-1)
    flat = np.concatenate(q_idx)
    qe = embed(model, feats, flat)
    qid = torch.as_tensor(np.repeat(np.arange(len(q_idx)), [len(q) for q in q_idx]), device=qe.device)
    qm = F.normalize(torch.zeros(len(q_idx), qe.shape[1], device=qe.device).index_add_(0, qid, qe), dim=-1)
    return (qm @ proto.T).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="public2")
    ap.add_argument("--mode", choices=["selfcheck", "real"], default="selfcheck")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--players", type=int, default=32)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--boost", type=float, default=0.4, help="每批中候選玩家的比例")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--feat", choices=["all", "scalar", "pca"], default="all")
    ap.add_argument("--pca", type=int, default=64)
    ap.add_argument("--parts", nargs="*", default=["a", "b"], help="訓練特徵分段 runs/deep/train_{a,b,c,d}")
    ap.add_argument("--stream", action="store_true", help="feat=all 且資料大時，留在硬碟每批讀取")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--emb", type=int, default=256)
    ap.add_argument("--ckpt-every", type=int, default=2500, help="每幾步存一次可接續的存檔 runs/{name}/resume.pt")
    ap.add_argument("--resume", action="store_true", help="從 runs/{name}/resume.pt 接續")
    args = ap.parse_args()
    dev = "cuda"
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    name = args.name or f"deep_{args.mode}_{args.pool}"
    os.makedirs(f"runs/{name}", exist_ok=True)
    json.dump(vars(args), open(f"runs/{name}/args.json", "w"), indent=1)

    tr = load_store("data/processed/train")
    allg = np.load("runs/deep/train_games.npy")
    part_games = {"a": allg[:40000], "b": allg[40000:]}
    parts, tgs = [], []
    for s_ in args.parts:
        g = part_games[s_] if s_ in part_games else np.load(f"runs/deep/train_games_{s_}.npy")
        x = np.load(f"runs/deep/train_{s_}.npy", mmap_mode="r")
        assert len(x) == len(g), s_
        parts.append((x, np.load(f"runs/deep/train_{s_}_len.npy"), tr.target_color[g]))
        tgs.append(g)
    tg = np.concatenate(tgs)
    tr_player = tr.player[tg]
    tr_rank = tr.rank[tg].astype(np.int64)

    cst = load_store(f"data/processed/cand_{args.pool}", mmap=False)
    cx = np.load(f"runs/deep/cand_{args.pool}.npy", mmap_mode="r")
    parts.append((cx, np.load(f"runs/deep/cand_{args.pool}_len.npy"), cst.target_color))
    off_c = len(tg)
    if args.mode == "selfcheck":
        from pool_selfcheck import pool_problem
        prob = pool_problem(cst, np.unique(cst.player))
        cand_games = prob.cand_games
        q_global = [off_c + np.asarray(q) for q in prob.q_games]
        assert prob.q_store is prob.cand_store or len(prob.q_store.player) == len(cst.player)
    else:
        prob = problem_from_files("data/processed", args.pool)
        tst = prob.q_store
        tx = np.load(f"runs/deep/test_{args.pool}.npy", mmap_mode="r")
        parts.append((tx, np.load(f"runs/deep/test_{args.pool}_len.npy"), tst.target_color))
        cand_games = prob.cand_games
        q_global = [off_c + len(cst.player) + np.asarray(q) for q in prob.q_games]
    feats = Feats(parts, dev, args.feat, args.pca, args.stream)
    cand_global = off_c + cand_games
    print(f"特徵 {feats.shape()}，GPU {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

    # 類別：訓練玩家 + 候選（候選只用 cand_games 內的盤）
    tnames, tlab = np.unique(tr_player, return_inverse=True)
    o = np.argsort(tlab, kind="stable")
    groups = np.split(o, np.flatnonzero(np.diff(tlab[o])) + 1)
    granks = [tr_rank[g[0]] for g in groups]
    n_train = len(groups)
    for c in range(len(cand_games)):
        groups.append(cand_global[c])
        granks.append(-1)
    granks = torch.as_tensor(granks, device=dev)
    print(f"訓練玩家 {n_train}，候選 {len(cand_games)}", flush=True)

    model = DeepStyle(args.d, args.layers, args.heads, args.emb, dim=feats.dim).to(dev)
    head = SubCenterArcFace(len(groups), args.emb).to(dev)
    print(f"模型參數 {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    log_scale = nn.Parameter(torch.tensor(math.log(20.0), device=dev))
    params = list(model.parameters()) + list(head.parameters()) + [log_scale]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.02)
    P, K = args.players, args.games
    n_c = int(round(P * args.boost))
    t0 = time.time()
    meter = []
    start = 1
    rpath = f"runs/{name}/resume.pt"
    if args.resume and os.path.exists(rpath):
        ck = torch.load(rpath, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); head.load_state_dict(ck["head"])
        with torch.no_grad():
            log_scale.copy_(ck["log_scale"])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"].cpu()); torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        meter = ck["meter"]
        start = ck["step"] + 1
        print(f"從 {rpath} 接續，第 {start} 步", flush=True)
    t0 = time.time() - (start - 1) / 2.5
    for step in range(start, args.steps + 1):
        lr = args.lr * min(1, step / 1000) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        pl = np.concatenate([rng.choice(n_train, P - n_c, replace=False),
                             n_train + rng.choice(len(cand_games), n_c, replace=False)])
        idx = np.concatenate([rng.choice(groups[p], K, replace=len(groups[p]) < K) for p in pl])
        x, mask, color = feats.batch(idx, rng)
        with torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
            emb = model(x, mask, color)
        emb = emb.float()
        lab = torch.as_tensor(np.repeat(pl, K), device=dev)
        loss_ep = episode_loss(emb, P, K, log_scale)
        loss_arc = head(emb, lab, min(1.0, step / (0.2 * args.steps)))
        rk = granks[lab]
        ok = rk >= 0
        loss_rank = F.cross_entropy(model.rank_head(emb[ok] * 16), rk[ok]) if ok.any() else emb.sum() * 0
        loss = loss_ep + 0.5 * loss_arc + 0.1 * loss_rank
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        meter.append((loss_ep.item(), loss_arc.item()))
        if step % 500 == 0:
            m = np.mean(meter[-500:], 0)
            print({"step": step, "ep": round(m[0], 4), "arc": round(m[1], 4), "speed": round(step / (time.time() - t0), 1)}, flush=True)
        if args.mode == "selfcheck" and (step % 5000 == 0 or step == args.steps):
            S = score(model, feats, cand_global, q_global)
            print(f"step {step} 自我驗證 deep 單獨 {contest_score(S, prob.answers)[0]:.4f}", flush=True)
        if args.ckpt_every and step % args.ckpt_every == 0 and step < args.steps:
            torch.save({"model": model.state_dict(), "head": head.state_dict(), "log_scale": log_scale.detach(),
                        "opt": opt.state_dict(), "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(), "meter": meter[-500:], "step": step}, rpath + ".tmp")
            os.replace(rpath + ".tmp", rpath)
    torch.save({"args": vars(args), "model": model.state_dict()}, f"runs/{name}/model.pt")
    S = score(model, feats, cand_global, q_global)
    out = f"runs/src_{name}.npz" if args.name else f"runs/src_deep_{args.mode}_{args.pool}.npz"
    np.savez(out, deep=S)
    print(f"存到 {out}", flush=True)
    if args.mode == "selfcheck":
        from predict import combine
        ans = prob.answers
        z = np.load(f"runs/src_ftpool_a_cand_{args.pool}.npz")
        assert (z["answers"] == ans).all()
        f = json.load(open("configs/fusion_pool.json"))
        base = combine({k: z[k] for k in ("ret", "mean", "kde")}, f["weights"])
        pp = np.load(f"runs/src_pp_selfcheck_{args.pool}.npz")["pp"]
        base_pp = base + 0.36 * base.std() * standardize(pp)

        def fin(s):
            return contest_score(s - f["csls_lambda"] * np.sort(s, 0)[-f["csls_k"]:].mean(0)[None], ans)[0]
        print(f"deep 單獨 {contest_score(S, ans)[0]:.4f}｜現有融合 {fin(base):.4f}｜+pp {fin(base_pp):.4f}", flush=True)
        for w in (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5):
            print(f"  +pp +deep {w}×：{fin(base_pp + w * base.std() * standardize(S)):.4f}", flush=True)
    print("DEEP_DONE", flush=True)


if __name__ == "__main__":
    main()
