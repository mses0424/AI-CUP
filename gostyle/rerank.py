"""第二階段重新排序：查詢棋局的每手向量直接注意候選 10 盤的每手向量，輸出「是同一人」的分數。

第一階段（每盤壓成一個向量再比）只看得到摘要；這裡讓查詢的每一手去找候選棋局中相似的局面與應對，
用來分辨前 20 名裡彼此很像的候選。每手向量來自凍結的棋局編碼器（GoStyleEncoder.tokens）。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import collate_games


class CrossBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.ln_q, self.ln_k, self.ln_f = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))

    def forward(self, x, mem, mem_mask):
        N, Lq, d = x.shape
        Lk = mem.shape[1]
        q = self.q(self.ln_q(x)).view(N, Lq, self.h, -1).transpose(1, 2)
        k, v = self.kv(self.ln_k(mem)).chunk(2, -1)
        k = k.view(N, Lk, self.h, -1).transpose(1, 2)
        v = v.view(N, Lk, self.h, -1).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mem_mask[:, None, None, :])
        x = x + self.o(a.transpose(1, 2).reshape(N, Lq, d))
        return x + self.ff(self.ln_f(x))


class CrossScorer(nn.Module):
    def __init__(self, d_in=384, d=256, heads=8, layers=2):
        super().__init__()
        self.in_q = nn.Linear(d_in, d)
        self.in_g = nn.Linear(d_in, d)
        self.e_seg = nn.Embedding(2, d)  # 0=查詢、1=候選，讓模型知道 key 來自哪一方
        self.blocks = nn.ModuleList(CrossBlock(d, heads) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        # MaxSim（逐手最相似）：查詢每一手在候選所有手中找最像的一手，取平均；給模型一個現成的「相似」訊號
        self.sim_q = nn.Linear(d_in, 128)
        self.sim_g = nn.Linear(d_in, 128)
        self.sim_scale = nn.Parameter(torch.tensor(0.0))
        self.base_scale = nn.Parameter(torch.tensor(20.0))  # 第一階段（平均向量 cos）的權重；本模型只學修正量

    def forward(self, q, q_mask, g, g_mask, base):
        """q (N, Lq, d_in)、g (N, Lk, d_in)；mask 為 True 表示有效；base (N,) 為第一階段 cos。回傳 (N,) 分數。"""
        zq = F.normalize(self.sim_q(q), dim=-1)
        zg = F.normalize(self.sim_g(g), dim=-1)
        sim = torch.einsum("nqd,nkd->nqk", zq, zg).masked_fill(~g_mask[:, None, :], -1.0)
        wq = q_mask.float()
        maxsim = (sim.amax(-1) * wq).sum(1) / wq.sum(1).clamp(min=1)
        x = self.in_q(q) + self.e_seg.weight[0]
        mem = self.in_g(g) + self.e_seg.weight[1]
        for b in self.blocks:
            x = b(x, mem, g_mask)
        w = q_mask.float()[..., None]
        pooled = (x * w).sum(1) / w.sum(1).clamp(min=1)
        return self.base_scale * base + self.out(pooled).squeeze(-1) + self.sim_scale * maxsim


@torch.no_grad()
def game_tokens(trunk, store, idx, d4=0, device="cuda"):
    """回傳 (B, T, d) float32 每手向量與 (B, T) 有效遮罩，順序與 idx 相同。"""
    batch = collate_games(store, np.asarray(idx), trunk.cfg.max_len)
    batch = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in batch.items()}
    batch["d4"] = torch.full((len(idx),), d4, device=device)
    with torch.autocast("cuda", dtype=torch.float16):
        x, attend = trunk.tokens(batch)
        seeds = trunk.seeds.expand(x.shape[0], -1, -1)
        emb = F.normalize(trunk.neck(trunk.head(trunk.pool(seeds, x, attend[:, None, None, :]).flatten(1))).float(), dim=-1)
    return x.float(), attend, emb


def first_stage(emb, q_idx, cand_groups, center):
    """第一階段分數：查詢平均向量 vs 候選平均向量的 cos（減去全體中心後）。"""
    e = F.normalize(emb - center, dim=-1)
    qe = F.normalize(e[q_idx].mean(0), dim=-1)
    ge = torch.stack([F.normalize(e[g].mean(0), dim=-1) for g in cand_groups])
    return ge @ qe


def pack(x, attend, groups):
    """把多盤的每手向量依 groups（每組的盤索引清單）串成一條序列，回傳 (G, L, d) 與遮罩。"""
    seqs = [torch.cat([x[i][attend[i]] for i in g]) for g in groups]
    L = max(len(s) for s in seqs)
    out = x.new_zeros(len(seqs), L, x.shape[-1])
    mask = torch.zeros(len(seqs), L, dtype=torch.bool, device=x.device)
    for j, s in enumerate(seqs):
        out[j, :len(s)] = s
        mask[j, :len(s)] = True
    return out, mask
