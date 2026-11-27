"""棋局編碼器：逐手 token（落點 + 局部棋形 CNN + 規則特徵）→ Transformer → 棋局向量。

CNN 看每手周圍的局部盤面，Transformer 看整盤的落子順序，比對每手都跑全盤
ResNet 省一個數量級的運算，同時保留棋形資訊。
"""
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .engine import BOARD, N_FLAGS, N_POINTS


def d4_table():
    """8 x 361 的查表：d4[g, pos] 是 pos 經第 g 個對稱變換後的位置。"""
    y, x = torch.meshgrid(torch.arange(BOARD), torch.arange(BOARD), indexing="ij")
    m = BOARD - 1
    maps = [(x, y), (m - x, y), (x, m - y), (m - x, m - y),
            (y, x), (m - y, x), (y, m - x), (m - y, m - x)]
    return torch.stack([(b * BOARD + a).flatten() for a, b in maps])


def board_history(pos, black, removed, mask):
    """用落子與提子事件累加出每手落子前的盤面 (B, T, 361)，黑 +1、白 -1。"""
    B, T = pos.shape
    dev = pos.device
    b = torch.arange(B, device=dev)[:, None].expand(B, T)
    t = torch.arange(T, device=dev)[None].expand(B, T)
    sign = black.to(torch.int8) * 2 - 1
    delta = torch.zeros(B, T + 1, N_POINTS, dtype=torch.int8, device=dev)
    delta.index_put_((b[mask], t[mask] + 1, pos[mask]), sign[mask], accumulate=True)
    gone = mask & (removed > 0) & (removed <= T)
    delta.index_put_((b[gone], removed[gone], pos[gone]), -sign[gone], accumulate=True)
    return delta.cumsum(1, dtype=torch.int8)[:, :T]


@dataclass
class ModelConfig:
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 8
    ff_mult: int = 3
    dropout: float = 0.1
    emb_dim: int = 512
    max_len: int = 240
    patch: int = 9
    n_seeds: int = 4
    n_ranks: int = 10
    pol_bins: int = 18  # 落子品質特徵的分桶數（含 0=未知），需與 policy_features.py 一致
    grad_ckpt: bool = False  # 用時間換記憶體，讓單卡能放更大的批次


class Attention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * d, bias=False)
        self.proj = nn.Linear(d, d)

    def forward(self, query, context, key_mask):
        B, Tq, d = query.shape
        Tc = context.shape[1]
        q = self.q(query)
        k, v = self.kv(context).chunk(2, -1)
        q = q.view(B, Tq, self.heads, -1).transpose(1, 2)
        k = k.view(B, Tc, self.heads, -1).transpose(1, 2)
        v = v.view(B, Tc, self.heads, -1).transpose(1, 2)
        drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask, dropout_p=drop)
        return self.proj(out.transpose(1, 2).reshape(B, Tq, d))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.norm1 = nn.LayerNorm(d)
        self.attn = Attention(d, cfg.n_heads, cfg.dropout)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * cfg.ff_mult), nn.GELU(), nn.Dropout(cfg.dropout),
                                nn.Linear(d * cfg.ff_mult, d), nn.Dropout(cfg.dropout))

    def forward(self, x, key_mask):
        h = self.norm1(x)
        x = x + self.attn(h, h, key_mask)
        return x + self.ff(self.norm2(x))


class GoStyleEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.register_buffer("d4", d4_table(), persistent=False)
        r = cfg.patch // 2
        oy, ox = torch.meshgrid(torch.arange(-r, r + 1), torch.arange(-r, r + 1), indexing="ij")
        self.register_buffer("patch_y", oy.flatten(), persistent=False)
        self.register_buffer("patch_x", ox.flatten(), persistent=False)

        self.e_pos = nn.Embedding(N_POINTS, d)
        self.e_time = nn.Embedding(cfg.max_len, d)
        self.e_self = nn.Embedding(2, d)
        self.e_black = nn.Embedding(2, d)
        self.e_libs = nn.Embedding(8, d)
        self.e_caps = nn.Embedding(8, d)
        self.e_flags = nn.Embedding(N_FLAGS, d)
        self.e_pol = nn.ModuleList(nn.Embedding(cfg.pol_bins, d) for _ in range(3))
        # 與前一手、前兩手的相對位移（±9 內 19x19 格，其餘歸一類，再加「無前手」）
        self.e_rel1 = nn.Embedding(N_POINTS + 2, d)
        self.e_rel2 = nn.Embedding(N_POINTS + 2, d)
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1), nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Flatten(), nn.Linear(64 * ((cfg.patch + 3) // 4) ** 2, d),
        )
        self.in_norm = nn.LayerNorm(d)
        self.in_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.out_norm = nn.LayerNorm(d)
        self.seeds = nn.Parameter(torch.randn(cfg.n_seeds, d) * 0.02)
        self.pool = Attention(d, cfg.n_heads, 0.0)
        self.head = nn.Sequential(nn.Linear(d * cfg.n_seeds, d * 2), nn.GELU(),
                                  nn.Linear(d * 2, cfg.emb_dim))
        # BNNeck：扣掉所有棋局共用的分量。少了它，平均數百手後棋局差異極小，
        # ArcFace 會把全部向量往同一方向推，整個模型塌成一點
        self.neck = nn.BatchNorm1d(cfg.emb_dim, affine=False)
        self.rank_head = nn.Linear(cfg.emb_dim, cfg.n_ranks)

    def _rel(self, y, x, lag):
        dy = y - y.roll(lag, 1)
        dx = x - x.roll(lag, 1)
        idx = (dy + 9) * BOARD + dx + 9
        idx = idx.where((dy.abs() <= 9) & (dx.abs() <= 9), torch.full_like(idx, N_POINTS))
        idx[:, :lag] = N_POINTS + 1
        return idx

    def _patches(self, pos, black, removed, mask):
        """切出每手落點周圍、落子前的局部盤面（相對落子方顏色）。"""
        sign = black.to(torch.int8) * 2 - 1
        board = board_history(pos, black, removed, mask)[mask]  # N x 361

        p = pos[mask]
        py = (p // BOARD)[:, None] + self.patch_y
        px = (p % BOARD)[:, None] + self.patch_x
        inside = (py >= 0) & (py < BOARD) & (px >= 0) & (px < BOARD)
        idx = py.clamp(0, BOARD - 1) * BOARD + px.clamp(0, BOARD - 1)
        v = board.gather(1, idx) * sign[mask][:, None]
        planes = torch.stack([(v == 1) & inside, (v == -1) & inside, ~inside], 1)
        P = self.cfg.patch
        return planes.view(-1, 3, P, P).to(self.cnn[0].weight.dtype)

    def forward(self, batch):
        x, attend = self.tokens(batch)
        key_mask = attend[:, None, None, :]
        seeds = self.seeds.expand(x.shape[0], -1, -1)
        pooled = self.pool(seeds, x, key_mask)
        return F.normalize(self.neck(self.head(pooled.flatten(1))), dim=-1)

    def tokens(self, batch):
        """每手的向量 (B, T, d) 與有效位置 (B, T)；forward 在此之上做注意力池化。重新排序模型也直接用它。"""
        mask = batch["mask"]
        pos = self.d4[batch["d4"][:, None], batch["pos"]]
        y, x = pos // BOARD, pos % BOARD
        T = pos.shape[1]

        tok = (self.e_pos(pos) + self.e_time(torch.arange(T, device=pos.device))
               + self.e_self(batch["is_self"].long()) + self.e_black(batch["black"].long())
               + self.e_libs(batch["libs"]) + self.e_caps(batch["caps"])
               + self.e_flags(batch["flags"])
               + sum(e(batch["pol"][..., i]) for i, e in enumerate(self.e_pol))
               + self.e_rel1(self._rel(y, x, 1)) + self.e_rel2(self._rel(y, x, 2)))
        shape = self.cnn(self._patches(pos, batch["black"], batch["removed"], mask))
        tok = tok.masked_scatter(mask[..., None], tok[mask] + shape)
        x = self.in_drop(self.in_norm(tok))

        # skip：遮蔽前幾手，但盤面仍由完整手順重建
        attend = mask
        if "skip" in batch:
            attend = mask & (torch.arange(T, device=pos.device)[None] >= batch["skip"][:, None])
        key_mask = attend[:, None, None, :]
        for block in self.blocks:
            if self.cfg.grad_ckpt and self.training:
                x = checkpoint(block, x, key_mask, use_reentrant=False)
            else:
                x = block(x, key_mask)
        return self.out_norm(x), attend


class SubCenterArcFace(nn.Module):
    """每位玩家 k 個子中心，容納同一玩家的多種棋風（如不同開局庫）。"""

    def __init__(self, n_classes, dim, k=3, scale=32.0, margin=0.25):
        super().__init__()
        # 權重會被正規化，初始範數越大，Adam 每步能轉動的角度越小；範數約 1 才學得動
        self.weight = nn.Parameter(torch.randn(n_classes, k, dim) / dim ** 0.5)
        self.scale, self.margin = scale, margin

    def cosine(self, emb):
        w = F.normalize(self.weight, dim=-1)
        return torch.einsum("bd,nkd->bnk", emb, w).amax(-1)

    def forward(self, emb, labels, margin_scale=1.0):
        cos = self.cosine(emb.float()).clamp(-1 + 1e-5, 1 - 1e-5)
        m = self.margin * margin_scale
        target = cos.gather(1, labels[:, None])
        phi = torch.cos(torch.acos(target) + m)
        logits = cos.scatter(1, labels[:, None], phi)
        return F.cross_entropy(logits * self.scale, labels)


def episode_loss(emb, P, K, log_scale):
    """把每位玩家的 K 盤對半切成 support / query，算玩家原型的多類別對比損失。

    同時評估「多盤合併」與「單盤」兩種查詢，對應比賽的 5–20 盤查詢與 KDE 計分。
    """
    z = emb.float().view(P, K, -1)
    n = K // 2
    support = F.normalize(z[:, :n].mean(1), dim=-1)
    query = F.normalize(z[:, n:].mean(1), dim=-1)
    single = z[:, n]
    scale = log_scale.exp().clamp(max=64.0)
    target = torch.arange(P, device=z.device)
    logits = scale * (query @ support.T)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)
            + F.cross_entropy(scale * (single @ support.T), target)) / 3


def config_dict(cfg):
    return asdict(cfg)
