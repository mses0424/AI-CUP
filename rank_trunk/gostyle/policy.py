"""分棋力的人類落子模型：輸出每手棋「像弱棋手還是強棋手」，當成編碼器的落子品質特徵。

共用骨幹、棋力條件只接在最後一層，所以同一盤面算兩個棋力只需多跑一次輸出層。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .engine import BOARD, N_POINTS
from .model import board_history

N_PLANES = 7
WEAK_RANK = 1    # C
STRONG_RANK = 8  # 5D
POL_BINS = 18    # 與 ModelConfig.pol_bins 一致


class ResBlock(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(f, f, 3, padding=1, bias=False), nn.BatchNorm2d(f), nn.GELU(),
                                 nn.Conv2d(f, f, 3, padding=1, bias=False), nn.BatchNorm2d(f))

    def forward(self, x):
        return F.gelu(x + self.net(x))


class PolicyNet(nn.Module):
    def __init__(self, filters=64, blocks=8, n_ranks=10):
        super().__init__()
        self.stem = nn.Conv2d(N_PLANES, filters, 3, padding=1)
        self.coord = nn.Parameter(torch.zeros(1, filters, BOARD, BOARD))
        self.blocks = nn.Sequential(*[ResBlock(filters) for _ in range(blocks)])
        self.rank = nn.Embedding(n_ranks, filters)
        self.out = nn.Sequential(nn.Conv2d(filters, filters, 1), nn.GELU(), nn.Conv2d(filters, 1, 1))

    def features(self, x):
        return self.blocks(self.stem(x) + self.coord)

    def logits(self, feat, rank, legal):
        h = feat + self.rank(rank)[..., None, None]
        out = self.out(h).flatten(1)
        return out.masked_fill(~legal, -1e4)


def position_inputs(batch, select):
    """select：(B, T) 布林，選出要評估的手。回傳 planes, legal, target。"""
    pos, black, mask = batch["pos"], batch["black"], batch["mask"]
    board = board_history(pos, black, batch["removed"], mask)
    b, t = select.nonzero(as_tuple=True)
    sign = black[b, t].to(torch.int8) * 2 - 1
    rel = board[b, t] * sign[:, None]
    n = len(b)
    planes = torch.zeros(n, N_PLANES, N_POINTS, device=pos.device)
    planes[:, 0] = (rel == 1).float()
    planes[:, 1] = (rel == -1).float()
    rows = torch.arange(n, device=pos.device)
    for lag in (1, 2, 3):
        ok = t >= lag
        planes[rows[ok], 1 + lag, pos[b[ok], t[ok] - lag]] = 1.0
    planes[:, 5] = black[b, t].float()[:, None]
    planes[:, 6] = (t.float() / 300.0).clamp(max=1.0)[:, None]
    return planes.view(n, N_PLANES, BOARD, BOARD), rel == 0, pos[b, t]


@torch.no_grad()
def move_quality_bins(net, planes, legal, target):
    """回傳 (N, 3) uint8：弱棋力下的機率、強棋力下的機率、強棋力下的名次，皆分桶，0 保留給未知。"""
    feat = net.features(planes)
    n = len(target)
    ones = torch.ones(n, dtype=torch.long, device=target.device)
    lp_weak = F.log_softmax(net.logits(feat, ones * WEAK_RANK, legal).float(), -1)
    logits_strong = net.logits(feat, ones * STRONG_RANK, legal).float()
    lp_strong = F.log_softmax(logits_strong, -1)
    idx = target[:, None]
    weak = lp_weak.gather(1, idx)[:, 0]
    strong = lp_strong.gather(1, idx)[:, 0]
    order = (logits_strong > logits_strong.gather(1, idx)).sum(1).float()
    bins = torch.stack([
        1 + (-weak * 2).long().clamp(0, 15),
        1 + (-strong * 2).long().clamp(0, 15),
        1 + (torch.log2(order + 1) * 2).long().clamp(0, 16),
    ], 1)
    return bins.to(torch.uint8)


def to_device(batch, device):
    return {k: torch.from_numpy(v).to(device, non_blocking=True) if isinstance(v, np.ndarray)
            else v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def rank_loglik(net, planes, legal, target, chunk=1024):
    """回傳 (N, 棋力數) float：每手棋在各棋力條件下被下出的對數機率。

    骨幹只算一次，10 個棋力共用；棋力條件只影響輸出層，所以多算 9 次輸出層的成本不到骨幹的一倍。
    """
    n_ranks = net.rank.num_embeddings
    ranks = torch.arange(n_ranks, device=planes.device)
    out = []
    for i in range(0, len(target), chunk):
        feat = net.features(planes[i:i + chunk])
        n = len(feat)
        h = feat[:, None] + net.rank(ranks)[None, :, :, None, None]
        logits = net.out(h.flatten(0, 1)).flatten(1).view(n, n_ranks, -1).float()
        logits = logits.masked_fill(~legal[i:i + chunk, None], -1e4)
        lp = F.log_softmax(logits, -1)
        out.append(lp.gather(2, target[i:i + chunk, None, None].expand(n, n_ranks, 1))[..., 0])
    return torch.cat(out)


# ---------------------------------------------------------------- 第二版：棋力條件深入後段
N_PLANES_V2 = 10
HISTORY_V2 = 6


def position_inputs_v2(batch, select):
    """與 position_inputs 相同，但保留最近 6 手：己子、對方子、前 1–6 手、輪誰下、手數。"""
    pos, black, mask = batch["pos"], batch["black"], batch["mask"]
    board = board_history(pos, black, batch["removed"], mask)
    b, t = select.nonzero(as_tuple=True)
    sign = black[b, t].to(torch.int8) * 2 - 1
    rel = board[b, t] * sign[:, None]
    n = len(b)
    planes = torch.zeros(n, N_PLANES_V2, N_POINTS, device=pos.device)
    planes[:, 0] = (rel == 1).float()
    planes[:, 1] = (rel == -1).float()
    rows = torch.arange(n, device=pos.device)
    for lag in range(1, HISTORY_V2 + 1):
        ok = t >= lag
        planes[rows[ok], 1 + lag, pos[b[ok], t[ok] - lag]] = 1.0
    planes[:, 8] = black[b, t].float()[:, None]
    planes[:, 9] = (t.float() / 300.0).clamp(max=1.0)[:, None]
    return planes.view(n, N_PLANES_V2, BOARD, BOARD), rel == 0, pos[b, t]


class RankBlock(nn.Module):
    """殘差塊，中間以棋力做 FiLM 調制（初始為恆等，訓練初期等同共用模型）。"""

    def __init__(self, f, n_ranks):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(f, f, 3, padding=1, bias=False), nn.BatchNorm2d(f))
        self.conv2 = nn.Sequential(nn.Conv2d(f, f, 3, padding=1, bias=False), nn.BatchNorm2d(f))
        self.film = nn.Embedding(n_ranks, 2 * f)
        nn.init.zeros_(self.film.weight)

    def forward(self, x, rank):
        gamma, beta = self.film(rank)[..., None, None].chunk(2, 1)
        h = F.gelu(self.conv1(x) * (1 + gamma) + beta)
        return F.gelu(x + self.conv2(h))


class PolicyNetV2(nn.Module):
    def __init__(self, filters=96, blocks=10, rank_blocks=3, n_ranks=10):
        super().__init__()
        self.n_ranks = n_ranks
        self.stem = nn.Conv2d(N_PLANES_V2, filters, 3, padding=1)
        self.coord = nn.Parameter(torch.zeros(1, filters, BOARD, BOARD))
        self.shared = nn.Sequential(*[ResBlock(filters) for _ in range(blocks - rank_blocks)])
        self.ranked = nn.ModuleList(RankBlock(filters, n_ranks) for _ in range(rank_blocks))
        self.out = nn.Sequential(nn.Conv2d(filters, filters, 1), nn.GELU(), nn.Conv2d(filters, 1, 1))

    def features(self, x):
        return self.shared(self.stem(x) + self.coord)

    def logits(self, feat, rank, legal):
        h = feat
        for blk in self.ranked:
            h = blk(h, rank)
        return self.out(h).flatten(1).masked_fill(~legal, -1e4)


@torch.no_grad()
def rank_loglik_v2(net, planes, legal, target, chunk=1024):
    """PolicyNetV2 版的 rank_loglik：共用段只算一次，棋力段對 10 個棋力各算一次。"""
    out = []
    for i in range(0, len(target), chunk):
        feat = net.features(planes[i:i + chunk])
        n = len(feat)
        lps = []
        for r in range(net.n_ranks):
            rank = torch.full((n,), r, dtype=torch.long, device=feat.device)
            lp = F.log_softmax(net.logits(feat, rank, legal[i:i + chunk]).float(), -1)
            lps.append(lp.gather(1, target[i:i + chunk, None])[:, 0])
        out.append(torch.stack(lps, 1))
    return torch.cat(out)
