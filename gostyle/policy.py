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
