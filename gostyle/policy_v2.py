"""棋力條件落子模型 PolicyNetV2（自 go_rank 專案複製，供玩家條件落子模型當凍結骨幹）。"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import board_history
from .policy import ResBlock
from .engine import BOARD, N_POINTS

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


