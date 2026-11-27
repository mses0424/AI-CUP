"""玩家條件落子模型：在凍結的棋力條件落子模型（PolicyNetV2，go_rank 的 v4big）上加一層「個人偏好」。

候選 c 在某盤面下每個點的分數 = 骨幹在其棋力 r_c 下的 logits + H(盤面) · e_c，
H 是骨幹共用特徵經 1x1 卷積得到的每點 k 維向量，e_c 是該玩家的 k 維偏好向量。
辨識時對查詢棋局的每手己方棋算 log p_c(實際落點)，加總 → 「這些手像是 c 下的」的程度。
骨幹只算一次，600 位候選只差在最後的 H · e_c，所以全部候選一起算得動。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import collate_games
from .policy import to_device
from .policy_v2 import PolicyNetV2, position_inputs_v2


def load_trunk(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = PolicyNetV2(ck["filters"], ck["blocks"], ck["rank_blocks"])
    net.load_state_dict(ck["model"])
    return net.to(device).eval().requires_grad_(False)


class PlayerHead(nn.Module):
    def __init__(self, filters, k):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(filters, filters, 1), nn.GELU(), nn.Conv2d(filters, k, 1))

    def forward(self, feat):
        return self.proj(feat).flatten(2)  # (N, k, 361)


def positions(store, games, max_len=240, per_game=None, rng=None, device="cuda"):
    """回傳己方每手的 planes、legal、target 與所屬盤序號（games 內的索引）。per_game：每盤最多取幾手（隨機）。"""
    batch = to_device(collate_games(store, np.asarray(games), max_len), device)
    select = batch["mask"] & batch["is_self"]
    if per_game is not None:
        score = torch.rand(select.shape, device=device, generator=None) if rng is None else \
            torch.from_numpy(rng.random(select.shape)).to(device)
        score = score.masked_fill(~select, 2.0)
        kth = score.sort(1).values[:, min(per_game, select.shape[1]) - 1:min(per_game, select.shape[1])]
        select = select & (score <= kth)
    b, _ = select.nonzero(as_tuple=True)
    planes, legal, target = position_inputs_v2(batch, select)
    return planes, legal, target, b


@torch.no_grad()
def trunk_pass(net, planes, legal, ranks=None):
    """回傳共用特徵 feat 與 logits：ranks 為 (N,) 時回傳該棋力的 logits (N, 361)；None 時回傳全部 10 個棋力 (N, 10, 361)。"""
    with torch.autocast("cuda", dtype=torch.float16):
        feat = net.features(planes)
        if ranks is not None:
            return feat, net.logits(feat, ranks, legal).float()
        out = []
        for r in range(net.n_ranks):
            rk = torch.full((len(feat),), r, dtype=torch.long, device=feat.device)
            out.append(net.logits(feat, rk, legal).float())
    return feat, torch.stack(out, 1)
