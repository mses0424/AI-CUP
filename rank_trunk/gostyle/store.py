"""棋譜的緊湊儲存格式：每手 8 bytes，全部訓練集約 1.8 GB。"""
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .engine import parse_sgf_list, replay

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
RANK_TO_ID = {r: i for i, r in enumerate(RANKS)}
TOKEN_ARRAYS = ("pos", "color", "removed", "libs", "caps", "flags")


def canonical_players(ids):
    """去掉候選庫的 pub_p_ / priv_p_ 前綴，雜湊相同時才能與訓練集玩家對上。"""
    ids = np.asarray(ids, dtype=str)
    return np.char.replace(np.char.replace(ids, "pub_p_", ""), "priv_p_", "")


@dataclass
class GameStore:
    pos: np.ndarray
    color: np.ndarray
    removed: np.ndarray
    libs: np.ndarray
    caps: np.ndarray
    flags: np.ndarray
    offsets: np.ndarray
    player: np.ndarray        # 玩家代號（字串）；測試集為 question_id
    rank: np.ndarray          # 0-9，未知為 -1
    target_color: np.ndarray  # 目標玩家執色，0=黑 1=白
    pol: Optional[np.ndarray] = None  # (手數, 3) 落子品質特徵，見 policy_features.py；0=未計算

    def __len__(self):
        return len(self.offsets) - 1

    def lengths(self):
        return np.diff(self.offsets)


def build_store(sgfs, player, rank, target_color):
    pos, color, offsets = parse_sgf_list(list(sgfs))
    removed, libs, caps, flags = replay(pos, color, offsets)
    return GameStore(
        pos, color, removed, libs, caps, flags, offsets,
        np.asarray(player, dtype=str),
        np.asarray(rank, dtype=np.int8),
        np.asarray(target_color, dtype=np.int8),
    )


def save_store(store, path):
    os.makedirs(path, exist_ok=True)
    for name in TOKEN_ARRAYS + ("offsets", "player", "rank", "target_color"):
        np.save(os.path.join(path, name + ".npy"), getattr(store, name))


def load_store(path, mmap=False):
    mode = "r" if mmap else None
    get = lambda name: np.load(os.path.join(path, name + ".npy"), mmap_mode=mode)
    store = GameStore(*[get(n) for n in TOKEN_ARRAYS + ("offsets", "player", "rank", "target_color")])
    if os.path.exists(os.path.join(path, "policy.npy")):
        store.pol = get("policy")
    return store


def concat_stores(stores):
    if len(stores) == 1:
        return stores[0]
    arrays = [np.concatenate([getattr(s, n) for s in stores]) for n in TOKEN_ARRAYS]
    offsets = [np.zeros(1, np.int64)]
    base = 0
    for s in stores:
        offsets.append(s.offsets[1:] + base)
        base += s.offsets[-1]
    pols = [np.zeros((len(s.pos), 3), np.uint8) if s.pol is None else s.pol for s in stores]
    return GameStore(
        *arrays, np.concatenate(offsets),
        np.concatenate([s.player for s in stores]),
        np.concatenate([s.rank for s in stores]),
        np.concatenate([s.target_color for s in stores]),
        np.concatenate(pols),
    )
