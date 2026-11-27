"""訓練用的 episodic 取樣器與批次組裝。"""
import numpy as np
import torch
from torch.utils.data import IterableDataset


def collate_games(store, idx, max_len, truncate_p=0.0, rng=None):
    """把一批棋局補齊成 (B, T) 陣列。"""
    lens = np.minimum(store.lengths()[idx], max_len)
    if truncate_p > 0:
        cut = rng.random(len(idx)) < truncate_p
        lens = np.where(cut, rng.integers(np.minimum(80, lens), lens + 1), lens)
    B, T = len(idx), int(lens.max())
    pos = np.zeros((B, T), np.int64)
    black = np.zeros((B, T), bool)
    removed = np.zeros((B, T), np.int64)
    libs = np.zeros((B, T), np.int64)
    caps = np.zeros((B, T), np.int64)
    flags = np.zeros((B, T), np.int64)
    mask = np.zeros((B, T), bool)
    pol = np.zeros((B, T, 3), np.int64)
    for i, (g, n) in enumerate(zip(idx, lens)):
        s = store.offsets[g]
        e = s + n
        pos[i, :n] = store.pos[s:e]
        black[i, :n] = store.color[s:e] == 0
        removed[i, :n] = store.removed[s:e]
        libs[i, :n] = store.libs[s:e]
        caps[i, :n] = store.caps[s:e]
        flags[i, :n] = store.flags[s:e]
        mask[i, :n] = True
        if store.pol is not None:
            pol[i, :n] = store.pol[s:e]
    target_black = store.target_color[idx] == 0
    return {
        "pos": pos, "black": black, "removed": removed, "libs": libs, "caps": caps,
        "flags": flags, "mask": mask, "is_self": black == target_black[:, None], "pol": pol,
    }


class EpisodicDataset(IterableDataset):
    """每批取 P 位玩家、每人 K 盤。

    - same_rank_p：整批來自同一棋力，逼模型學棋力以外的風格差異。
    - opening_drop_p：每盤獨立遮蔽前 20–60 手。實測開局幾乎決定檢索分數
      （去掉前 50 手後從 0.99 掉到 0.07），這裡逼模型學中盤以後的風格，與檢索分支互補。
    - batch_d4_p：整批套同一個 D4 變換，保留「同一玩家方向一致」的習慣。

    任何增強都不能「同玩家相同、不同玩家不同」：模型會直接辨認增強本身來區分批內玩家，
    訓練損失下降但對真實資料毫無幫助（曾因此讓驗證棋局的嵌入全部塌成同一點）。
    """

    def __init__(self, store, game_mask, labels, n_labels, P, K, max_len, black_p=0.8,
                 same_rank_p=0.5, batch_d4_p=0.5, opening_drop_p=0.5, truncate_p=0.3, min_games=8, weight_pow=0.5,
                 seed=0, low_min_labels=None, low_min=2):
        self.store, self.labels, self.n_labels = store, labels, n_labels
        self.P, self.K, self.max_len = P, K, max_len
        self.black_p, self.same_rank_p, self.batch_d4_p = black_p, same_rank_p, batch_d4_p
        self.opening_drop_p, self.truncate_p, self.seed = opening_drop_p, truncate_p, seed

        idx = np.flatnonzero(game_mask & (labels >= 0))
        order = idx[np.argsort(labels[idx], kind="stable")]
        cuts = np.flatnonzero(np.diff(labels[order])) + 1
        self.black_games, self.white_games, self.player_rank, self.player_label = [], [], [], []
        for games in np.split(order, cuts):
            need = low_min if low_min_labels is not None and labels[games[0]] in low_min_labels else min_games
            if len(games) < need:
                continue
            is_black = store.target_color[games] == 0
            self.black_games.append(games[is_black])
            self.white_games.append(games[~is_black])
            self.player_rank.append(store.rank[games[0]])
            self.player_label.append(labels[games[0]])
        self.player_rank = np.array(self.player_rank)
        self.player_label = np.array(self.player_label)
        n = np.array([len(b) + len(w) for b, w in zip(self.black_games, self.white_games)], float)
        self.weights = n ** weight_pow
        self.weights /= self.weights.sum()
        self.by_rank = [np.flatnonzero(self.player_rank == r) for r in range(10)]
        self.by_rank = [r for r in self.by_rank if len(r) >= P]

    neighbors = None  # (玩家數, M)：每位玩家最像的 M 位（train.py --hard-p 設定），用來組「難分辨」的批次
    hard_p = 0.0

    def _pick_players(self, rng):
        if self.neighbors is not None and rng.random() < self.hard_p:
            anchor = rng.choice(len(self.weights), p=self.weights)
            others = rng.choice(self.neighbors[anchor], self.P - 1, replace=False)
            return np.concatenate([[anchor], others])
        if self.by_rank and rng.random() < self.same_rank_p:
            pool = self.by_rank[rng.integers(len(self.by_rank))]
            w = self.weights[pool]
            return rng.choice(pool, self.P, replace=False, p=w / w.sum())
        return rng.choice(len(self.weights), self.P, replace=False, p=self.weights)

    def _pick_games(self, p, rng):
        black, white = self.black_games[p], self.white_games[p]
        if len(black) + len(white) < self.K:  # 查詢組只有 2–5 盤：可重複抽（每次截斷／跳開局的擴增不同）
            games = rng.choice(np.concatenate([black, white]), self.K, replace=True)
            rng.shuffle(games)
            return games
        n_black = min(rng.binomial(self.K, self.black_p), len(black))
        n_black = max(n_black, self.K - len(white))
        picks = []
        if n_black:
            picks.append(rng.choice(black, n_black, replace=False))
        if self.K > n_black:
            picks.append(rng.choice(white, self.K - n_black, replace=False))
        games = np.concatenate(picks)
        rng.shuffle(games)
        return games

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0, torch.initial_seed() % 2**31])
        while True:
            players = self._pick_players(rng)
            idx = np.concatenate([self._pick_games(p, rng) for p in players])
            batch = collate_games(self.store, idx, self.max_len, self.truncate_p, rng)
            n = len(idx)
            d4 = int(rng.integers(1, 8)) if rng.random() < self.batch_d4_p else 0
            skip = np.where(rng.random(n) < self.opening_drop_p, rng.integers(20, 61, n), 0)
            batch["skip"] = np.minimum(skip, batch["mask"].sum(1) - 20)
            batch["d4"] = np.full(n, d4)
            labels = self.player_label[players] if d4 == 0 else np.full(self.P, -1)
            batch["label"] = np.repeat(labels, self.K)
            batch["rank"] = np.repeat(self.player_rank[players], self.K).astype(np.int64)
            yield {k: torch.from_numpy(v) for k, v in batch.items()}
