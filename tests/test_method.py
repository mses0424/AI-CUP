"""方法層級的檢查：規則回放、盤面重建、D4、資料隔離與取樣。

    python tests/test_method.py
"""
import os
import sys

import numpy as np
import torch
from sgfmill import boards

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gostyle.data import EpisodicDataset, collate_games
from gostyle.model import GoStyleEncoder, ModelConfig, board_history, d4_table, episode_loss
from gostyle.store import load_store
from gostyle.tasks import assign_folds, build_tasks


def board_from_sgfmill(pos, color, upto):
    b = boards.Board(19)
    for p, c in zip(pos[:upto], color[:upto]):
        b.play(int(p) // 19, int(p) % 19, "w" if c else "b")
    out = np.zeros(361, np.int8)
    for (col, (row, x)) in b.list_occupied_points():
        out[row * 19 + x] = 1 if col == "b" else -1
    return out


def test_board_matches_sgfmill(store, n=400):
    rng = np.random.default_rng(0)
    idx = rng.choice(len(store), n, replace=False)
    batch = {k: torch.from_numpy(v) for k, v in collate_games(store, idx, 500).items()}
    hist = board_history(batch["pos"], batch["black"], batch["removed"], batch["mask"]).numpy()
    bad = checked = 0
    for i, g in enumerate(idx):
        s, e = store.offsets[g], store.offsets[g + 1]
        for t in rng.integers(1, e - s, 6):
            checked += 1
            bad += not np.array_equal(hist[i, t], board_from_sgfmill(store.pos[s:e], store.color[s:e], t))
    print(f"盤面重建 vs sgfmill：{checked} 個盤面，不一致 {bad}")
    assert bad == 0


def test_d4():
    lut = d4_table().numpy()
    assert all(sorted(lut[g].tolist()) == list(range(361)) for g in range(8))
    assert len({tuple(row) for row in lut.tolist()}) == 8
    print("D4：8 個變換皆為相異排列")


def test_patch_center_empty(store):
    """落子前的落點必須是空的，否則 patch 看到了未來。"""
    model = GoStyleEncoder(ModelConfig())
    idx = np.arange(0, 300)
    batch = {k: torch.from_numpy(v) for k, v in collate_games(store, idx, 240).items()}
    planes = model._patches(batch["pos"], batch["black"], batch["removed"], batch["mask"])
    c = model.cfg.patch // 2
    stones = planes[:, :2, c, c].sum().item()
    print(f"落點中心已有棋子的比例：{stones / len(planes):.5f}（只有被提後再下才可能是 0 以外的資料異常）")
    assert stones == 0


def test_folds_and_isolation(store):
    folds = assign_folds(store)
    sets = [set(f) for f in folds]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    t = build_tasks(store, 0)
    black = store.target_color[t["gallery"].ravel()] == 0
    assert black.all()
    assert all((store.player[q] == t["players"][a]).all() for q, a in zip(t["questions"], t["answers"]))
    assert not set(t["gallery"].ravel().tolist()) & set(np.concatenate(t["questions"]).tolist())

    usable = ~np.isin(store.player, t["players"])
    names, labels = np.unique(store.player[usable], return_inverse=True)
    full = np.full(len(store), -1, np.int64)
    full[usable] = labels
    ds = EpisodicDataset(store, usable, full, len(names), 8, 8, 240)
    seen = np.concatenate(ds.black_games + ds.white_games)
    assert not np.isin(store.player[seen], t["players"]).any()
    print(f"資料隔離：驗證玩家 {len(t['players'])} 人完全不在 {len(ds.weights)} 位訓練玩家中")

    # 增強不能洩漏玩家身分：不可出現「同玩家相同、跨玩家不同」的欄位
    for batch in [next(iter(ds)) for _ in range(5)]:
        assert batch["d4"].unique().numel() == 1
        skip = batch["skip"].view(8, 8)
        assert (skip == skip[:, :1]).float().mean() < 0.9
    print("取樣：D4 為整批相同、遮蔽長度每盤獨立，增強不洩漏玩家身分")


def test_loss_is_chance_when_random():
    z = torch.nn.functional.normalize(torch.randn(320, 512), dim=-1)
    loss = episode_loss(z, 40, 8, torch.tensor(np.log(20.0))).item()
    print(f"隨機向量的原型損失 {loss:.3f}（理論約 ln40={np.log(40):.3f}）")
    assert 3.0 < loss < 5.0


def test_embeddings_not_collapsed(store):
    cfg = ModelConfig(d_model=64, n_layers=1, n_heads=4, emb_dim=64)
    model = GoStyleEncoder(cfg)
    idx = np.arange(0, len(store), len(store) // 64)[:64]
    batch = {k: torch.from_numpy(v) for k, v in collate_games(store, idx, cfg.max_len).items()}
    batch["d4"] = torch.zeros(len(idx), dtype=torch.long)
    model.neck.momentum = None  # 累積平均，一次前向就讓 running stats 等於批次統計
    model(batch)
    z = model.eval()(batch)
    cos = (z @ z.T)[~torch.eye(len(z), dtype=bool)].mean().item()
    print(f"棋局向量兩兩 cosine 平均 {cos:.3f}（接近 1 代表塌縮）")
    assert abs(cos) < 0.5


if __name__ == "__main__":
    train = load_store(os.path.join("data", "processed", "train"))
    test_board_matches_sgfmill(train)
    test_d4()
    test_patch_center_empty(train)
    test_folds_and_isolation(train)
    test_loss_is_chance_when_random()
    test_embeddings_not_collapsed(train)
    print("全部通過")
