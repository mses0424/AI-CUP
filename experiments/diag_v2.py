"""診斷：新增測試集（候選 10 盤、查詢 1–5 盤、黑白混合）為何比本機模擬難。

    python experiments/diag_v2.py
比較訓練集（fold 0 驗證玩家）與 cand_*2／test_*2 的：手數、讓先比例、第一手方向習慣（玩家內熵）、
與訓練集重複的棋局。
"""
import os as _os, sys as _sys  # 讓 experiments/ 內的程式能 import gostyle 與 pipeline/ 的模組
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "pipeline")]
import numpy as np

from gostyle.store import load_store
from gostyle.tasks import assign_folds


def first_moves(store, idx, color):
    """該玩家每盤自己下的第一手（依執色）。"""
    out = []
    for g in idx:
        s, e = store.offsets[g], store.offsets[g + 1]
        col = store.color[s:e]
        own = np.flatnonzero(col == color[g])
        if len(own):
            out.append(int(store.pos[s + own[0]]))
    return np.array(out)


def entropy(x):
    _, n = np.unique(x, return_counts=True)
    p = n / n.sum()
    return float(-(p * np.log(p)).sum())


def describe(name, store, players, k=10):
    rng = np.random.default_rng(0)
    order = np.argsort(store.player, kind="stable")
    sp = store.player[order]
    within, allm = {0: [], 1: []}, {0: [], 1: []}
    for p in players:
        g = order[np.searchsorted(sp, p, "left"):np.searchsorted(sp, p, "right")]
        g = rng.permutation(g)[:k]
        for c in (0, 1):
            gc = g[store.target_color[g] == c]
            fm = first_moves(store, gc, store.target_color)
            allm[c] += fm.tolist()
            if len(fm) >= 3:
                within[c].append(entropy(fm) / np.log(len(fm)))  # 依盤數正規化，盤數不同仍可比
    L = store.lengths()
    print(f"[{name}] {len(players)} 人；手數中位 {np.median(L):.0f}（p10 {np.percentile(L, 10):.0f}）；"
          f"執白 {store.target_color.mean():.3f}")
    for c, cname in ((0, "執黑"), (1, "執白")):
        print(f"   {cname} 自己第一手：全體熵 {entropy(np.array(allm[c])):.3f}，"
              f"玩家內正規化熵 {np.mean(within[c]):.3f}（0=每盤同一手，1=完全隨機）")


def main():
    train = load_store("data/processed/train", mmap=True)
    fold0 = np.array(assign_folds(train, 3, 2026)[0])
    describe("訓練集 fold0 玩家（各取 10 盤）", train, fold0)
    for split in ("public2", "private2"):
        cand = load_store(f"data/processed/cand_{split}", mmap=True)
        describe(f"cand_{split}", cand, np.unique(cand.player))
    keys = {}
    for g in range(len(train)):
        s = train.offsets[g]
        keys.setdefault(train.pos[s:min(s + 60, train.offsets[g + 1])].tobytes(), g)
    for name in ("cand_public2", "cand_private2", "test_public2", "test_private2"):
        st = load_store(f"data/processed/{name}", mmap=True)
        hit = [keys[st.pos[st.offsets[g]:min(st.offsets[g] + 60, st.offsets[g + 1])].tobytes()]
               for g in range(len(st))
               if st.pos[st.offsets[g]:min(st.offsets[g] + 60, st.offsets[g + 1])].tobytes() in keys]
        print(f"{name}：前 60 手與訓練集相同 {len(hit)}/{len(st)} 盤，涉及訓練玩家 {len(set(train.player[hit]))} 人")


if __name__ == "__main__":
    main()
