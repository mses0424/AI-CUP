"""測試集釋出後第一件事：檢查正式資料與訓練集是否同分布，並找出可用的連結。

本機驗證的高分幾乎全部來自開局，只要正式資料處理方式不同就會失效，所以要先看這裡的結果。
    python pipeline/inspect_test_data.py
"""
import os as _os, sys as _sys  # 讓 pipeline/ 內的程式能 import 專案根目錄的 gostyle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import os

import numpy as np

from gostyle.store import canonical_players, load_store


def opening_entropy(store, idx):
    first = store.pos[store.offsets[idx]]
    _, n = np.unique(first, return_counts=True)
    p = n / n.sum()
    return float(-(p * np.log(p)).sum())


def describe(name, store):
    black = np.flatnonzero(store.target_color == 0)
    first = store.pos[store.offsets[black]]
    vals, n = np.unique(first, return_counts=True)
    top = np.argsort(-n)[:5]
    coords = ["abcdefghijklmnopqrs"[v % 19] + "abcdefghijklmnopqrs"[v // 19] for v in vals[top]]
    print(f"[{name}] 盤數 {len(store)}，手數中位 {np.median(store.lengths()):.0f}，"
          f"最短 {store.lengths().min()}，第一手熵 {opening_entropy(store, black):.3f}（訓練集約 1.67）")
    print("  第一手前 5：", [(c, round(k / len(black), 3)) for c, k in zip(coords, n[top])])


def game_keys(store, n_moves=60):
    """用前 n 手做棋局指紋，找跨檔重複。"""
    keys = []
    for g in range(len(store)):
        s = store.offsets[g]
        keys.append(store.pos[s:min(s + n_moves, store.offsets[g + 1])].tobytes())
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    args = ap.parse_args()
    train = load_store(os.path.join(args.processed, "train"))
    describe("train", train)
    train_players = set(np.unique(train.player).tolist())
    train_keys = None
    seen_cand = {}
    for split in ("public", "private"):
        cand_path = os.path.join(args.processed, f"cand_{split}")
        test_path = os.path.join(args.processed, f"test_{split}")
        if not os.path.exists(cand_path) or not os.path.exists(test_path):
            print(f"{split} 尚未處理，略過")
            continue
        cand = load_store(cand_path)
        test = load_store(test_path)
        describe(f"cand_{split}", cand)
        describe(f"test_{split}", test)

        ids = np.unique(cand.player)
        same = sum(p in train_players for p in canonical_players(ids).tolist())
        print(f"  候選 {len(ids)} 人，去前綴後與訓練集同代號：{same} 人")
        seen_cand[split] = set(canonical_players(ids).tolist())

        per_player = [opening_entropy(cand, np.flatnonzero(cand.player == p)) for p in ids[:100]]
        print(f"  候選玩家內第一手熵 {np.mean(per_player):.3f}（訓練集約 0.44；若接近全體熵代表方向被打亂）")

        if train_keys is None:
            train_keys = {}
            for g, k in enumerate(game_keys(train)):
                train_keys.setdefault(k, g)
        hit = [train_keys[k] for k in game_keys(cand) if k in train_keys]
        print(f"  候選棋局與訓練集重複 {len(hit)} 盤，涉及 {len(set(train.player[hit]))} 位訓練玩家")
        q_hit = sum(k in train_keys for k in game_keys(test))
        print(f"  查詢棋局與訓練集重複 {q_hit} 盤")
        cand_keys = set(game_keys(cand))
        print(f"  查詢棋局與候選庫重複 {sum(k in cand_keys for k in game_keys(test))} 盤")

    if len(seen_cand) == 2:
        print(f"Public / Private 候選重疊 {len(seen_cand['public'] & seen_cand['private'])} 人")


if __name__ == "__main__":
    main()
