"""寫出「候選池自我驗證」用的訓練部分：每位候選 8 盤（與 pool_selfcheck.py 同一切分），格式同 predict.py 的偽標籤檔。

留出的 2 盤不會進訓練，pool_selfcheck.py 再用它們當查詢，量候選池微調的效果。
    python pipeline/make_pool_split.py --store cand_public2 --out runs/poolsplit_public2.json
    python pipeline/make_pool_split.py --store cand_public2 --all --out runs/pool_public2_all.json   # 正式用：10 盤全給
"""
import os as _os, sys as _sys  # 讓 pipeline/ 內的程式能 import 專案根目錄的 gostyle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import json

import numpy as np

from gostyle.store import load_store
from pool_selfcheck import pool_problem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    st = load_store(f"data/processed/{args.store}", mmap=True)
    players = np.unique(st.player)
    if args.all:
        games = np.arange(len(st))
    else:
        games = pool_problem(st, players).cand_games.ravel()
    with open(args.out, "w") as f:
        json.dump({"store": args.store, "games": games.tolist(), "players": st.player[games].tolist()}, f)
    print(f"{args.store}：{len(games)} 盤、{len(set(st.player[games]))} 人 → {args.out}")


if __name__ == "__main__":
    main()
