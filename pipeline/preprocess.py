"""把官方 CSV 轉成 GameStore。尚未釋出的檔案（測試集 11/04 才發布）會自動略過。

    python pipeline/preprocess.py --raw data/raw --out data/processed
"""
import os as _os, sys as _sys  # 讓 pipeline/ 內的程式能 import 專案根目錄的 gostyle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import glob
import json
import os
import re
import time
from collections import Counter

import numpy as np
import pandas as pd

from gostyle.store import RANK_TO_ID, build_store, save_store

PUBLIC_PRIVATE = ("public", "private")


def find(raw, name):
    hits = [p for p in glob.glob(os.path.join(raw, "**", name), recursive=True)
            if not os.path.basename(p).startswith("._")]
    return sorted(hits)


def report_root(name, sgfs):
    """官方 QA 說根節點含 CA/HD/RE，但目前訓練集只有 SZ，正式資料若不同要立刻知道。"""
    props = Counter()
    for sgf in sgfs[:20000]:
        props.update(re.findall(r"([A-Z]{2})\[", sgf.split(";B[", 1)[0]))
    print(f"  {name} 根節點屬性（前 20000 盤）：{dict(props)}")


def do_train(raw, out):
    files = find(raw, "train_*.csv")
    if not files:
        print("找不到 train_*.csv")
        return
    df = pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True)
    store = build_store(df.sgf_content, df.player_id, df["rank"].map(RANK_TO_ID),
                        (df.color == "W").astype(int))
    report_root("train", df.sgf_content.tolist())
    save_store(store, os.path.join(out, "train"))
    print(f"train: {len(store)} 盤, {len(store.pos)} 手")


def do_candidates(raw, out, split, ver=""):
    files = find(raw, f"player_identification_candidates{ver}_{split}.csv")
    if not files:
        print(f"尚無 candidates_{split}，略過")
        return
    df = pd.read_csv(files[0], dtype=str)
    store = build_store(df.sgf_content, df.player_id, [-1] * len(df), (df.color == "W").astype(int))
    report_root(f"cand_{split}{ver}", df.sgf_content.tolist())
    save_store(store, os.path.join(out, f"cand_{split}{ver}"))
    print(f"cand_{split}{ver}: {len(store)} 盤, {df.player_id.nunique()} 人，執白 {(df.color == 'W').mean():.3f}")


def do_test(raw, out, split, ver=""):
    files = find(raw, f"player_identification_test{ver}_{split}.csv")
    if not files:
        print(f"尚無 test_{split}，略過")
        return
    df = pd.read_csv(files[0], dtype=str)
    sgfs, qids, colors = [], [], []
    for row in df.itertuples(index=False):
        row = row._asdict()
        n = int(row["num_games"])
        games = [row[f"sgf_{i}"] for i in range(1, n + 1)]
        if any(not isinstance(g, str) for g in games):
            raise ValueError(f"{row['question_id']}: num_games={n} 但棋譜欄位有空值")
        sgfs += games
        qids += [row["question_id"]] * n
        colors += [int(row[f"color_{i}"] == "W") for i in range(1, n + 1)]
    report_root(f"test_{split}{ver}", sgfs)
    store = build_store(sgfs, qids, [-1] * len(sgfs), colors)
    path = os.path.join(out, f"test_{split}{ver}")
    save_store(store, path)
    with open(os.path.join(path, "questions.json"), "w") as f:
        json.dump(list(df.question_id), f)
    print(f"test_{split}{ver}: {len(df)} 題, {len(store)} 盤，執白 {np.mean(colors):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--only", choices=["train", "candidates", "test"], default=None)
    ap.add_argument("--ver", default="", help="2 = 11/11 新增測試集（candidates2／test2），輸出 cand_<split>2、test_<split>2")
    args = ap.parse_args()
    t0 = time.time()
    if args.only in (None, "train"):
        do_train(args.raw, args.out)
    for split in PUBLIC_PRIVATE:
        if args.only in (None, "candidates"):
            do_candidates(args.raw, args.out, split, args.ver)
        if args.only in (None, "test"):
            do_test(args.raw, args.out, split, args.ver)
    print(f"完成，{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
