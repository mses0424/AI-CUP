"""合併四份預測成官方上傳檔 submission_player.csv（1,600 列），並檢查所有會導致無效提交的條件。

11/11 起測試集分兩組：原測試集 pub_／priv_，新增測試集 pub2_／priv2_（preprocess.py --ver 2）。

    python pipeline/make_submission.py
"""
import os as _os, sys as _sys  # 讓 pipeline/ 內的程式能 import 專案根目錄的 gostyle
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import os

import numpy as np
import pandas as pd

from gostyle.store import load_store

TOP = [f"top_{i}" for i in range(1, 6)]
POOLS = (("public", "pub_"), ("private", "priv_"), ("public2", "pub2_"), ("private2", "priv2_"))


def check(df, pool, prefix):
    if len(df) != 400:
        raise ValueError(f"{prefix}：應有 400 題，實際 {len(df)}")
    if df.question_id.nunique() != len(df):
        raise ValueError(f"{prefix}：題號重複")
    if not df.question_id.str.startswith(prefix + "q_").all():
        raise ValueError(f"{prefix}：題號前綴不符")
    picks = df[TOP].to_numpy()
    if any(len(set(row)) != 5 for row in picks):
        raise ValueError(f"{prefix}：有題目的五個人選不相異")
    if not all(str(x).startswith(prefix + "p_") for x in picks.ravel()):
        raise ValueError(f"{prefix}：有人選的前綴與題號不一致")
    if not np.isin(picks, pool).all():
        raise ValueError(f"{prefix}：有人選不在該題的候選庫內")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--dir", default="submissions")
    args = ap.parse_args()
    parts = []
    for split, prefix in POOLS:
        df = pd.read_csv(os.path.join(args.dir, f"{split}.csv"), dtype=str)
        check(df, load_store(os.path.join(args.processed, f"cand_{split}"), mmap=True).player, prefix)
        parts.append(df)
    out = os.path.join(args.dir, "submission_player.csv")
    sub = pd.concat(parts, ignore_index=True)[["question_id"] + TOP]
    if len(sub) != 1600 or sub.question_id.nunique() != 1600:
        raise ValueError("合併後應有 1,600 個相異題號")
    sub.to_csv(out, index=False)
    print(f"已寫入 {out}（{len(sub)} 列），格式檢查通過")


if __name__ == "__main__":
    main()
