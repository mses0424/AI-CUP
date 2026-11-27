"""實驗：新增測試集題型的神經分數算法（只用 CPU，讀存好的候選池自我驗證向量）。

候選每人 8 盤、查詢 1–2 盤（pool_selfcheck.py 的切分），比較：
    mean / kde：目前做法（kde 的 β 原本為候選 100 盤調的）
    同色原型：查詢執白就主要比候選的執白棋局
    CSLS：扣掉「跟誰都像」的候選（hubness），常見於少樣本檢索
    python experiments/exp_scoring_v2.py runs/emb_selfcheck_final.npy
"""
import os as _os, sys as _sys  # 讓 experiments/ 內的程式能 import gostyle 與 pipeline/ 的模組
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_ROOT, _os.path.join(_ROOT, "pipeline")]
import sys

import numpy as np

TOP5 = np.exp(-np.arange(5))


def score(s, answers):
    top5 = np.argsort(-s, 1)[:, :5]
    return float(((top5 == answers[:, None]) * TOP5).sum(1).mean())


def l2n(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def prep(gal, q):
    """與 gostyle.scoring.neural_scores 相同：減去全體平均後正規化。"""
    C, G, D = gal.shape
    center = gal.reshape(-1, D).mean(0, keepdims=True)
    return l2n(gal - center[None]), l2n(q - center), l2n((gal - center[None]).mean(1))


def per_question(x, sizes, how="mean"):
    cuts = np.cumsum([0] + list(sizes))
    return np.stack([x[a:b].mean(0) for a, b in zip(cuts[:-1], cuts[1:])])


def variants(gal, q, gal_col, q_col, sizes):
    """回傳 {名稱: (題數, 候選數) 分數}；gal (C,G,D)、q (N,D) 為單一 d4。"""
    g, qn, proto = prep(gal, q)
    C, G, D = g.shape
    out = {}
    cuts = np.cumsum([0] + list(sizes))
    qmean = l2n(np.stack([qn[a:b].mean(0) for a, b in zip(cuts[:-1], cuts[1:])]))
    out["mean"] = qmean @ proto.T
    sim = np.einsum("nd,cgd->ncg", qn, g)                                   # (查詢盤, C, G)
    for beta in (8, 12, 16, 24):
        k = np.logaddexp.reduce(beta * sim, axis=2) - np.log(G)
        out[f"kde β={beta}"] = per_question(k, sizes)
    # 同色原型：候選的同色棋局平均（沒有同色棋局時退回全部），與全部原型加權
    same = np.zeros((len(qn), C))
    for c in (0, 1):
        m = (gal_col == c)[..., None]
        cnt = m.sum(1)
        pc = l2n(np.where(cnt > 0, (g * m).sum(1) / np.maximum(cnt, 1), g.mean(1)))
        rows = q_col == c
        same[rows] = qn[rows] @ pc.T
    allp = qn @ proto.T
    for a in (0.3, 0.5, 0.7):
        out[f"同色原型 α={a}"] = per_question(a * same + (1 - a) * allp, sizes)
    # CSLS：候選的 hub 程度 = 其原型對「所有查詢盤」的前 k 名平均相似度；查詢的 hub 程度同理
    for k in (10, 30):
        r_c = np.sort(allp, 0)[-k:].mean(0)                                  # (C,)
        out[f"mean CSLS k={k}"] = out["mean"] - r_c[None]
        out[f"mean CSLS k={k} 半"] = out["mean"] - 0.5 * r_c[None]
    return out


def main():
    data = np.load(sys.argv[1], allow_pickle=True).item()
    rows = {}
    for name, d in data.items():
        acc = {}
        for t in range(d["gal"].shape[0]):  # 各 d4 分別算，再平均標準化後的分數
            for k, v in variants(d["gal"][t], d["q"][t], d["gal_col"], d["q_col"], d["sizes"]).items():
                z = (v - v.mean(1, keepdims=True)) / (v.std(1, keepdims=True) + 1e-9)
                acc.setdefault(k, []).append(z)
        for k, v in acc.items():
            rows.setdefault(k, {})[name] = score(np.mean(v, 0), d["answers"])
        base = np.mean(acc["mean"], 0)
        for kk in ("kde β=8", "kde β=12", "kde β=24"):
            for w in (0.5, 1.0):
                rows.setdefault(f"mean + {w}×{kk}", {})[name] = score(base + w * np.mean(acc[kk], 0), d["answers"])
    names = list(data)
    print(f"{'算法':28s}" + "".join(f"{n:>16s}" for n in names) + f"{'平均':>10s}")
    for k, v in rows.items():
        print(f"{k:28s}" + "".join(f"{v[n]:16.4f}" for n in names) + f"{np.mean([v[n] for n in names]):10.4f}")


if __name__ == "__main__":
    main()
