"""報告圖 1–6（在專案根目錄、先跑 report/analysis.py 後執行：python report/make_figs.py）。"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": ["Noto Sans CJK JP"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": False, "savefig.dpi": 200})
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GRID = "#e6e6e6"; TXT = "#191919"; TXT2 = "#666666"
A = json.load(open("report/analysis.json"))
SRC = [("ret", "檢索"), ("mean", "神經 mean"), ("kde", "神經 kde"), ("pp", "棋力似然 pp"), ("fused", "融合")]

def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)

# 圖1 系統流程
fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
def box(x, y, w, h, t, fc="#eef4fc", ec=BLUE, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=TXT)
def arrow(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.1))
box(1, 20, 14, 10, "查詢棋局\n（1–5 盤）", "#f5f5f5", "#999999")
box(1, 4, 14, 10, "候選棋局\n（每人 10 盤）", "#f5f5f5", "#999999")
box(25, 36, 25, 11, "檢索分支 ret\n9 組稀疏特徵 + Dirichlet 語言模型", fs=8)
box(25, 20, 25, 12, "風格編碼器（候選池微調）\nTransformer 6 層 + BNNeck\n→ mean、kde", fs=8)
box(25, 3, 25, 12, "棋力條件落子骨幹（凍結）\n+ 玩家偏好頭\n→ 棋力似然 pp", fs=8)
box(58, 18, 17, 16, "逐題標準化\n加權融合\n(0.5 / 3 / 1 / 1.5)", "#fff1e9", ORANGE)
box(82, 18, 16, 16, "CSLS 修正\n→ Top-5", "#fff1e9", ORANGE)
ax.plot([15.5, 19.5], [25, 25], color="#666666", lw=1.1); ax.plot([15.5, 19.5], [9, 9], color="#666666", lw=1.1)
ax.plot([19.5, 19.5], [9, 41.5], color="#666666", lw=1.1)
for y in (41.5, 26, 9):
    arrow(19.5, y, 24.3, y)
    arrow(50.7, y, 57.5, 26)
arrow(75.5, 26, 81.5, 26)
ax.text(37, 49.3, "分數來源（每題 × 每位候選）", ha="center", fontsize=8.5, color=TXT2)
fig.tight_layout(); fig.savefig("report/figures/fig1_pipeline.png"); plt.close(fig)

# 圖2 自我驗證消融
steps = ["基底編碼器\n+ 檢索", "+ 候選池微調", "+ 調整融合權重\n與 CSLS", "+ 棋力似然 pp"]
pub = [0.514, 0.541, 0.5625, 0.5674]; pri = [0.527, 0.544, 0.5686, 0.5788]
fig, ax = plt.subplots(figsize=(6.6, 3.2)); x = np.arange(4); w = 0.36
lab_pub = ["0.514", "0.541", "0.5625", "0.5674"]; lab_pri = ["0.527", "0.544", "0.5686", "0.5788"]
for v, labs, c, lab, dy in ((pub, lab_pub, BLUE, "Public 池（public2）", -0.0055), (pri, lab_pri, ORANGE, "Private 池（private2）", 0.0035)):
    ax.plot(x, v, "-o", color=c, lw=2, ms=8, mec="white", mew=1.5, label=lab)
    for xi, vi, t in zip(x, v, labs): ax.text(xi, vi + dy, t, ha="center", va="center", fontsize=8, color=TXT)
ax.set_xticks(x, steps); ax.set_xlim(-0.4, 3.4); ax.set_ylim(0.50, 0.59); ax.set_ylabel("自我驗證分數（縱軸不從 0 開始）"); ygrid(ax)
ax.legend(frameon=False, loc="upper left", fontsize=8.5)
fig.tight_layout(); fig.savefig("report/figures/fig2_ablation.png"); plt.close(fig)

# 圖3 各來源 × 查詢盤數（兩池平均）
fig, ax = plt.subplots(figsize=(6.6, 3.0)); x = np.arange(len(SRC))
one = [np.mean([A[p][k]["1"] for p in ("public2", "private2")]) for k, _ in SRC]
two = [np.mean([A[p][k]["2"] for p in ("public2", "private2")]) for k, _ in SRC]
for off, v, c, lab in ((-w / 2 - 0.01, one, BLUE, "查詢 1 盤"), (w / 2 + 0.01, two, ORANGE, "查詢 2 盤")):
    ax.bar(x + off, v, w, color=c, label=lab, edgecolor="white", linewidth=1)
    for xi, vi in zip(x + off, v): ax.text(xi, vi + 0.008, f"{vi:.2f}", ha="center", va="bottom", fontsize=8, color=TXT)
ax.set_xticks(x, [n for _, n in SRC]); ax.set_ylim(0, 0.78); ax.set_ylabel("自我驗證分數"); ygrid(ax)
ax.legend(frameon=False, loc="upper left", fontsize=8.5)
fig.tight_layout(); fig.savefig("report/figures/fig3_sources.png"); plt.close(fig)

# 圖4 正確答案名次的累積分布（public2）
fig, ax = plt.subplots(figsize=(6.6, 3.0)); ks = np.arange(1, 601)
for (k, n), c in zip(SRC, (YELLOW, BLUE, AQUA, MAGENTA, ORANGE)):
    r = np.array(A["public2"][k]["ranks"]); y = [(r <= kk).mean() for kk in ks]
    ax.plot(ks, y, color=c, lw=2.4 if k == "fused" else 1.6, label=n)
ax.set_xscale("log"); ax.set_xlim(1, 600); ax.set_ylim(0, 1.0)
for v in (1, 5, 20): ax.axvline(v, color=GRID, lw=0.8, zorder=0)
ax.set_xticks([1, 5, 20, 100, 600], ["1", "5", "20", "100", "600"])
ax.set_xlabel("正確候選的名次 ≤ k"); ax.set_ylabel("題目比例"); ygrid(ax)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig("report/figures/fig4_rank_cdf.png"); plt.close(fig)

# 圖5 上傳歷程
ver = ["只用基底編碼器", "候選池微調（8 盤）", "候選池微調（全 10 盤）", "U1（加權 30 倍、4 萬步）", "U1 + pp", "U1 兩種子 + pp", "U1 + 查詢組訓練 + pp", "U1 + 大型編碼器 + pp（最終）"]
val = [0.75, 0.84, 0.8489, 0.8502, 0.855, 0.857, 0.8547374, 0.8543667]
fig, ax = plt.subplots(figsize=(6.6, 3.4)); y = np.arange(len(ver))[::-1]
cols = [BLUE] * (len(ver) - 1) + [ORANGE]
for yi, v, c in zip(y, val, cols):
    ax.hlines(yi, 0.74, v, color=GRID, lw=1.2)
    ax.plot(v, yi, "o", ms=8, color=c, mec="white", mew=1.5)
    ax.text(v + 0.003, yi, f"{v:.4f}" if v > 0.8 else f"{v:.2f}", va="center", fontsize=8, color=TXT)
ax.set_yticks(y, ver, fontsize=8.5); ax.set_xlim(0.74, 0.875); ax.set_xlabel("Public 分數（原測試集與新增測試集平均；橫軸不從 0 開始）")
ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("report/figures/fig6_uploads.png"); plt.close(fig)

# 圖6 成功與失敗例（public2 自我驗證題）
ex = [(113, "成功例 1：2 盤，檢索失效、中盤風格認出"), (14, "成功例 2：1 盤，神經分支失準、開局手順認出"),
      (49, "部分失分：2 盤，神經第 1、融合第 2"), (92, "失敗例：1 盤，所有來源都在 100 名外")]
fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.9), sharex=True)
for ax, (qi, title) in zip(axs.ravel(), ex):
    for j, ((k, n), c) in enumerate(zip(SRC, (YELLOW, BLUE, AQUA, MAGENTA, ORANGE))):
        r = A["public2"][k]["ranks"][qi]; yy = len(SRC) - 1 - j
        ax.hlines(yy, 1, r, color=GRID, lw=1.2); ax.plot(r, yy, "o", ms=8, color=c, mec="white", mew=1.5)
        ax.text(r * 1.35 if r < 200 else r / 1.35, yy, str(r), va="center", ha="left" if r < 200 else "right", fontsize=7.5, color=TXT)
    ax.set_yticks(range(len(SRC)), [n for _, n in SRC][::-1], fontsize=7.5)
    ax.set_xscale("log"); ax.set_xlim(0.8, 700); ax.set_title(title, fontsize=8.5, color=TXT, loc="left")
    ax.axvline(5, color="#bbbbbb", lw=0.8, ls="--")
for ax in axs[1]: ax.set_xticks([1, 5, 20, 100, 600], ["1", "5", "20", "100", "600"]); ax.set_xlabel("正確候選的名次（越左越好；虛線 = 第 5 名）", fontsize=8)
fig.tight_layout(); fig.savefig("report/figures/fig5_examples.png"); plt.close(fig)
print("ok")
