"""棋力預測共用：等級、計分、依計分規則做決策、模擬題目。"""
import json
import os

import numpy as np

from .tasks import build_tasks

LEVELS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]  # 由弱到強，相鄰一級得 e^-1
N_LEVELS = len(LEVELS)
NEIGHBOR = float(np.exp(-1.0))
QUESTION_SIZES = np.array([5, 10, 15, 20])  # 正式題實測：只有這四種，各 100 題


def rank_score(pred, truth):
    """官方計分：完全正確 1、相鄰一級 e^-1、其餘 0。回傳每題分數。"""
    d = np.abs(np.asarray(pred) - np.asarray(truth))
    return np.where(d == 0, 1.0, np.where(d == 1, NEIGHBOR, 0.0))


def expected_score_decision(prob):
    """選期望得分最高的等級，而非機率最高的等級。

    猜 r 的期望分數是 p(r) + e^-1 * (p(r-1) + p(r+1))；兩端只有一個鄰居，
    所以分布偏寬時傾向猜中間，正好對應「不確定時押相鄰兩級都有分的位置」。
    """
    prob = np.asarray(prob, float)
    gain = prob.copy()
    gain[:, 1:] += NEIGHBOR * prob[:, :-1]
    gain[:, :-1] += NEIGHBOR * prob[:, 1:]
    return gain.argmax(1)


def validation_players(store, fold=0):
    """驗證玩家沿用玩家辨識的 fold 0：落子模型與編碼器都沒看過這 400 人。"""
    return build_tasks(store, fold)["players"]


def make_questions(store, players, per_player, rng, sizes=QUESTION_SIZES, allowed=None):
    """每位玩家抽 per_player 題，規則照正式題：每題 5/10/15/20 局、同一題全部同一執色。

    allowed：只從這些棋局出題（例如排除正式題沒有的讓子棋，或只用算過 KataGo 特徵的棋局）。

    回傳 games（list of 索引陣列）、label（等級）、group（玩家編號，交叉驗證依此分組）。
    """
    order = np.argsort(store.player, kind="stable")
    sorted_players = store.player[order]
    games, label, group = [], [], []
    for gi, p in enumerate(players):
        a = np.searchsorted(sorted_players, p, "left")
        b = np.searchsorted(sorted_players, p, "right")
        mine = order[a:b]
        if allowed is not None:
            mine = mine[allowed[mine]]
        by_color = [mine[store.target_color[mine] == c] for c in (0, 1)]
        colors = [c for c in (0, 1) if len(by_color[c]) >= sizes.min()]
        if not colors:
            continue
        for _ in range(per_player):
            pool = by_color[colors[int(rng.integers(len(colors)))]]
            k = int(rng.choice(sizes[sizes <= len(pool)]))  # 只出正式題有的盤數
            games.append(rng.choice(pool, k, replace=False))
            label.append(int(store.rank[mine[0]]))
            group.append(gi)
    return games, np.array(label), np.array(group)


def balanced_weights(label):
    """讓每個等級的總權重相同。驗證玩家各級人數不一，否則先驗會偏向人多的等級。"""
    counts = np.bincount(label, minlength=N_LEVELS).astype(float)
    return (1.0 / counts[label]) * len(label) / N_LEVELS


def load_per_game(path, name):
    """讀 store 目錄下的逐盤附加陣列（hd.npy、ranklik.npy 等），不存在回傳 None。"""
    f = os.path.join(path, name)
    return np.load(f, mmap_mode="r") if os.path.exists(f) else None


def load_questions(path):
    with open(os.path.join(path, "questions.json")) as f:
        return json.load(f)
