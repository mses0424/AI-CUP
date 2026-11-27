"""計分：把棋局向量轉成 (題數, 候選數) 的分數矩陣，以及比賽指標與融合。"""
import json
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .data import collate_games
from .store import GameStore, load_store

TOP5_WEIGHTS = np.exp(-np.arange(5.0))


@dataclass
class Problem:
    """一組辨識題。正式題與本機模擬題都走同一條路徑。"""
    cand_store: GameStore
    cand_games: np.ndarray      # (候選數, 每人盤數)
    cand_ids: np.ndarray
    q_store: GameStore
    q_games: List[np.ndarray]
    q_ids: List[str]
    answers: Optional[np.ndarray] = None  # 模擬題才有


@torch.no_grad()
def embed_games(model, store, idx, d4=0, skip=0, batch_size=384, device="cuda"):
    """回傳與 idx 同順序的棋局向量。依長度排序以減少 padding。"""
    model.eval()
    idx = np.asarray(idx)
    order = np.argsort(store.lengths()[idx])
    out = torch.empty(len(idx), model.cfg.emb_dim)
    for i in range(0, len(idx), batch_size):
        chunk = order[i:i + batch_size]
        batch = collate_games(store, idx[chunk], model.cfg.max_len)
        batch = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in batch.items()}
        batch["d4"] = torch.full((len(chunk),), d4, device=device)
        if skip:
            batch["skip"] = torch.full((len(chunk),), skip, device=device)
        with torch.autocast("cuda", dtype=torch.float16):
            out[torch.from_numpy(chunk)] = model(batch).float().cpu()
    return out


def embed_problem(model, problem, d4=0, skip=0, device="cuda"):
    gal = embed_games(model, problem.cand_store, problem.cand_games.ravel(), d4, skip, device=device)
    gal = gal.view(*problem.cand_games.shape, -1)
    qmap = np.concatenate(problem.q_games)
    qemb = embed_games(model, problem.q_store, qmap, d4, skip, device=device)
    return gal, qemb


def neural_scores(gal, qemb, q_sizes, beta=24.0, device="cuda"):
    """回傳兩種分數，兩者互補：

    mean：查詢平均向量 vs 候選平均向量，穩定但把多種棋風平均掉。
    kde ：每盤查詢對候選 100 盤做核密度估計後累加對數似然，保留多峰分布。
    """
    C, G, D = gal.shape
    center = gal.reshape(-1, D).mean(0, keepdim=True)
    g = F.normalize((gal - center).reshape(-1, D), dim=-1).to(device)
    q = F.normalize(qemb - center, dim=-1).to(device)
    Q = len(q_sizes)
    slices = np.cumsum([0] + list(q_sizes))

    proto = F.normalize((gal - center).mean(1), dim=-1).to(device)
    mean = torch.empty(Q, C)
    kde = torch.empty(Q, C)
    log_g = np.log(G)
    for i in range(Q):
        qi = q[slices[i]:slices[i + 1]]
        mean[i] = (F.normalize(qi.mean(0), dim=-1) @ proto.T).cpu()
        sim = (qi @ g.T).view(len(qi), C, G)
        kde[i] = (torch.logsumexp(beta * sim, -1) - log_g).mean(0).cpu()
    return {"mean": mean.numpy(), "kde": kde.numpy()}


def head_scores(cos_by_game, q_sizes):
    """分類頭分數：每盤查詢對候選類別的 cosine，對同題取平均。"""
    slices = np.cumsum([0] + list(q_sizes))
    return np.stack([cos_by_game[a:b].mean(0) for a, b in zip(slices[:-1], slices[1:])])


def standardize(s):
    """每題獨立標準化，讓不同來源的分數能相加。"""
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)


def contest_score(scores, answers):
    top5 = np.argsort(-scores, axis=1)[:, :5]
    hit = top5 == np.asarray(answers)[:, None]
    per_q = (hit * TOP5_WEIGHTS).sum(1)
    return float(per_q.mean()), per_q


def problem_from_tasks(store, tasks):
    return Problem(store, tasks["gallery"], tasks["players"], store, tasks["questions"],
                   [f"sim_{i}" for i in range(len(tasks["questions"]))], tasks["answers"])


def problem_from_files(processed, split):
    """讀 preprocess.py 產出的正式候選庫與測試題。"""
    cand = load_store(os.path.join(processed, f"cand_{split}"))
    test = load_store(os.path.join(processed, f"test_{split}"))
    ids = np.unique(cand.player)
    gallery = np.stack([np.flatnonzero(cand.player == p) for p in ids])
    with open(os.path.join(processed, f"test_{split}", "questions.json")) as f:
        qids = json.load(f)
    return Problem(cand, gallery, ids, test, [np.flatnonzero(test.player == q) for q in qids], qids)


def report(scores, answers, q_sizes):
    total, per_q = contest_score(scores, answers)
    sizes = np.asarray(q_sizes)
    parts = {int(s): float(per_q[sizes == s].mean()) for s in np.unique(sizes)}
    return total, parts


def sinkhorn(scores, tau=8.0, iters=50):
    """假設 400 題與 400 位候選一一對應時，用雙隨機正規化做全域重排。

    分數需先 standardize。此假設官方未明說，只在 Public 分數證實後才使用。
    """
    log_k = scores * tau
    for _ in range(iters):
        log_k = log_k - np.logaddexp.reduce(log_k, axis=1, keepdims=True)
        log_k = log_k - np.logaddexp.reduce(log_k, axis=0, keepdims=True)
    return log_k
