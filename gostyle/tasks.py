"""本機驗證：從訓練集切出與正式賽同規格的題目。

每個 fold 取 400 位訓練時完全看不到的玩家（僅黑棋），每人 100 盤當候選庫、
另 20 盤當查詢，5/10/15/20 盤各 100 題。
"""
import numpy as np

N_CAND = 400
N_GALLERY = 100
N_QUERY = 20
QUERY_SIZES = (5, 10, 15, 20)


def eligible_players(store):
    black = store.target_color == 0
    players, counts = np.unique(store.player[black], return_counts=True)
    return players[counts >= N_GALLERY + N_QUERY]


def assign_folds(store, n_folds=3, seed=2026):
    """依棋力分層，把合格玩家分到互斥的 fold。"""
    rng = np.random.default_rng(seed)
    elig = set(eligible_players(store).tolist())
    uniq, first = np.unique(store.player, return_index=True)
    folds = [[] for _ in range(n_folds)]
    k = 0
    for r in np.unique(store.rank):
        members = [p for p in uniq[store.rank[first] == r] if p in elig]
        rng.shuffle(members)
        for p in members:
            folds[k % n_folds].append(p)
            k += 1
    return folds


def build_tasks(store, fold, n_folds=3, seed=2026):
    folds = assign_folds(store, n_folds, seed)
    rng = np.random.default_rng(seed + 1 + fold)
    players = np.array(folds[fold])
    if len(players) < N_CAND:
        raise ValueError(f"fold {fold} 只有 {len(players)} 位合格玩家")
    players = players[rng.permutation(len(players))[:N_CAND]]

    black = np.flatnonzero(store.target_color == 0)
    order = np.argsort(store.player[black], kind="stable")
    sorted_players = store.player[black][order]
    gallery = np.empty((N_CAND, N_GALLERY), np.int64)
    query_pool = np.empty((N_CAND, N_QUERY), np.int64)
    for i, p in enumerate(players):
        a = np.searchsorted(sorted_players, p, "left")
        b = np.searchsorted(sorted_players, p, "right")
        games = rng.permutation(black[order[a:b]])
        gallery[i] = games[:N_GALLERY]
        query_pool[i] = games[N_GALLERY:N_GALLERY + N_QUERY]

    sizes = np.repeat(QUERY_SIZES, N_CAND // len(QUERY_SIZES))
    answers = rng.permutation(N_CAND)
    questions = [query_pool[a, :s] for a, s in zip(answers, sizes)]
    return {"players": players, "gallery": gallery, "questions": questions, "answers": answers}


# ---------------------------------------------------------------- 新增測試集（11/11）的題型
N_GALLERY_V2 = 10
QUERY_SIZES_V2 = (1, 2, 3, 5)


def build_tasks_v2(store, fold, hd=None, n_q=400, n_folds=3, seed=2026):
    """仿新增測試集：候選每人 10 盤、黑白混合；查詢 1/2/3/5 盤各 100 題、黑白混合；
    同一玩家可對應多題，也可能不對應任何題。只用讓子數 ≤1 的棋局（新增測試集沒有讓子棋）。
    候選是該 fold 全部合格玩家（訓練時沒看過），查詢與候選棋局互斥。
    """
    rng = np.random.default_rng(seed + 101 + fold)
    players = np.array(assign_folds(store, n_folds, seed)[fold])
    ok = np.ones(len(store), bool) if hd is None else np.asarray(hd) <= 1
    order = np.argsort(store.player, kind="stable")
    sp_ = store.player[order]
    pools = []
    for p in players:
        g = order[np.searchsorted(sp_, p, "left"):np.searchsorted(sp_, p, "right")]
        pools.append(rng.permutation(g[ok[g]]))
    keep = [i for i, g in enumerate(pools) if len(g) >= N_GALLERY_V2 + 2 * max(QUERY_SIZES_V2)]  # 極少數玩家幾乎只下讓子棋
    players = players[keep]
    gallery = np.stack([pools[i][:N_GALLERY_V2] for i in keep])
    rest = [list(pools[i][N_GALLERY_V2:]) for i in keep]
    sizes = np.repeat(QUERY_SIZES_V2, n_q // len(QUERY_SIZES_V2))
    answers = rng.integers(len(players), size=n_q)
    questions = []
    for a, s in zip(answers, sizes):
        questions.append(np.array([rest[a].pop() for _ in range(s)], np.int64))
    return {"players": players, "gallery": gallery, "questions": questions, "answers": answers}
