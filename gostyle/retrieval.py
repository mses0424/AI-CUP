"""不需訓練的棋譜檢索分支：把棋局轉成稀疏 n-gram 特徵，用 Dirichlet 平滑的語言模型打分。

特徵涵蓋神經網路較難精確記憶的「確切手順」：
  0 全盤手順前綴（保留方向）   1 己方手順前綴（保留方向）   2 全盤前綴（D4 標準化）
  3 單一角的定式手順          4 己方 5x5 棋形 × 階段       5 己方落點 × 階段
  6 對前手的應手位移 × 階段    7 規則特徵與棋局長度         8 對手指紋（常對弈對象的開局與落點）
"""
import numpy as np
import scipy.sparse as sp
from numba import njit, prange

from .engine import BOARD, N_POINTS

N_NS = 9
DIM_BITS = 20
MAX_FEATS = 2400
PATTERN_R = 2
PATTERN_CELLS = (2 * PATTERN_R + 1) ** 2


@njit(cache=True, inline="always")
def _mix(h, v):
    h = (h ^ v) * 1099511628211
    return h ^ (h >> 29)


@njit(cache=True)
def _d4xy(g, x, y, m):
    """在 [0, m] 方格內做第 g 個 D4 變換。"""
    if g >= 4:
        x, y = y, x
    if g & 1:
        x = m - x
    if g & 2:
        y = m - y
    return x, y


@njit(cache=True)
def _stage(t):
    return 0 if t < 40 else (1 if t < 120 else 2)


@njit(cache=True)
def _pattern(board, x, y, c):
    """落點周圍 5x5（相對落子方顏色）在 D4 下的最小雜湊。"""
    best = 0
    for g in range(8):
        h = 14695981039
        for dy in range(-PATTERN_R, PATTERN_R + 1):
            for dx in range(-PATTERN_R, PATTERN_R + 1):
                ax, ay = _d4xy(g, dx + PATTERN_R, dy + PATTERN_R, 2 * PATTERN_R)
                nx = x + ax - PATTERN_R
                ny = y + ay - PATTERN_R
                if nx < 0 or ny < 0 or nx >= BOARD or ny >= BOARD:
                    v = 3
                else:
                    s = board[ny * BOARD + nx]
                    v = 0 if s == 0 else (1 if s == c else 2)
                h = _mix(h, v)
        if g == 0 or h < best:
            best = h
    return best


@njit(cache=True)
def _game_features(pos, color, removed, libs, caps, flags, self_color, out_ns, out_h):
    n = len(pos)
    k = 0
    board = np.zeros(N_POINTS, np.int8)
    raw = 1469598103
    own = 7809847
    canon = np.full(8, 2166136261, np.int64)
    cn1 = np.zeros(4, np.int64)
    cn2 = np.zeros(4, np.int64)
    ccnt = np.zeros(4, np.int64)
    prev_x = -1
    prev_y = -1
    prev_rel = 0
    n_own = 0
    opp = 104729
    n_opp = 0
    cap = len(out_h) - 12

    for t in range(n):
        if k >= cap:
            break
        p = int(pos[t])
        x = p % BOARD
        y = p // BOARD
        is_self = color[t] == self_color
        c = 1 if color[t] == 0 else -1

        if t < 24:
            raw = _mix(raw, p + 1)
            out_ns[k] = 0
            out_h[k] = raw
            k += 1
            best = 0
            for g in range(8):
                gx, gy = _d4xy(g, x, y, BOARD - 1)
                canon[g] = _mix(canon[g], gy * BOARD + gx + 1)
                if g == 0 or canon[g] < best:
                    best = canon[g]
            out_ns[k] = 2
            out_h[k] = best
            k += 1

        if x != 9 and y != 9:
            q = (1 if x > 9 else 0) + (2 if y > 9 else 0)
            if ccnt[q] < 12:
                cx = x if x < 9 else 18 - x
                cy = y if y < 9 else 18 - y
                role = 1 if is_self else 2
                cn1[q] = _mix(cn1[q], (cy * 9 + cx + 1) * 3 + role)
                cn2[q] = _mix(cn2[q], (cx * 9 + cy + 1) * 3 + role)
                ccnt[q] += 1
                if ccnt[q] >= 2:
                    out_ns[k] = 3
                    out_h[k] = min(cn1[q], cn2[q])
                    k += 1

        if is_self:
            st = _stage(t)
            if n_own < 12:
                own = _mix(own, p + 1)
                out_ns[k] = 1
                out_h[k] = own
                k += 1
            n_own += 1
            out_ns[k] = 4
            out_h[k] = _mix(st + 1, _pattern(board, x, y, c))
            k += 1
            out_ns[k] = 5
            out_h[k] = _mix(st + 1, p + 1)
            k += 1
            if prev_x >= 0:
                dx = x - prev_x
                dy = y - prev_y
                rel = 999999
                if abs(dx) <= 6 and abs(dy) <= 6:
                    rel = 999998
                    for g in range(8):
                        ax, ay = _d4xy(g, dx + 6, dy + 6, 12)
                        rel = min(rel, ay * 13 + ax)
                out_ns[k] = 6
                out_h[k] = _mix(st + 11, rel)
                k += 1
                out_ns[k] = 6
                out_h[k] = _mix(_mix(st + 21, prev_rel), rel)
                k += 1
                prev_rel = rel
            out_ns[k] = 7
            out_h[k] = _mix(_mix(_mix(st + 31, int(libs[t])), int(caps[t])), int(flags[t]))
            k += 1
        else:
            if n_opp < 12:
                opp = _mix(opp, p + 1)
                out_ns[k] = 8
                out_h[k] = opp
                k += 1
            n_opp += 1
            out_ns[k] = 8
            out_h[k] = _mix(_stage(t) + 41, _pattern(board, x, y, c))
            k += 1

        board[p] = c
        for s in range(t):
            if removed[s] == t + 1:
                board[pos[s]] = 0
        prev_x = x
        prev_y = y

    out_ns[k] = 7
    out_h[k] = _mix(99, n // 20)
    return k + 1


@njit(parallel=True, cache=True)
def _all_features(pos, color, removed, libs, caps, flags, offsets, idx, self_color, ns, hs, counts):
    for i in prange(len(idx)):
        g = idx[i]
        s = offsets[g]
        e = offsets[g + 1]
        counts[i] = _game_features(pos[s:e], color[s:e], removed[s:e], libs[s:e], caps[s:e],
                                   flags[s:e], self_color[g], ns[i], hs[i])


def extract(store, idx):
    """回傳每個 namespace 的稀疏矩陣 (棋局數 x 2^DIM_BITS)。"""
    idx = np.asarray(idx, np.int64)
    ns = np.zeros((len(idx), MAX_FEATS), np.int8)
    hs = np.zeros((len(idx), MAX_FEATS), np.int64)
    counts = np.zeros(len(idx), np.int64)
    _all_features(store.pos, store.color, store.removed, store.libs, store.caps, store.flags,
                  store.offsets, idx, store.target_color, ns, hs, counts)
    keep = np.arange(MAX_FEATS)[None] < counts[:, None]
    rows = np.broadcast_to(np.arange(len(idx))[:, None], keep.shape)[keep]
    ns, hs = ns[keep], hs[keep]
    cols = (hs ^ (hs >> 23)) & ((1 << DIM_BITS) - 1)
    out = []
    for n in range(N_NS):
        m = ns == n
        out.append(sp.csr_matrix((np.ones(m.sum(), np.float32), (rows[m], cols[m])),
                                 shape=(len(idx), 1 << DIM_BITS)))
    return out


def _group(n_rows, row_of):
    return sp.csr_matrix((np.ones(len(row_of), np.float32), (row_of, np.arange(len(row_of)))),
                         shape=(n_rows, len(row_of)))


def score_namespaces(problem, alpha=None):
    """對每個 namespace 回傳 (題數, 候選數) 的對數似然比。

    log P(q | c) = Σ_f q_f · log((c_f + α p_f) / (N_c + α))
    p_f 是背景分布；與候選無關的常數項已省略。分數再除以查詢特徵總數，讓不同盤數可比較。
    """
    C, G = problem.cand_games.shape
    gal = extract(problem.cand_store, problem.cand_games.ravel())
    qgames = np.concatenate(problem.q_games)
    qfeat = extract(problem.q_store, qgames)
    to_cand = _group(C, np.repeat(np.arange(C), G))
    to_q = _group(len(problem.q_games), np.repeat(np.arange(len(problem.q_games)),
                                                  [len(q) for q in problem.q_games]))
    alpha = alpha or {0: 30.0, 1: 30.0, 2: 30.0, 3: 100.0, 4: 300.0, 5: 300.0, 6: 300.0, 7: 300.0, 8: 100.0}
    scores = []
    for n in range(N_NS):
        cmat = (to_cand @ gal[n]).tocsr()
        qmat = (to_q @ qfeat[n]).tocsr()
        bg = np.asarray(cmat.sum(0)).ravel()
        total = bg.sum()
        p = (bg + 0.5) / (total + 0.5 * bg.size)
        a = alpha[n]
        coo = cmat.tocoo()
        w = sp.csr_matrix((np.log1p(coo.data / (a * p[coo.col])), (coo.row, coo.col)), shape=cmat.shape)
        overlap = (qmat @ w.T).toarray()
        n_c = np.asarray(cmat.sum(1)).ravel()
        n_q = np.asarray(qmat.sum(1)).ravel()
        s = overlap + n_q[:, None] * np.log(a / (n_c + a))[None]
        scores.append(s / np.maximum(n_q, 1)[:, None])
    return scores


def retrieval_score(ns_scores, weights=None):
    from .scoring import standardize
    weights = np.ones(N_NS) if weights is None else np.asarray(weights)
    return sum(w * standardize(s) for w, s in zip(weights, ns_scores))
