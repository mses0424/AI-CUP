"""SGF 解析與圍棋規則回放（numba 平行，100 萬盤約 1 分鐘內）。

座標：pos = y * 19 + x，SGF 第一個字母是 x（欄）、第二個是 y（列）。
"""
import numpy as np
from numba import njit, prange

BOARD = 19
N_POINTS = BOARD * BOARD

# flags 位元
F_ATARI = 1       # 讓對方棋串只剩一氣
F_SELF_ATARI = 2  # 自己落子後只剩一氣
F_SAVE = 4        # 救回原本只剩一氣的己方棋串
F_KO = 8          # 提一子且自身成為單子單氣（打劫形）
F_CONNECT = 16    # 連接兩個以上己方棋串
N_FLAGS = 32


@njit(cache=True)
def _parse(buf):
    """掃過以換行分隔的 SGF，回傳 (pos, color, offsets)。pass 直接略過。"""
    n_games = 1
    for i in range(len(buf)):
        if buf[i] == 10:
            n_games += 1
    pos = np.empty(len(buf) // 6 + 1, np.uint16)
    color = np.empty(len(buf) // 6 + 1, np.uint8)
    offsets = np.zeros(n_games + 1, np.int64)
    n = 0
    g = 0
    for i in range(len(buf) - 5):
        c = buf[i]
        if c == 10:
            g += 1
            offsets[g] = n
        elif c == 59 and buf[i + 2] == 91 and (buf[i + 1] == 66 or buf[i + 1] == 87):  # ;B[ ;W[
            a = int(buf[i + 3]) - 97
            b = int(buf[i + 4]) - 97
            if buf[i + 5] == 93 and 0 <= a < BOARD and 0 <= b < BOARD:
                pos[n] = b * BOARD + a
                color[n] = 0 if buf[i + 1] == 66 else 1
                n += 1
    offsets[g + 1:] = n
    return pos[:n].copy(), color[:n].copy(), offsets


def parse_sgf_list(sgfs):
    """list[str] -> (pos, color, offsets)。"""
    text = "\n".join(s if isinstance(s, str) else "" for s in sgfs).encode("ascii", "ignore")
    pos, color, offsets = _parse(np.frombuffer(text + b"\n     ", np.uint8))
    return pos, color, offsets[: len(sgfs) + 1]


@njit(cache=True)
def _neighbor(p, d):
    x = p % BOARD
    y = p // BOARD
    if d == 0:
        return p - 1 if x > 0 else -1
    if d == 1:
        return p + 1 if x < BOARD - 1 else -1
    if d == 2:
        return p - BOARD if y > 0 else -1
    return p + BOARD if y < BOARD - 1 else -1


@njit(cache=True)
def _flood(board, start, col, mark, lib_mark, stamp, lib_stamp, stack, members):
    """走訪 start 所在棋串，回傳 (棋子數, 氣數)；棋子寫入 members。"""
    top = 0
    stack[0] = start
    mark[start] = stamp
    size = 0
    libs = 0
    while top >= 0:
        p = stack[top]
        top -= 1
        members[size] = p
        size += 1
        for d in range(4):
            q = _neighbor(p, d)
            if q < 0:
                continue
            v = board[q]
            if v == 0:
                if lib_mark[q] != lib_stamp:
                    lib_mark[q] = lib_stamp
                    libs += 1
            elif v == col and mark[q] != stamp:
                mark[q] = stamp
                top += 1
                stack[top] = q
    return size, libs


@njit(cache=True)
def _replay_one(pos, color, removed, libs, caps, flags):
    board = np.zeros(N_POINTS, np.int8)
    stone_t = np.full(N_POINTS, -1, np.int32)
    mark = np.zeros(N_POINTS, np.int32)
    lib_mark = np.zeros(N_POINTS, np.int32)
    stack = np.empty(N_POINTS + 1, np.int32)
    members = np.empty(N_POINTS + 1, np.int32)
    stamp = 0
    lib_stamp = 0
    for t in range(len(pos)):
        p = int(pos[t])
        c = 1 if color[t] == 0 else -1
        fl = 0
        if board[p] != 0:  # 資料異常時以新子覆蓋舊子
            removed[stone_t[p]] = t + 1
            board[p] = 0

        stamp += 1
        n_own = 0
        for d in range(4):
            q = _neighbor(p, d)
            if q >= 0 and board[q] == c and mark[q] != stamp:
                lib_stamp += 1
                _, gl = _flood(board, q, c, mark, lib_mark, stamp, lib_stamp, stack, members)
                n_own += 1
                if gl == 1:
                    fl |= F_SAVE
        if n_own >= 2:
            fl |= F_CONNECT

        board[p] = c
        stone_t[p] = t
        stamp += 1
        n_cap = 0
        for d in range(4):
            q = _neighbor(p, d)
            if q >= 0 and board[q] == -c and mark[q] != stamp:
                lib_stamp += 1
                gs, gl = _flood(board, q, -c, mark, lib_mark, stamp, lib_stamp, stack, members)
                if gl == 0:
                    n_cap += gs
                    for i in range(gs):
                        m = members[i]
                        board[m] = 0
                        removed[stone_t[m]] = t + 1
                elif gl == 1:
                    fl |= F_ATARI

        stamp += 1
        lib_stamp += 1
        gs, gl = _flood(board, p, c, mark, lib_mark, stamp, lib_stamp, stack, members)
        if gl <= 1:
            fl |= F_SELF_ATARI
        if n_cap == 1 and gs == 1 and gl == 1:
            fl |= F_KO
        libs[t] = min(gl, 7)
        caps[t] = min(n_cap, 7)
        flags[t] = fl


@njit(parallel=True, cache=True)
def _replay_all(pos, color, offsets, removed, libs, caps, flags):
    for g in prange(len(offsets) - 1):
        s = offsets[g]
        e = offsets[g + 1]
        _replay_one(pos[s:e], color[s:e], removed[s:e], libs[s:e], caps[s:e], flags[s:e])


def replay(pos, color, offsets):
    """回放所有棋局。

    removed[t]：第 t 手的棋子被第 removed[t]-1 手提掉，0 表示終局仍在。
    這個欄位讓訓練時能在 GPU 上直接重建任意手數的盤面，不必保存盤面本身。
    """
    n = len(pos)
    removed = np.zeros(n, np.uint16)
    libs = np.zeros(n, np.uint8)
    caps = np.zeros(n, np.uint8)
    flags = np.zeros(n, np.uint8)
    _replay_all(pos, color, offsets, removed, libs, caps, flags)
    return removed, libs, caps, flags
