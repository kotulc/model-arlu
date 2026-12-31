"""Adapters for mind.py: each turns what a kind of world shows into the list of inputs that are on. The first input is always on."""
import numpy as np
from numba import njit

FEW = 1 << 16  # room for what is on


def slots(N, near):
    """Which offsets (-N to N) count as the same distance: up to `near` every one is its own, further away more and more share one."""
    out, k, d = np.zeros(N, np.int64), 0, 0
    while d < N:
        wide = max(1, int(d / near)) if near else 1
        out[d:d + wide] = k
        k, d = k + 1, d + wide
    return np.concatenate([k - 1 - out[:0:-1], k - 1 + out]), 2 * k - 1


@njit(cache=True)
def look(f, last, mark, t, idx, slot, W):
    """The inputs that are on for the frame f (K, N, N), as a list in idx; mark (D,) holds the time each was last on, slot which of the
    W distances an offset counts as."""
    K, N, _ = f.shape
    n, D1, half = 1, 1 + K * N * N, K * (K + 1) // 2
    idx[0] = 0
    now, then = np.argwhere(f), np.argwhere(last)
    for c, y, x in now:
        idx[n] = 1 + (c * N + y) * N + x
        n += 1
    for i in range(len(now)):
        a, y, x = now[i]
        for j in range(len(now)):
            b, v, u = now[j]
            if b < a or (b == a and j <= i):
                continue
            k = D1 + ((a * K - a * (a - 1) // 2 + b - a) * W + slot[v - y + N - 1]) * W + slot[u - x + N - 1]
            if mark[k] != t:
                mark[k], idx[n] = t, k
                n += 1
        for j in range(len(then)):
            b, v, u = then[j]
            k = D1 + ((half + a * K + b) * W + slot[v - y + N - 1]) * W + slot[u - x + N - 1]
            if mark[k] != t:
                mark[k], idx[n] = t, k
                n += 1
    return n


class Grid:
    """Frames (K, N, N) of what is where: for games. Inputs: what is where, and what is where relative to what, now and a step ago."""

    def __init__(self, K, N, near=4):
        self.slot, self.wide = slots(N, near)
        self.D = 1 + K * N * N + (K * (K + 1) // 2 + K * K) * self.wide ** 2
        self.mark, self.idx, self.last, self.t = np.full(self.D, -1), np.zeros(FEW, np.int64), np.zeros((K, N, N), bool), 0

    def __call__(self, f):
        n = look(f, self.last, self.mark, self.t, self.idx, self.slot, self.wide)
        self.last, self.t = f, self.t + 1
        return self.idx[:n].astype(np.int32)


@njit(cache=True)
def things(f, out):
    """Neighboring cells of a channel are one thing. Lists each thing (channel, row, column of its middle) of the frame f; returns how many."""
    K, N, M = f.shape
    f, todo, n = f.copy(), np.zeros((N * M, 2), np.int64), 0
    for k in range(K):
        for i in range(N):
            for j in range(M):
                if not f[k, i, j] or n == len(out):
                    continue
                f[k, i, j], todo[0], m, size, y, x = False, (i, j), 1, 0, 0, 0
                while m:
                    m -= 1
                    u, v = todo[m]
                    size, y, x = size + 1, y + u, x + v
                    for p in range(max(u - 1, 0), min(u + 2, N)):
                        for q in range(max(v - 1, 0), min(v + 2, M)):
                            if f[k, p, q]:
                                f[k, p, q], todo[m] = False, (p, q)
                                m += 1
                out[n] = k, y // size, x // size
                n += 1
    return n


@njit(cache=True)
def relate(now, then, K, N, mark, t, idx, slot, W, coarse):
    """The inputs that are on for the things now and a step ago, as a list in idx: where each is, coarsely and exactly, and where each is
    relative to each other, and to those before."""
    n, C, half = 1, (N - 1) // coarse + 1, K * (K + 1) // 2
    D1 = 1 + K * C * C
    D2 = D1 + K * N * N
    idx[0] = 0
    for i in range(len(now)):
        a, y, x = now[i]
        for k in (1 + (a * C + y // coarse) * C + x // coarse, D1 + (a * N + y) * N + x):
            if mark[k] != t:
                mark[k], idx[n] = t, k
                n += 1
        for j in range(len(now)):
            b, v, u = now[j]
            if b < a or (b == a and j <= i):
                continue
            k = D2 + ((a * K - a * (a - 1) // 2 + b - a) * W + slot[v - y + N - 1]) * W + slot[u - x + N - 1]
            if mark[k] != t:
                mark[k], idx[n] = t, k
                n += 1
        for j in range(len(then)):
            b, v, u = then[j]
            k = D2 + ((half + a * K + b) * W + slot[v - y + N - 1]) * W + slot[u - x + N - 1]
            if mark[k] != t:
                mark[k], idx[n] = t, k
                n += 1
    return n


class Things:
    """The same for frames of finer cells: what is where counts for whole things, by their middle."""

    def __init__(self, K, N, near=4, coarse=4, most=100):
        self.K, self.N, self.coarse, (self.slot, self.wide) = K, N, coarse, slots(N, near)
        self.D = 1 + K * ((N - 1) // coarse + 1) ** 2 + K * N * N + (K * (K + 1) // 2 + K * K) * self.wide ** 2
        self.mark, self.idx, self.t = np.full(self.D, -1), np.zeros(FEW, np.int64), 0
        self.now, self.last = np.zeros((most, 3), np.int64), np.zeros((0, 3), np.int64)

    def __call__(self, f):
        now = self.now[:things(f, self.now)].copy()
        n = relate(now, self.last, self.K, self.N, self.mark, self.t, self.idx, self.slot, self.wide, self.coarse)
        self.last, self.t = now, self.t + 1
        return self.idx[:n].astype(np.int32)


class Signals:
    """A few signals from -1 to 1: for the tiny worlds. A signal is high, low or silent. Inputs: which are high or low now, how long ago
    each was so last (the longer ago, the coarser), and with twos=1 all twos of these."""
    AGES = np.array([1, 2, 4, 8, 16])  # steps ago, up to the next one

    def __init__(self, C, twos=0):
        self.twos, self.S = twos, 2 * C * (1 + len(self.AGES))
        self.D, self.ago = 1 + self.S + self.S * (self.S - 1) // 2, np.full(2 * C, 10 ** 6)

    def __call__(self, x):
        now = np.concatenate([x > 0.5, x < -0.5])
        age = np.searchsorted(self.AGES, self.ago, side="right")  # 1 for the last step
        on = np.concatenate([now.nonzero()[0], (np.arange(len(now)) + age * len(now))[self.ago < 32]])
        self.ago = np.where(now, 1, self.ago + 1)
        if not self.twos:
            return np.concatenate([[0], 1 + on]).astype(np.int32)
        i, j = np.triu_indices(len(on), 1)
        a, b = np.maximum(on[i], on[j]), np.minimum(on[i], on[j])
        return np.concatenate([[0], 1 + on, 1 + self.S + a * (a - 1) // 2 + b]).astype(np.int32)


class Recent:
    """A few signals, and what each was at every one of the last steps: for puzzles. Inputs: which are high or low now, and which were 1 to `back` steps ago."""

    def __init__(self, C, back=6):
        self.C, self.back, self.D, self.past = C, back, 1 + 2 * C * (back + 1), []

    def clear(self):
        self.past = []

    def __call__(self, x):
        self.past = [np.concatenate([x > 0.5, x < -0.5]).nonzero()[0]] + self.past[:self.back]
        return np.concatenate([[0]] + [1 + on + 2 * self.C * k for k, on in enumerate(self.past)]).astype(np.int32)
