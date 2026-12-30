"""One cell per place, all with the same rule: a cellular automaton in front of mind.py. A cell knows what is on it, now and a step ago, and what
its neighbors pass on: of every kind of thing the nearest one heard of, and how far it is. A round takes news one cell further. No cell knows
where it is; walls are heard of like things. Cells with something on them have a say, each with a list of inputs of its own (-1 between them)."""
import numpy as np
from numba import njit

from adapters import slots, things


@njit(cache=True)
def talk(f, last, rounds, far):
    """What every cell has heard of after some rounds, far (kinds, N, N, 2): how far the nearest of each kind is, down and right; 99 if unheard.
    Kinds: K of now, K of a step ago, the walls at the sides, those above and below."""
    K, N, _ = f.shape
    far[:] = 99
    for y in range(N):
        for x in range(N):
            for k in range(K):
                if f[k, y, x]:
                    far[k, y, x] = 0
                if last[k, y, x]:
                    far[K + k, y, x] = 0
    for _ in range(rounds):
        old = far.copy()
        for k in range(2 * K + 2):
            for y in range(N):
                for x in range(N):
                    a, b = old[k, y, x]
                    best = 10 ** 6 if a == 99 else 20 * max(abs(a), abs(b)) + abs(a) + abs(b)
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            u, v = y + dy, x + dx
                            if k == 2 * K and dy == 0 and not 0 <= v < N or k == 2 * K + 1 and dx == 0 and not 0 <= u < N:
                                a, b = dy, dx  # the wall is next door
                            elif 0 <= u < N and 0 <= v < N and old[k, u, v, 0] != 99:
                                a, b = old[k, u, v, 0] + dy, old[k, u, v, 1] + dx
                                if k == 2 * K and a or k == 2 * K + 1 and b:
                                    continue  # of walls only the distance straight ahead counts
                            else:
                                continue
                            size = 20 * max(abs(a), abs(b)) + abs(a) + abs(b)
                            if size < best:
                                best, far[k, y, x, 0], far[k, y, x, 1] = size, a, b


@njit(cache=True)
def say(f, far, slot, W, reach, idx):
    """The inputs of every cell with something on it: what is here, and for it, what was heard of how far away."""
    K, N, _ = f.shape
    n, idx[0], first = 1, 0, True
    for y in range(N):
        for x in range(N):
            some = False
            for a in range(K):
                some |= f[a, y, x]
            if not some:
                continue
            if not first:
                idx[n], n = -1, n + 1
            first = False
            for a in range(K):
                if f[a, y, x]:
                    idx[n], n = 1 + a, n + 1
                    for b in range(2 * K + 2):
                        dy, dx = far[b, y, x]
                        if dy != 99 and (b != a):
                            idx[n], n = 1 + K + ((a * (2 * K + 2) + b) * W + slot[dy + reach]) * W + slot[dx + reach], n + 1
    return n


class Cells:
    """For small frames: every place is a cell, and the news is passed on from cell to cell."""

    def __init__(self, K, N, near=4, rounds=9, reach=42):
        self.reach, (self.slot, self.wide) = reach, slots(reach + 1, near)  # the same distances whatever the size of the field
        self.D, self.rounds = 1 + K + K * (2 * K + 2) * self.wide ** 2, rounds
        self.far, self.idx, self.last = np.zeros((2 * K + 2, N, N, 2), np.int64), np.zeros(1 << 16, np.int64), np.zeros((K, N, N), bool)

    def __call__(self, f):
        talk(f, self.last, self.rounds, self.far)
        self.last = f
        return self.idx[:say(f, self.far, self.slot, self.wide, self.reach, self.idx)].astype(np.int32)


@njit(cache=True)
def about(d):
    """Roughly how far: 0, up to 2, up to 6, up to 14, or more, either way (0 to 8)."""
    s = abs(d)
    c = 0 if s == 0 else 1 if s < 3 else 2 if s < 7 else 3 if s < 15 else 4
    return 4 + (c if d > 0 else -c)


@njit(cache=True)
def hear(now, then, K, N, slot, W, reach, idx, near, deep, place, rough):
    """The same for a few things on a large field, without passing the news on cell by cell: of every kind each thing hears of the `near` nearest."""
    n, idx[0], kinds = 1, 0, 2 * K + 2
    size, down, right = np.zeros((kinds, near)), np.zeros((kinds, near), np.int64), np.zeros((kinds, near), np.int64)
    # what a thing finds out by itself: which way it moves (0 to 8; 9 if it wasn't near a step ago)
    way, who = np.full(len(now), 9), np.zeros((kinds, near), np.int64)
    if deep:
        for i in range(len(now)):
            best = 10 ** 6
            for j in range(len(then)):
                if then[j, 0] == now[i, 0]:
                    dy, dx = now[i, 1] - then[j, 1], now[i, 2] - then[j, 2]
                    s = max(abs(dy), abs(dx))
                    if s < best and s <= N // 6 + 1:
                        best, way[i] = s, 3 * (np.sign(dy) + 1) + np.sign(dx) + 1
    base = 1 + K + K * kinds * W * W
    for i in range(len(now)):
        a, y, x = now[i]
        size[:] = 1e9
        for late, some in ((0, now), (1, then)):
            for j in range(len(some)):
                if late == 0 and j == i:
                    continue
                b, dy, dx = some[j, 0] + late * K, some[j, 1] - y, some[j, 2] - x
                s = 100 * max(abs(dy), abs(dx)) + abs(dy) + abs(dx)
                for m in range(near):
                    if s < size[b, m]:
                        for l in range(near - 1, m, -1):
                            size[b, l], down[b, l], right[b, l], who[b, l] = size[b, l - 1], down[b, l - 1], right[b, l - 1], who[b, l - 1]
                        size[b, m], down[b, m], right[b, m], who[b, m] = s, dy, dx, j
                        break
        size[2 * K, 0], down[2 * K, 0], right[2 * K, 0] = 0, 0, (-1 - x if x < N - x else N - x)
        size[2 * K + 1, 0], down[2 * K + 1, 0], right[2 * K + 1, 0] = 0, (-1 - y if y < N - y else N - y), 0
        if i:
            idx[n], n = -1, n + 1
        idx[n], n = 1 + a, n + 1
        if place:  # where it is from the corner of the field, a landmark all hear of: exactly, and by blocks of 6 x 6 cells
            idx[n], idx[n + 1] = place + (a * N + y) * N + x, place + K * N * N + (a * N + y // 6) * N + x // 6
            n += 2
        if deep:
            idx[n], n = base + a * 10 + way[i], n + 1  # what it found out itself
            for b in range(K):
                if size[b, 0] < 1e9:  # and what the ones it hears of found out
                    idx[n], n = base + 10 * K + (((a * K + b) * 10 + way[who[b, 0]]) * W + slot[down[b, 0] + reach]) * W + slot[right[b, 0] + reach], n + 1
        for b in range(kinds):
            for m in range(near):
                if size[b, m] < 1e9:
                    if rough:
                        idx[n], n = rough + ((a * kinds + b) * 9 + about(down[b, m])) * 9 + about(right[b, m]), n + 1
                    idx[n], n = 1 + K + ((a * kinds + b) * W + slot[down[b, m] + reach]) * W + slot[right[b, m] + reach], n + 1
    return n


class CellThings:
    """Cells for finer frames: neighboring cells of one color act as one, at their middle. With deep, a cell also passes on what it found
    out by itself: which way it is moving. With place, it hears exactly where it is.
    With rough, it hears every distance roughly too, so that one experience teaches something about many like it."""

    def __init__(self, K, N, near=4, nearest=1, deep=0, place=0, rough=0, most=100):
        self.deep = deep
        self.K, self.N, self.reach, (self.slot, self.wide), self.nearest = K, N, N, slots(N + 1, near), nearest
        self.D = 1 + K + K * (2 * K + 2) * self.wide ** 2 + (10 * K + 10 * K * K * self.wide ** 2 if deep else 0)
        self.place = self.D if place else 0
        self.D += 2 * K * N * N if place else 0
        self.rough = self.D if rough else 0
        self.D += K * (2 * K + 2) * 81 if rough else 0
        self.idx, self.now, self.last = np.zeros(1 << 16, np.int64), np.zeros((most, 3), np.int64), np.zeros((0, 3), np.int64)

    def __call__(self, f):
        now = self.now[:things(f, self.now)].copy()
        n = hear(now, self.last, self.K, self.N, self.slot, self.wide, self.reach, self.idx, self.nearest, self.deep, self.place, self.rough)
        self.last = now
        return self.idx[:n].astype(np.int32)
