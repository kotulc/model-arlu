"""The circuits of crowd.py on plain inputs, compiled with numba: about 100 times faster, for long
streams of steps. Traits are fixed at the middle of their bounds.

A cell reads, in order: the inputs now, the last inputs, the last outputs, the other cells now. Every
input has a chance to be read by a new cell (`chance`), so inputs can be added while circuits live.
"""
from collections import namedtuple

import numpy as np
from numba import njit


SIZE, FAR, PASSES, R = 12, 6, 4, 1.1  # cells, longest delay, settling passes, bound of the outputs
ETA, TOL, RECALL, SCALE = 0.5, 0.25, 0.75, 0.5  # learning rate, tolerance, share with memory, spread
FAINT, YOUNG, USE, QUICK = 0.02, 1000, 0.005, 0.01  # as in crowd.py
H = FAR + 2  # steps remembered for learning

# Weights, biases, wiring, signs, delays, steps since birth, use by the output; per remembered step all
# that was read and answered; the last outputs and inputs; recent squared error
Circuits = namedtuple("Circuits", "w b mask ear delay born use reads z memory last error")


@njit(cache=True)
def create(M, inputs):
    """M empty circuits; their cells are still to be drawn."""
    n, T = 2 * inputs + 2 * SIZE, SIZE
    return Circuits(np.zeros((M, T, n)), np.zeros((M, T)), np.zeros((M, T, n), np.bool_),
        np.ones((M, T)), np.zeros((M, T), np.int64), np.zeros((M, T), np.int64), np.zeros((M, T)),
        np.zeros((M, H, n)), np.zeros((M, H, T)), np.zeros((M, T)), np.zeros((M, inputs)), np.ones(M))


@njit(cache=True)
def seeded(seed):
    """Seed the generator of the compiled code."""
    np.random.seed(seed)


@njit(cache=True)
def rested(c):
    """The same circuits with an empty memory, for tests."""
    return Circuits(c.w, c.b, c.mask, c.ear, c.delay, c.born.copy(), c.use.copy(),
        np.zeros_like(c.reads), np.zeros_like(c.z), np.zeros_like(c.memory), np.zeros_like(c.last),
        c.error.copy())


@njit(cache=True)
def sprout(c, m, j, chance):
    """Cell j of circuit m starts anew; the cells that read it no longer do."""
    C = len(chance)
    recall = j == 0 or np.random.random() < RECALL
    for i in range(C):
        c.mask[m, j, i] = np.random.random() < chance[i]
        c.mask[m, j, C + i] = c.mask[m, j, i] and recall
    c.mask[m, j, 2 * C:2 * C + SIZE] = recall
    c.mask[m, j, 2 * C + SIZE:] = True
    c.mask[m, j, 2 * C + SIZE + j] = False
    n = c.mask[m, j].sum()
    for i in range(2 * C + 2 * SIZE):
        c.w[m, j, i] = np.random.standard_normal() * SCALE / np.sqrt(n) * c.mask[m, j, i]
    c.b[m, j], c.use[m, j], c.born[m, j] = 0.0, 0.0, 0
    c.ear[m, j] = 1.0 if np.random.random() < 0.5 else -1.0
    far = int(np.floor(1 - np.log2(max(np.random.random(), 1e-9))))
    c.delay[m, j] = min(far, FAR) if j else 0


@njit(cache=True)
def draw(c, m, chance):
    """Circuit m starts anew."""
    for j in range(SIZE):
        sprout(c, m, j, chance)
    c.memory[m], c.last[m], c.error[m] = 0.0, 0.0, 1.0


@njit(cache=True)
def answer(c, m, t, x):
    """Circuit m's answer to inputs x at step t, settled over a few passes."""
    C, K = len(x), 2 * len(x) + SIZE
    r, z, w = c.reads[m, t % H], c.z[m, t % H], c.w[m]
    r[:C], r[C:2 * C], r[2 * C:K] = x, c.last[m], c.memory[m]
    still = np.zeros(SIZE)
    for j in range(SIZE):
        still[j] = c.b[m, j]
        for i in range(K):
            still[j] += w[j, i] * r[i]
    z[:] = 0.0
    for _ in range(PASSES):
        r[K:] = z
        for j in range(SIZE):
            s = still[j]
            for i in range(SIZE):
                s += w[j, K + i] * r[K + i]
            z[j] = R * np.tanh(s / R)
    c.memory[m], c.last[m] = z, x
    for j in range(SIZE):
        size = abs(w[0, 2 * C + j]) + abs(w[0, K + j])
        c.use[m, j] += USE * (size * abs(z[j]) - c.use[m, j])
        c.born[m, j] += 1
    return z[0]


@njit(cache=True)
def correct(c, m, t, truth, signs=True):
    """Circuit m learns what it should have said at step t, and remembers the truth if it was wrong."""
    e, C = truth - c.z[m, t % H, 0], c.last.shape[1]
    c.error[m] += QUICK * (e * e - c.error[m])
    if abs(e) < TOL:
        return
    out = c.w[m, 0].copy()
    for j in range(SIZE):
        for k in range(j == 0, 2):  # what it did `delay` steps earlier, and at t
            d = 0 if k else c.delay[m, j]
            if c.born[m, j] <= d:
                continue
            ask, r, z = e, c.reads[m, (t - d) % H], c.z[m, (t - d) % H, j]
            if j:
                w = out[2 * C + (1 - d) * SIZE + j] if d < 2 else 0.0  # the output's weight on it
                sign = np.sign(w) if signs and abs(w) > FAINT else c.ear[m, j]
                ask = e * sign * (1 - (z / R) ** 2)
            size = 1.0
            for i in range(len(r)):
                size += c.mask[m, j, i] * r[i] * r[i]
            for i in range(len(r)):
                c.w[m, j, i] += ETA * ask / size * r[i] * c.mask[m, j, i]
            c.b[m, j] += ETA * ask / size
    c.memory[m, 0] = truth


@njit(cache=True)
def renew(c, m, chance):
    """If circuit m is still wrong, its old hidden cell that the output uses least starts anew."""
    if c.error[m] <= TOL ** 2:
        return
    least = -1
    for j in range(1, SIZE):
        if c.born[m, j] > YOUNG and (least < 0 or c.use[m, j] < c.use[m, least]):
            least = j
    if least > 0:
        C = len(chance)
        sprout(c, m, least, chance)
        c.w[m, :, 2 * C + least] = 0.0
        c.w[m, :, 2 * C + SIZE + least] = 0.0


@njit(cache=True)
def train(X, T, count, chance, seed, every=250):
    """Circuits that learn the truth T (steps,) from inputs X (steps, inputs) side by side.
    `chance` has a row of reading chances per circuit."""
    np.random.seed(seed)
    c = create(count, X.shape[1])
    for m in range(count):
        draw(c, m, chance[m])
    for t in range(len(X)):
        for m in range(count):
            answer(c, m, t, X[t])
            correct(c, m, t, T[t])
            if (t + 1) % every == 0:
                renew(c, m, chance[m])
    return c


@njit(cache=True)
def play(c, m, X):
    """Answers (steps,) of circuit m, not learning, to inputs X (steps, inputs) from an empty memory."""
    c, out = rested(c), np.zeros(len(X))
    for t in range(len(X)):
        out[t] = answer(c, m, t, X[t])
    return out
