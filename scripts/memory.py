"""When do memories form between identical cells? Puzzles whose answer depends on the past.

The pool of scripts/circuits.py, with one addition: the pool's outputs at the last step are
inputs at this one, so a loop can carry a value. Nothing says what to remember or where: only the
output cells get a target, at every step. Tests run freely: after a mistake a pool reads its
own wrong answer. State puzzles have an input that sets a known state: it opens every test sequence, and lets a
pool recover a lost state.

Rules, each adding to the one before (the first two as in circuits.py):
- recruit: the outputs' errors through fixed random weights; cells wake while the output is wrong.
- quiet: output errors below a tolerance count as none.
- trace: each cell also keeps its last lesson (what it read and answered one step ago) and
  corrects it with the new error, through a second set of fixed random weights. A cell can so
  learn to keep what will matter one step later.
- reach: the same for the last REACH steps, with random weights for each.
- told: while learning, an output whose answer was wrong (error above the tolerance) reads the
  true answer as its last one instead of its own.

Solved: noiseless sequences answered right by a margin of 0.5 at every step after the first 3.

Usage: python scripts/memory.py [WORKERS] -> results/estimator/memory.json
"""
import json
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np
import torch

from circuits import ROOT, SEEDS, SIGMA, TOLERANCE, Soup, lower_priority, table


STEPS, CHECK, SIZES = 20000, 500, (1, 8, 32)
RULES, REACH = ("recruit", "quiet", "trace", "reach", "told"), 3
SEED = 1  # the rules were chosen on seed 0
TESTS, LENGTH, SKIP = 32, 40, 3  # test sequences, their length, unscored first steps
TASKS = {  # chance of each input; opening input, which sets a known state; next state; answer
    "hold": ((0.15, 0.15), (0, 1), 0, lambda m, on, off: 0 if off else m | on, lambda m: m),
    "store": ((0.3, 0.5), (1, 0), 0, lambda m, put, v: v if put else m, lambda m: m),
    "toggle": ((0.3, 0.1), (0, 1), 0, lambda m, flip, clear: 0 if clear else m ^ flip, lambda m: m),
    "count 3": ((0.4, 0.1), (0, 1), 0, lambda m, one, clear: 0 if clear else (m + one) % 3,
        lambda m: int(m == 0)),
    "delay 1": ((0.5,), (0,), (0, 0), lambda m, x: (x, m[0]), lambda m: m[1]),
    "change": ((0.5,), (0,), (0, 0), lambda m, x: (x, m[0]), lambda m: m[0] ^ m[1]),
    "delay 2": ((0.5,), (0,), (0, 0, 0), lambda m, x: (x, *m[:2]), lambda m: m[2]),
    "delay 3": ((0.5,), (0,), (0, 0, 0, 0), lambda m, x: (x, *m[:3]), lambda m: m[3])}


def stream(task, length, count, rng):
    """`count` sequences: inputs (length, count, n) and answers (length, count, 1), -1 / +1."""
    chance, opening, first, step, answer = TASKS[task]
    X = (rng.random((length, count, len(chance))) < chance).astype(int)
    X[0] = opening
    T = np.zeros((length, count, 1), int)
    for i in range(count):
        m = first
        for t, x in enumerate(X[:, i].tolist()):
            m = step(m, *x)
            T[t, i] = answer(m)
    return (2.0 * torch.as_tensor(v, dtype=torch.float64) - 1 for v in (X, T))


class Keeper(Soup):
    """Pools that also read their own outputs from the last step."""

    def __init__(self, S, N, n, rule, seed=0):
        super().__init__(S, N, n + N, 1, "recruit" if rule == "recruit" else "quiet", seed=seed)
        self.last = torch.zeros(1, S, N, dtype=torch.float64)
        self.told, self.past = rule == "told", []  # past lessons (inputs, answers), latest first
        reach = {"trace": 1, "reach": REACH, "told": REACH}.get(rule, 0)
        self.backs = [torch.randn(S, N, 1, generator=self.gen, dtype=torch.float64)
            for _ in range(reach)]

    def join(self, x, last):
        """Inputs with the last outputs of awake cells."""
        return torch.cat([x, last * self.alive], -1)

    def learn(self, x, T):
        """One step on inputs x (1, S, n) with targets T (1, S, 1)."""
        x = self.join(x, self.last)
        z, X = self.settle(x)
        if self.backs:
            miss = self.errors(X, z, T)[..., :1]
            for back, lesson in zip(self.backs, self.past):
                self.correct(*lesson, back[..., 0] * miss)
            self.past = [(X, z), *self.past][:len(self.backs)]
        super().learn(x, T)
        self.last = self.tell(z, T) if self.told else z

    @staticmethod
    def tell(z, T):
        """Outputs z with a wrong answer replaced by the true one."""
        wrong = (T - z[..., :1]).abs() > TOLERANCE
        return torch.cat([torch.where(wrong, T, z[..., :1]), z[..., 1:]], -1)

    def correct(self, X, z, ask):
        """A past lesson (inputs X, answers z) again, with the change `ask` (1, S, N) that the new
        error asks for; only for cells without a target."""
        e = (1 - (z / self.cells.bound[1]) ** 2) * ask
        gate = self.alive[None].clone()
        gate[..., 0] = 0.0
        now = self.cells.estimate(X)[1].reshape(z.shape)
        self.cells.step(X, (now + e).reshape(1, -1), gate.reshape(1, -1))

    def solved(self, X, T, passes=None):
        """Which pools (S,) answer every test sequence, X (length, tests, n), right."""
        last = torch.zeros(X.shape[1], self.S, self.N, dtype=torch.float64)
        ok = torch.ones(self.S, dtype=torch.bool)
        for t, (x, y) in enumerate(zip(X, T)):
            last = self.settle(self.join(x[:, None].expand(-1, self.S, -1), last), passes)[0]
            if t >= SKIP:
                ok &= ((last[..., 0] - y).abs() < 0.5).all(0)
        return ok


@torch.inference_mode()
def job(args):
    """One (task, rule, size) condition: per seed, steps to a lasting solution and its circuit."""
    task, rule, N = args
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    (X, T), test = stream(task, STEPS, SEEDS, rng), tuple(stream(task, LENGTH, TESTS, rng))
    pool, since = Keeper(SEEDS, N, X.shape[-1], rule, SEED), torch.full((SEEDS,), -1)
    X = X + SIGMA * torch.randn(X.shape, generator=pool.gen, dtype=X.dtype)
    for t in range(STEPS):
        if t % CHECK == 0:
            since = torch.where(pool.solved(*test), torch.where(since < 0, t, since), -1)
        pool.learn(X[None, t], T[None, t])
    ok, awake = pool.solved(*test), pool.alive.sum(1)
    cells = pool.circuit(*test)
    return dict(task=task, rule=rule, size=N, seeds=[dict(solved=o, since=s, circuit=c, awake=n)
        for o, s, c, n in zip(*(v.tolist() for v in (ok, since, cells, awake)))])


def main():
    """Every condition in parallel."""
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 10, initializer=lower_priority) as pool:
        rows = pool.map(job, list(product(TASKS, RULES, SIZES)), chunksize=1)
    (ROOT / "results" / "estimator" / "memory.json").write_text(json.dumps(rows) + "\n")
    table(rows)


if __name__ == "__main__":
    main()
