"""When do circuits form between identical cells? Logic puzzles for an unstructured pool.

A pool of N bounded linear cells (`EstimatorLayer`, K 1) reads the inputs and one another, over
a few settling passes from rest. Only the first cells, one per output, get a target. One linear cell can't solve XOR, so solving it means the pool built a
circuit. What the other cells learn is the condition under test (RULES):
- fixed: nothing (random features).
- compete: the cell that answers an input most strongly (scaled by its share of wins, so all get
  a turn) learns +1 for it, the others -1; nothing comes back from the outputs.
- feedback: the outputs' errors, through fixed random weights.
- requests: each reader's wish for its inputs (`EstimatorLayer.wish`), summed over readers.
- recruit: feedback, but a pool starts with its output cells only; while its outputs stay wrong
  (recent squared error above LEVEL), one more cell, picked at random, wakes every PATIENCE steps.
- quiet: recruit, and an output error below TOLERANCE counts as none, so right answers teach
  nothing and don't wear down what rare cases need.

Two studies:
- puzzles: every cell reads every input and every other cell; pools of 2 to 32 cells.
- depth: a strip of columns, 4 cells each. Cells read their own and the neighbouring columns;
  the inputs reach only the first column and the output sits in the last, so an answer needs at
  least as many steps as columns. Connections run both ways: the direction is not given.

Signals are -1 / +1; inputs carry noise. Solved: every noiseless pattern right by a margin of
0.5. Circuit: the cells left after silencing, one by one, each cell the solution survives
without. Passes: how many settling passes the answer needs (the circuit's depth).

Usage: python scripts/circuits.py [STUDY] [WORKERS] -> results/estimator/circuits-<STUDY>.json
"""
import json
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arlu.layer import EstimatorLayer
from scripts.capacity import lower_priority


STEPS, SEEDS, PASSES, SIGMA, CHECK = 10000, 20, 4, 0.1, 250
PATIENCE, LEVEL, TOLERANCE = 250, 0.1, 0.3
WIDTH = 4  # cells per column of a strip
RULES = ("fixed", "compete", "feedback", "requests", "recruit", "quiet")
SIZES, COLUMNS = (2, 4, 8, 16, 32), (1, 2, 3, 4, 6)
TASKS = {  # inputs, outputs as functions of the inputs (0 / 1)
    "and": (2, lambda a, b: [a & b]),
    "xor": (2, lambda a, b: [a ^ b]),
    "half adder": (2, lambda a, b: [a ^ b, a & b]),
    "choose": (3, lambda s, a, b: [a if s else b]),
    "parity 3": (3, lambda a, b, c: [a ^ b ^ c]),
    "full adder": (3, lambda a, b, c: [a ^ b ^ c, int(a + b + c > 1)]),
    "parity 4": (4, lambda a, b, c, d: [a ^ b ^ c ^ d])}


def patterns(task):
    """Every input (2^n, n) and its outputs (2^n, m), as -1 / +1."""
    n, f = TASKS[task]
    X = list(product((0, 1), repeat=n))
    return tuple(2.0 * torch.tensor(v, dtype=torch.float64) - 1 for v in (X, [f(*x) for x in X]))


def strip(n, columns):
    """What each cell of a strip may read (N, n + N); the first cells are in the last column."""
    col = columns - 1 - torch.arange(columns * WIDTH) // WIDTH
    near = (col[:, None] - col).abs() <= 1
    return torch.cat([(col == 0)[:, None].expand(-1, n), near], 1).double()


class Soup:
    """S independent pools of N cells, each reading n inputs and its pool's other cells (or what
    `wires` (N, n + N) allows), over `passes` settling passes."""

    def __init__(self, S, N, n, m, rule, wires=None, passes=PASSES, eta=3.0, scale=1.5, seed=0):
        self.S, self.N, self.n, self.m, self.rule, self.passes = S, N, n, m, rule, passes
        self.gen = torch.Generator().manual_seed(seed)
        wires = torch.ones(N, n + N) if wires is None else wires.clone()
        wires[:, n:] *= 1 - torch.eye(N)  # no cell reads itself
        self.cells = EstimatorLayer(n + N, S * N, k=1, shared=False, mask=wires.repeat(S, 1),
            bound=(-1.0, 1.0), eta=eta, scale=scale, gen=self.gen)
        self.alive = torch.ones(S, N, dtype=torch.float64)
        self.back = torch.randn(S, N, m, generator=self.gen, dtype=torch.float64)
        self.wins = torch.ones(S, N, dtype=torch.float64)
        self.miss, self.wait = torch.ones(S, dtype=torch.float64), torch.zeros(S)
        self.grows = rule in ("recruit", "quiet")
        if self.grows:
            self.alive[:, m:] = 0.0

    def reads(self, x, z):
        """Per-cell inputs (B, S N, n + N) from inputs x (B, S, n) and cell outputs z (B, S, N)."""
        row = torch.cat([x, z * self.alive], -1)[:, :, None].expand(-1, -1, self.N, -1)
        return self.cells.inputs(row.reshape(len(x), self.S * self.N, -1))

    def settle(self, x, passes=None):
        """Outputs z (B, S, N) after the passes, from rest, and what the cells last read."""
        z = torch.zeros(len(x), self.S, self.N, dtype=torch.float64)
        for _ in range(passes or self.passes):
            X = self.reads(x, z)
            z = self.cells.estimate(X)[1].reshape(z.shape)
        return z, X

    def errors(self, X, z, T):
        """Every cell's error (1, S, N): the outputs' own, the others' by the rule."""
        own = torch.zeros_like(z)
        own[..., :self.m] = T - z[..., :self.m]
        if self.rule == "quiet":
            own = torch.where(own.abs() < TOLERANCE, 0.0, own)
        slope = 1 - (z / self.cells.bound[1]) ** 2
        if self.rule == "requests":
            e = own
            for _ in range(self.passes - 1):  # requests travel back as far as signals came
                ask = self.cells.wish(X, e.reshape(1, -1))[..., self.n:]  # (1, S N, N)
                e = own + slope * ask.reshape(1, self.S, self.N, self.N).sum(2)
        elif self.rule in ("feedback", "recruit", "quiet"):
            e = own + slope * torch.einsum("snm,bsm->bsn", self.back, own[..., :self.m])
        elif self.rule == "compete":
            share = self.wins / self.wins.sum(1, keepdim=True)
            strength = (1.1 + z[0]) * (1 - share)
            strength[:, :self.m] = -1.0
            won = torch.nn.functional.one_hot(strength.argmax(1), self.N).to(z.dtype)
            self.wins += won
            e = 2 * won[None] - 1 - z
        else:
            e = own
        e[..., :self.m] = own[..., :self.m]
        return e

    def learn(self, x, T):
        """One step on inputs x (1, S, n) with targets T (1, S, m)."""
        z, X = self.settle(x)
        e = self.errors(X, z, T)
        gate = self.alive[None].clone()
        if self.rule == "fixed":
            gate[..., self.m:] = 0.0
        self.cells.step(X, (z + e).reshape(1, -1), gate.reshape(1, -1))
        if self.grows:
            self.recruit((e[0, :, :self.m] ** 2).amax(1))

    def recruit(self, miss):
        """Wake a sleeping cell in every pool whose outputs (squared errors `miss`) stay wrong."""
        self.miss += 0.01 * (miss - self.miss)
        self.wait += 1
        go = (self.wait >= PATIENCE) & (self.miss > LEVEL) & (self.alive.min(1).values == 0)
        chance = torch.rand(self.S, self.N, generator=self.gen) * (1 - self.alive)
        self.alive[torch.arange(self.S)[go], chance.argmax(1)[go]] = 1.0
        self.wait[go] = 0

    def solved(self, X, T, passes=None):
        """Which pools (S,) answer every pattern right by a margin."""
        z = self.settle(X[:, None].expand(-1, self.S, -1), passes)[0][..., :self.m]
        return ((z - T[:, None]).abs() < 0.5).all(-1).all(0)

    def circuit(self, X, T):
        """Cells (S,) left once every cell the solution survives without is silenced."""
        for c in range(self.m, self.N):
            self.alive[:, c] = 0.0
            self.alive[:, c] = (~self.solved(X, T)).to(self.alive.dtype)
        return self.alive.sum(1)


@torch.inference_mode()
def job(args):
    """One (study, task, rule, size) condition: per seed, steps to a lasting solution and its
    circuit. Size: cells (puzzles) or columns (depth)."""
    study, task, rule, size = args
    torch.set_num_threads(1)
    X, T = patterns(task)
    if study == "depth":
        pool = Soup(SEEDS, size * WIDTH, X.shape[1], T.shape[1], rule, strip(X.shape[1], size),
            PASSES + size - 1)
    else:
        pool = Soup(SEEDS, size, X.shape[1], T.shape[1], rule)
    since = torch.full((SEEDS,), -1)  # step from which the pool has stayed solved
    for t in range(STEPS):
        if t % CHECK == 0:
            ok = pool.solved(X, T)
            since = torch.where(ok, torch.where(since < 0, t, since), -1)
        pick = torch.randint(len(X), (SEEDS,), generator=pool.gen)
        noise = SIGMA * torch.randn(SEEDS, X.shape[1], generator=pool.gen, dtype=X.dtype)
        pool.learn((X[pick] + noise)[None], T[pick][None])
    ok = pool.solved(X, T)
    depth = sum((~pool.solved(X, T, p)).long() for p in range(1, pool.passes)) + 1
    awake = pool.alive.sum(1)
    cells = pool.circuit(X, T)
    rows = zip(*(v.tolist() for v in (ok, since, cells, depth, awake)))
    return dict(task=task, rule=rule, size=size, seeds=[dict(solved=o, since=s, circuit=c, passes=d,
        awake=n) for o, s, c, d, n in rows])


def table(rows):
    """Share of seeds solved; among them the median steps needed, the cells in the
    circuit (c), and the cells awake (a)."""
    for task, rule in dict.fromkeys((r["task"], r["rule"]) for r in rows):
        out = []
        for r in (r for r in rows if (r["task"], r["rule"]) == (task, rule)):
            good = [s for s in r["seeds"] if s["solved"]]
            mid = (lambda key: sorted(s[key] for s in good)[len(good) // 2]) if good else None
            out.append(f"{r['size']:>2}: {len(good) / len(r['seeds']):4.0%}" + (
                f" {mid('since'):>5} {mid('circuit'):>2.0f}c {mid('awake'):>2.0f}a" if good
                else " " * 14))
        print(f"{task:11}{rule:9}", " | ".join(out))


def main():
    """Every condition of a study in parallel."""
    study = sys.argv[1] if len(sys.argv) > 1 else "puzzles"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    if study == "depth":
        jobs = list(product([study], ("and", "xor", "parity 3"), RULES, COLUMNS))
    else:
        jobs = [(study, t, r, N) for t, r, N in product(TASKS, RULES, SIZES)
            if N > patterns(t)[1].shape[1]]  # at least one cell without a target
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    (ROOT / "results" / "estimator" / f"circuits-{study}.json").write_text(json.dumps(rows) + "\n")
    table(rows)


if __name__ == "__main__":
    main()
