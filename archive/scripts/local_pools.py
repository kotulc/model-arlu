"""Can pools organize around different local dynamics present at the same time?

World: bumps on a ring move +1 or -1 pixel per frame, each flipping with probability FLIP, so
both dynamics are present at once in different places and bumps cross. Pools have identical
rules and start from random weights; cells read local patches of this frame, or of this and the
previous one (motion visible).

Which pool learns and predicts at a cell:
- single: one pool with the branches of all POOLS pools (matched compute).
- label: the true direction of the nearest bump (upper reference).
- shuffled: the fair rule's evidence, read half a ring away (routing without meaning).
- error: least recent local squared error; the winner learns.
- fair: the same, but to learn, a pool's error is scaled by its lifetime share of wins, so one
  pool can't take everything (frequency-sensitive competition); predictions use plain error.
- likelihood: recent local negative log likelihood e² / v + log v, v the pool's own error
  variance; each pool learns and predicts by its responsibility (softmax).
Evidence is summed over a cell's patch and fades by MEMORY per frame; predictions use evidence up
to the last frame only. Cells without a bump nearby learn in every pool.

Phases: train mixed; train with only rightward bumps (absence of one dynamic); after each, test
mixed with learning off.
Scores on clean next frames: R², overall and where opposite bumps meet; role, how often routing
picks the pool that stands for the local direction (best matching of pools to directions, fixed
after the first phase).

Usage: python scripts/local_pools.py [WORKERS] -> results/estimator/local-pools.json
       python scripts/local_pools.py cost -> local-pools-cost.json (time per frame and pixel)
"""
import json
import os
import sys
import time
from itertools import product
from multiprocessing import Pool

import numpy as np

from suite import ROOT, lower_priority  # first: limits threads, finds the repo

import torch

from arlu.bank import Bank


OUT = ROOT / "results" / "estimator"
RAD, FLIP, SIGMA, MEMORY, RATE, FLOOR = 2, 0.02, 0.1, 0.5, 0.01, 0.01
TRAIN, ABSENT, TEST, POOLS = 15000, 5000, 3000, 2
RULES = ("single", "label", "shuffled", "error", "likelihood", "fair")
READS, SEEDS = (1, 2), range(10)


def world(rng, T, P, only=None):
    """Clean frames (T + 1, P) and per-cell labels (T, P): 0 left, 1 right, -1 no bump near, 2
    both near. One bump per 16 pixels; `only` fixes every direction."""
    n = max(2, P // 16)
    pos, v = rng.integers(P, size=n), rng.choice([-1, 1], n)
    F, lab = np.zeros((T + 1, P)), np.full((T, P), -1)
    for t in range(T + 1):
        v = np.where(rng.random(n) < FLIP, -v, v) if only is None else np.full(n, only)
        for j, x in zip((-1, 0, 1), (0.5, 1.0, 0.5)):
            np.add.at(F[t], (pos + j) % P, x)
        if t < T:
            near = np.zeros((2, P), bool)
            for q, d in zip(pos, v):
                near[int(d > 0), (q + np.arange(-RAD - 1, RAD + 2)) % P] = True
            lab[t] = np.select([near.all(0), near[0], near[1]], [2, 0, 1], -1)
        pos = (pos + v) % P
    return np.minimum(F, 1.0), lab


class Pools:
    """A bank of pools routed locally by one rule."""

    def __init__(self, rule, reads, P, seed):
        self.rule, self.reads, self.P, self.K = rule, reads, P, 1 if rule == "single" else POOLS
        self.idx = torch.as_tensor((np.arange(P)[:, None] + np.arange(-RAD, RAD + 1)) % P)
        self.bank = Bank((2 * RAD + 1) * reads, P, self.K, rng=np.random.default_rng(seed),
            k=4 * POOLS // self.K, gen=torch.Generator().manual_seed(seed))
        self.var = torch.full((self.K,), 0.1, dtype=torch.float64)
        self.seen = torch.zeros(self.K, P, dtype=torch.float64)  # fading evidence against a pool
        self.wins = torch.ones(self.K, dtype=torch.float64)  # cells won over its lifetime

    def weights(self, seen, lab):
        """Weight of each pool at each cell (K, P), from evidence (or the labels)."""
        if self.rule == "single":
            return torch.ones(1, self.P, dtype=torch.float64)
        if self.rule == "label":
            lab = torch.as_tensor(lab)
            return torch.stack([torch.where(lab == k, 1.0, torch.where(lab == 1 - k, 0.0, 0.5))
                for k in range(self.K)]).double()
        if self.rule == "likelihood":
            return (-0.5 * seen).softmax(0)
        if self.rule == "shuffled":
            seen = seen.roll(self.P // 2, 1)
        return torch.nn.functional.one_hot(seen.argmin(0), self.K).T.double()

    def step(self, last, o, o_next, lab, learn):
        """Predict the next frame, then observe it; returns the estimate and routing weights."""
        X = torch.cat([o[self.idx], last[self.idx]][:self.reads], 1)[None]
        z = self.bank.estimate(X, range(self.K))[0]
        w = self.weights(self.seen, lab)
        e2, near = (z - o_next) ** 2, (X[0].amax(-1) > 0.5).double()
        cost = (e2 / self.var[:, None] + self.var.log()[:, None] if self.rule == "likelihood"
            else e2)
        self.seen = MEMORY * self.seen + (cost * near)[:, self.idx].sum(-1)
        if learn:
            fair = self.rule in ("fair", "shuffled")
            share = (self.wins / self.wins.sum())[:, None] if fair else 1.0
            r = self.weights(self.seen * share, lab)
            self.wins += (r * near).sum(1)
            self.bank.step(X, o_next[None, None], torch.where(near > 0, r, 1.0)[None])
            m = r * near
            self.var += RATE * (m * (e2 - self.var[:, None])).sum(1) / m.sum(1).clamp(min=1)
            self.var.clamp_(min=FLOOR)
        return (w * z).sum(0), w


def phase(pools, rng, T, learn, only=None):
    """Run one phase; returns estimates, clean targets, labels, and weights on pool 1."""
    F, lab = world(rng, T, pools.P, only)
    O = torch.as_tensor(F + SIGMA * rng.standard_normal(F.shape))
    Z, W = np.zeros((T, pools.P)), np.zeros((T, pools.P))
    for t in range(1, T):
        z, w = pools.step(O[t - 1], O[t], O[t + 1], lab[t], learn)
        Z[t], W[t] = z.numpy(), w[-1].numpy()
    return Z[1:], F[2:], lab[1:], W[1:]


def r2(Z, F, where=None):
    """Explained variance of the clean frames, over the cells `where`."""
    where = np.ones_like(F, bool) if where is None else where
    return float(1 - ((Z - F)[where] ** 2).mean() / F[where].var())


def job(args):
    """One (rule, reads, seed) run through training, absence, and the two tests."""
    rule, reads, seed = args
    torch.set_num_threads(1)
    rng, pools, out, sign = np.random.default_rng(seed), Pools(rule, reads, 32, seed), {}, None
    for name, T, only in (("mixed", TRAIN, None), ("absent", ABSENT, 1)):
        phase(pools, rng, T, True, only)
        Z, F, lab, W = phase(pools, np.random.default_rng(1000 + seed), TEST, False)
        one = (lab == 0) | (lab == 1)
        match = float(((W > 0.5) == (lab == 1))[one].mean())
        sign = match >= 0.5 if sign is None else sign
        out[name] = dict(r2=r2(Z, F), meet=r2(Z, F, lab == 2), left=r2(Z, F, lab == 0),
            right=r2(Z, F, lab == 1), role=match if sign else 1 - match)
    return dict(rule=rule, reads=reads, seed=seed, **out)


def cost():
    """Milliseconds per frame and microseconds per pixel as the field grows."""
    torch.set_num_threads(1)
    rows = []
    for rule, P in product(("single", "fair"), (32, 128, 512, 2048, 8192)):
        pools = Pools(rule, 2, P, 0)
        o = torch.rand(3, P, dtype=torch.float64)
        t = time.perf_counter()
        for _ in range(50):
            pools.step(*o, np.zeros(P), True)
        ms = (time.perf_counter() - t) * 20
        rows.append(dict(rule=rule, P=P, ms=ms, us_pixel=1000 * ms / P))
        print(rows[-1])
    (OUT / "local-pools-cost.json").write_text(json.dumps(rows) + "\n")


def main():
    """Every rule and read, in parallel."""
    if sys.argv[1:] == ["cost"]:
        return cost()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, os.cpu_count() // 2)
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(job, list(product(RULES, READS, SEEDS)), chunksize=1)
    (OUT / "local-pools.json").write_text(json.dumps(rows) + "\n")
    for reads, rule in product(READS, RULES):
        pick = [r for r in rows if (r["rule"], r["reads"]) == (rule, reads)]
        for name in ("mixed", "absent"):
            print(f"reads {reads} {rule:10} {name:6}", {k: f"{np.mean(v):.2f} ({min(v):.2f})"
                for k in pick[0][name] for v in [[r[name][k] for r in pick]]})


if __name__ == "__main__":
    main()
