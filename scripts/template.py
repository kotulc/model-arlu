"""The minimal template: pools of bounded linear cells under fair local competition.

World: bumps on a ring of 32 pixels, each moving at its own speed (2 dynamics: ±1; 4: ±1, ±2),
redrawn with probability FLIP per frame; cells read one frame's patch, so motion is hidden and
only the choice of pool can tell it. Varied: the number of pools, branches per cell, and which
cells compete (`masked`: only those with a patch pixel above 0.5; `all`: every cell, no
threshold).

Readouts of the same pools:
- winner: the pool with the least recent error nearby.
- soft: all pools, weighted by exp(-error / running mean of the winners' error).
- layer: an estimator layer reading every pool's estimates, plain and times its routing weight,
  in the patch.
Scores on clean next frames, learning off: R² overall and where bumps of different speeds meet;
role: share of single-bump cells whose winner is the pool that most often serves that speed;
used: pools winning at least 5% of those cells.

Usage: python scripts/template.py [WORKERS] -> results/estimator/template.json
"""
import json
import os
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np

from local_pools import FLIP, OUT, RAD, SIGMA, r2
from suite import lower_priority

import torch

from arlu.layer import EstimatorLayer
from arlu.routed import Routed


P, TRAIN, TEST, SEEDS = 32, 20000, 3000, range(6)
SPEEDS = {2: (-1, 1), 4: (-2, -1, 1, 2)}
IDX = torch.as_tensor((np.arange(P)[:, None] + np.arange(-RAD, RAD + 1)) % P)


def world(rng, T, speeds, n=2):
    """Clean frames (T + 1, P) and labels (T, P): index of the speed of the bump nearby, -1
    none, -2 several speeds."""
    pos, v = rng.integers(P, size=n), rng.integers(len(speeds), size=n)
    F, lab = np.zeros((T + 1, P)), np.full((T, P), -1)
    for t in range(T + 1):
        v = np.where(rng.random(n) < FLIP, rng.integers(len(speeds), size=n), v)
        for j, x in zip((-1, 0, 1), (0.5, 1.0, 0.5)):
            np.add.at(F[t], (pos + j) % P, x)
        if t < T:
            for q, d in zip(pos, v):
                near = (q + np.arange(-RAD - 1, RAD + 2)) % P
                lab[t, near] = np.where(np.isin(lab[t, near], (-1, d)), d, -2)
        pos = (pos + np.take(speeds, v)) % P
    return np.minimum(F, 1.0), lab


def job(args):
    """One (dynamics, pools, branches, competing cells, seed) run."""
    dynamics, M, k, mask, seed = args
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(seed)
    pools = Routed(2 * RAD + 1, P, M, IDX, k=k, scale=0.5, gen=gen)
    top, level = EstimatorLayer(2 * M * (2 * RAD + 1), P, gen=gen), 0.1
    for learn, T, s in ((True, TRAIN, seed), (False, TEST, 1000 + seed)):
        rng = np.random.default_rng(s)
        F, lab = world(rng, T, SPEEDS[dynamics])
        O = torch.as_tensor(F + SIGMA * rng.standard_normal(F.shape))
        Z, win = {name: np.zeros((T, P)) for name in ("winner", "soft", "layer")}, np.zeros((T, P), int)
        for t in range(T):
            X = O[t][IDX]
            z, w = pools.estimate(X)
            best = pools.contest.seen.amin(0)
            soft = (-(pools.contest.seen - best) / level).softmax(0)
            Xt = torch.cat([z, w * z])[:, IDX].permute(1, 0, 2).reshape(1, P, -1)
            Z["winner"][t], Z["soft"][t] = (w * z).sum(0), (soft * z).sum(0)
            Z["layer"][t], win[t] = top.step(Xt, O[t + 1][None], float(learn))[0][0], w.argmax(0)
            level += 0.01 * learn * (float(best.mean()) - level)
            pools.observe(X, z, O[t + 1], (X.amax(-1) > 0.5).double() if mask == "masked" else
                None, learn)
    one = lab >= 0
    share = np.array([[(win[one] == m)[lab[one] == d].sum() for d in range(dynamics)]
        for m in range(M)]) / one.sum()
    return dict(dynamics=dynamics, pools=M, k=k, mask=mask, seed=seed,
        r2={n: r2(z, F[1:]) for n, z in Z.items()},
        meet={n: r2(z, F[1:], lab == -2) for n, z in Z.items()},
        role=float(share.max(1).sum()), used=int((share.sum(1) >= 0.05).sum()))


def main():
    """Every combination in parallel; print means (lowest seed)."""
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, os.cpu_count() // 2)
    kinds = list(product(SPEEDS, (1, 2, 4, 8), (1, 4), ("masked", "all")))
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(job, [(*kind, s) for kind in kinds for s in SEEDS], chunksize=1)
    (OUT / "template.json").write_text(json.dumps(rows) + "\n")
    for kind in kinds:
        pick = [r for r in rows if (r["dynamics"], r["pools"], r["k"], r["mask"]) == kind]
        show = {f"{a} {n}": [r[a][n] for r in pick] for a in ("r2", "meet") for n in pick[0][a]}
        show |= {a: [r[a] for r in pick] for a in ("role", "used")}
        print(*kind, {a: f"{np.mean(v):.2f} ({min(v):.2f})" for a, v in show.items()})


if __name__ == "__main__":
    main()
