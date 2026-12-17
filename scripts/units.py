"""The base unit (arlu/unit.py) on the twelve puzzles: same streams, noise, and free-running tests as
scripts/recipe.py and scripts/baselines.py.

Usage: python scripts/units.py [SIZE] [WORKERS] [TASK] -> results/estimator/units-<SIZE>.json
"""
import json
import sys
from copy import deepcopy
from itertools import product
from multiprocessing import Pool

import numpy as np

from puzzles import LENGTH, SKIP, TASKS, TESTS, stream
from recipe import PUZZLE_STEPS, SEED
from runs import ROOT, SIGMA, lower_priority

from arlu.unit import Units


SIZE, SEEDS = 24, 20  # units, starts per puzzle


def passed(u, Xt, Tt):
    """Whether every test (steps, tests, n) is answered right, running freely from an empty memory."""
    for i in range(Xt.shape[1]):
        twin = deepcopy(u)
        twin.rest()
        Z = np.array([twin.step(x)[0] for x in Xt[:, i]])
        if (np.abs(Z - Tt[:, i, 0])[SKIP:] >= 0.5).any():
            return 0.0
    return 1.0


def job(args):
    """One start of one puzzle."""
    size, task, seed = args
    rng = np.random.default_rng(seed)
    (X, T), (Xt, Tt) = (stream(task, *s, rng) for s in ((PUZZLE_STEPS, 1), (LENGTH, TESTS)))
    X, T, Xt, Tt = (v.numpy() for v in (X, T, Xt, Tt))
    X = X + SIGMA * rng.standard_normal(X.shape)
    u = Units(X.shape[2], 1, size, seed)
    for x, y in zip(X[:, 0], T[:, 0]):
        u.step(x)
        u.correct(y)
    return dict(case=task, seed=seed, passed=passed(u, Xt, Tt))


def main():
    """Every puzzle and seed in parallel, and the means."""
    args = sys.argv[1:] + [None] * 3
    size, tasks = int(args[0] or SIZE), [args[2]] if args[2] else list(TASKS)
    jobs = list(product([size], tasks, range(SEED, SEED + SEEDS)))
    with Pool(int(args[1] or 10), initializer=lower_priority) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    (ROOT / "results" / "estimator" / f"units-{size}.json").write_text(json.dumps(rows) + "\n")
    for task in tasks + ["all"]:
        some = [r["passed"] for r in rows if task in (r["case"], "all")]
        print(f"{task:10} {np.mean(some):.2f}")


if __name__ == "__main__":
    main()
