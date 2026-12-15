"""What each rule of a circuit adds: sign of use, renewal, and a fixed size with long delays.

Random circuits of scripts/crowd.py with rules switched off, on three kinds of test:
- puzzles: the twelve of scripts/prune.py. "One" is the share of single circuits that pass, "best of 8"
  when the one with the least error among eight answers.
- random: problems drawn by chance (scripts/problems.py), another one in every run.
- catch: paddle and ball predicted on a grid, as in scripts/prune.py.

Usage: python scripts/rules.py puzzles|random|catch [WORKERS] -> results/estimator/rules-<STUDY>.json
"""
import json
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np
import torch

import memory
import prune
from circuits import ROOT, SIGMA, lower_priority
from problems import INPUTS, answers, bits, combine, delay, function, logic, machine, signals, tests

from crowd import Crowd


OLD = dict(size=(6, 12), far=(1, 6))  # bounds before
WAYS = {"before": dict(signs=False, renew=0, bounds=OLD), "sign of use": dict(renew=0, bounds=OLD),
    "renewal": dict(signs=False, bounds=OLD), "both": dict(bounds=OLD),
    "size and delays": dict(signs=False, renew=0), "all": {}}
RANDOM = {  # problems on up to four inputs
    "logic 3": lambda rng: function((0, 1, 2), logic(3, rng)),
    "logic 4": lambda rng: function(range(4), logic(4, rng)),
    "logic of delays": lambda rng: combine(delay(0, int(rng.integers(3))), delay(1,
        int(rng.integers(1, 5))), rng),
    "machine 3": lambda rng: machine(3, rng)[0], "machine 4": lambda rng: machine(4, rng)[0]}
STEPS, CIRCUITS = 12000, 24
STUDIES = {"puzzles": (list(memory.TASKS), 2), "random": (list(RANDOM), 20), "catch": (["both"], 10)}
SEED = 12000


def random(name, seed, **rules):
    """Shares of circuits, and of groups of 8, that solve one random problem."""
    rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    p, X, Xt = RANDOM[name](rng), bits(STEPS, rng), tests(rng)
    T, Tt = (torch.tensor(signals(v)).float() for v in (answers(p, X), np.stack([answers(p, x)
        for x in Xt])))
    crowd = Crowd((INPUTS, 1, 1), [0] * CIRCUITS, side=1, gen=gen, **rules)
    for x, y in zip(torch.tensor(signals(X)).float(), T):
        noisy = x + SIGMA * torch.randn(x.shape, generator=gen)
        crowd.learn(noisy[:, None, None], 0, y[None, None, None])
    ok = prune.solved(crowd, torch.tensor(signals(Xt)).transpose(0, 1), Tt.T[..., None])
    ok, score = ok.reshape(-1, 8), crowd.score().reshape(-1, 8)
    return dict(one=float(ok.float().mean()), best8=prune.chosen(ok, score))


@torch.inference_mode()
def job(args):
    """One run."""
    study, way, name, seed = args
    torch.set_num_threads(1)
    run = dict(puzzles=prune.puzzles, random=random, catch=prune.catch)[study]
    return dict(way=way, name=name, seed=seed) | run(name, seed, **WAYS[way])


def main():
    """Every way on the same problems and seeds, in parallel."""
    study = sys.argv[1] if len(sys.argv) > 1 else "puzzles"
    names, seeds = STUDIES[study]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 10, initializer=lower_priority) as pool:
        rows = pool.map(job, product([study], WAYS, names, range(SEED, SEED + seeds)), chunksize=1)
    (ROOT / "results" / "estimator" / f"rules-{study}.json").write_text(json.dumps(rows) + "\n")
    for key in [k for k in rows[0] if k not in ("way", "name", "seed")]:
        print(f"{key:16}", *(f"{name:>15}" for name in names), "   mean")
        for way in WAYS:
            v = [np.mean([r[key] for r in rows if (r["way"], r["name"]) == (way, name)])
                for name in names]
            print(f"{way:16}", *(f"{x:15.2f}" for x in v), f"{np.mean(v):7.3f}")


if __name__ == "__main__":
    main()
