"""Does a population that keeps copies of what worked do better when an old problem returns?

Three random puzzles of scripts/prune.py follow one another without notice, then the same three
again. CROWD random circuits learn; the worst is dropped every EVERY steps until STAY remain, then
the worst older than GRACE steps restarts (recruiting). Ways (WAYS), each with or without:
- keep: when the best circuit's recent error falls below what it ignores (its tolerance, squared)
  and no kept copy is that good, a copy of it is kept that no longer learns. Kept copies may answer.
- quick: the circuit that answers is the best of the last ~100 steps instead of ~500. Who is
  dropped, restarted, or copied still depends on ~500.

Scores: whether the answering circuit passes fresh tests, running freely without the truth, after
EARLY steps of a phase (early) and at its end (passes).

Usage: python scripts/returning.py [SEEDS] [WORKERS] -> results/estimator/returning.json
"""
import json
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np
import torch

from library import INPUTS, Plain, spread
from puzzles import LENGTH, TASKS, TESTS, stream
from runs import ROOT, SIGMA, lower_priority
from prune import solved


CROWD, STAY, SLOTS, PHASE, EVERY, GRACE, EARLY = 16, 8, 8, 5000, 300, 1500, 1000
WAYS = {  # circuits that stay, recruits, keeps copies, steps that count for who answers
    "all stay": (CROWD, False, False, 500), "recruit": (STAY, True, False, 500),
    "recruit, quick": (STAY, True, False, 100), "keep": (STAY, True, True, 500),
    "keep, quick": (STAY, True, True, 100)}
STATE = ("w", "b", "mask", "ear", "alive", "delay", "memory", "error", "seen", "age")
SEED = 3001


def freeze(crowd, i, j):
    """Slot j becomes a copy of circuit i that no longer learns."""
    for name in STATE:
        getattr(crowd, name)[j] = getattr(crowd, name)[i]
    for values in crowd.traits.values():
        values[j] = values[i]
    crowd.traits["eta"][j] = 0.0


@torch.inference_mode()
def run(args):
    """One way on one sequence: per phase, its puzzle, whether the answer passes the tests early and at
    the end, and the share answered by copies kept during the same puzzle and another."""
    (way, seed), M = args, CROWD + SLOTS
    torch.set_num_threads(1)
    stay, recruits, keeps, window = WAYS[way]
    rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    three = [str(t) for t in rng.choice(list(TASKS), 3, replace=False)]
    order = {t: rng.permutation(INPUTS) for t in three}
    crowd = Plain((INPUTS, 1, 1), [0] * M, side=1, gen=gen)
    learner = torch.arange(M) < CROWD
    live, quick, origin, out = learner.clone(), torch.ones(M), [None] * M, []
    answers = lambda: int(torch.where(live, quick + 1e6 * (crowd.age <= GRACE), torch.inf).argmin())

    for task in three * 2:
        (X, T), (Xt, Tt) = stream(task, PHASE, 1, rng), stream(task, LENGTH, TESTS, rng)
        X, Xt, by = spread(X, order[task]), spread(Xt, order[task]), []
        for t, (x, y) in enumerate(zip(X[:, 0, :, None, None], T.float()[..., None]), 1):
            lead = answers()
            z = crowd.learn(x + SIGMA * torch.randn(x.shape, generator=gen), 0, y)[:, 0, 0]
            quick += max(1 / window, 1 / t if not out else 0.0) * ((z - y.item()) ** 2 - quick)
            by.append(origin[lead])
            if t == EARLY:
                early = bool(solved(crowd, Xt, Tt)[answers()])
            if t % EVERY:
                continue

            # Every EVERY steps: keep a copy of the best, then drop or restart the worst
            score, crew, kept = crowd.score(), live & learner, live & ~learner
            best = int(torch.where(crew, score, torch.inf).argmin())
            good = crowd.traits["tol"][best] ** 2
            if keeps and score[best] < good and not (quick[kept] < good).any() and kept.sum() < SLOTS:
                j = CROWD + int(kept.sum())
                freeze(crowd, best, j)
                live[j], quick[j], origin[j] = True, quick[best], task
            old = crew & (crowd.age > GRACE)
            if crew.sum() > stay:
                live[torch.where(crew, score, -1.0).argmax()] = False
            elif recruits and old.sum() > 1:
                crowd.draw(torch.where(old, score, -1.0).argmax()[None])
        passes = bool(solved(crowd, Xt, Tt)[answers()])
        out.append(dict(task=task, early=early, passes=passes, own=float(np.mean([b == task for b in by])),
            other=float(np.mean([b not in (task, None) for b in by])), kept=int(live[CROWD:].sum())))
    return dict(way=way, seed=seed, phases=out)


def report(rows):
    """Means over the first and second visits, and the gain over recruiting alone, paired by seed."""
    keys = ("early", "passes", "own", "other")
    table = {way: np.array([[[p[k] for k in keys] for p in r["phases"]] for r in rows
        if r["way"] == way], float) for way in WAYS}  # (seeds, phases, keys)
    for visit, at in (("first", slice(0, 3)), ("second", slice(3, 6))):
        print(f"\n{visit + ' visit':16}", *(f"{k:>7}" for k in keys), "  early over recruit (s.e.)")
        for way, v in table.items():
            gain = (v - table["recruit"])[:, at, 0].mean(1)
            print(f"{way:16}", *(f"{m:7.3f}" for m in v[:, at].mean((0, 1))),
                f"  {gain.mean():+.3f} ({gain.std(ddof=1) / len(gain) ** 0.5:.3f})")
    print("\ncopies at the end", {way: float(np.mean([r["phases"][-1]["kept"] for r in rows
        if r["way"] == way])) for way in WAYS if WAYS[way][2]})


def main():
    """Every way on every sequence, in parallel."""
    seeds, workers = (int(v) for v in sys.argv[1:] + ["20", "10"][len(sys.argv) - 1:])
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(run, list(product(WAYS, range(SEED, SEED + seeds))), chunksize=1)
    (ROOT / "results" / "estimator" / "returning.json").write_text(json.dumps(rows) + "\n")
    report(rows)


if __name__ == "__main__":
    main()
