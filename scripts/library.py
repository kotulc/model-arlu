"""Does a library of circuits that worked help new populations, on other puzzles or on the same?

The puzzles of scripts/prune.py that few random circuits solve: on the others anything wins, so
winning says nothing. Each has the same INPUTS inputs in random order, unused ones off.
- build: populations of CROWD random circuits per puzzle. The circuit with the least error joins the
  library if it passes the test.
- test: new populations for a puzzle, at random (chance) or drawn from the library, keeping ever
  more of each winner (KEPT): winners of the other puzzles, or of the puzzle itself with its inputs
  put in the same order (own). Circuits don't affect each other, so mixed populations are put
  together afterwards.

Usage: python scripts/library.py build|test [SEEDS] [WORKERS]
-> results/estimator/library-winners.pt, library-test.pt
"""
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np
import torch

import grow  # noqa: F401 (adds its puzzles to memory.TASKS)
from circuits import ROOT, SIGMA, lower_priority
from memory import LENGTH, TESTS, stream
from prune import solved

from crowd import Crowd


HARD = ("toggle", "count 3", "delay 3", "delay 5", "parity 4")
INPUTS, CROWD, STARTS, STEPS, CHECK = 4, 24, 4, 12000, 1000
KEPT = ("traits", "wiring", "born", "learned")  # each keeps what the one before does, and more
KINDS = [("chance", None), *product(("others", "own"), KEPT)]  # whose winners, and what is kept
BODY = ("mask", "ear", "delay", "alive")  # wiring, signs, delays, and cells
BUILD_SEED, TEST_SEED = 1001, 2001
OUT = ROOT / "results" / "estimator"


class Plain(Crowd):
    """A crowd on plain inputs: the same sums without patches, twice as fast."""

    def patches(self, Z, off=-1.0):
        """Patches of one pixel."""
        return Z.flatten(2)

    def sums(self, Z, w):
        """Weighted sums of one-pixel maps."""
        return (w @ Z.flatten(2)).reshape(len(Z), self.T, 1, 1)


def problem(task, seed):
    """A noiseless stream and test sequences of one puzzle, the order of its inputs, and generators."""
    rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    order = rng.permutation(INPUTS)
    (X, T), (Xt, Tt) = stream(task, STEPS, 1, rng), stream(task, LENGTH, TESTS, rng)
    X, Xt = (spread(v, order) for v in (X, Xt))
    return (X[:, 0, :, None, None], T.float()[:, 0, :, None, None]), (Xt, Tt), order, rng, gen


def spread(X, order):
    """Inputs (length, count, n) on INPUTS channels: input k at channel order[k], the others off."""
    wide = -torch.ones(*X.shape[:2], INPUTS)
    wide[..., order[:X.shape[-1]]] = X.float()
    return wide


def reorder(w, old, new):
    """Weights w (..., reads) with the inputs at channels `old` moved to channels `new`."""
    out = w.clone()
    for read in (0, INPUTS):  # the inputs now, and one step ago
        out[..., read + new] = w[..., read + old]
    return out


def genome(crowd, i, first):
    """All that can be kept of circuit i; `first` holds the weights at birth."""
    return dict(traits={k: float(v[i]) for k, v in crowd.traits.items()},
        body={k: getattr(crowd, k)[i].clone() for k in BODY}, first=first[i].clone(),
        w=crowd.w[i].clone(), b=crowd.b[i].clone())


def plant(crowd, i, g, kept):
    """Circuit i starts from genome g, keeping part of it; the rest is drawn anew."""
    wide, crowd.bounds = crowd.bounds, {k: (v, v) for k, v in g["traits"].items()}
    crowd.draw(torch.tensor([i]))
    crowd.bounds = wide
    if kept == "traits":
        return
    for name in BODY:
        getattr(crowd, name)[i] = g["body"][name]
    mask = crowd.mask[i]
    fresh = torch.randn(mask.shape, generator=crowd.gen) * g["traits"]["scale"]
    crowd.w[i] = fresh / mask.sum(1, keepdim=True).clamp(min=1.0) ** 0.5 * mask
    if kept == "born":
        crowd.w[i] = g["first"]
    if kept == "learned":
        crowd.w[i], crowd.b[i] = g["w"], g["b"]


def learn(crowd, x, y):
    """One step on inputs x, with noise, toward the answer y."""
    crowd.learn(x + SIGMA * torch.randn(x.shape, generator=crowd.gen), 0, y)


def build(task, seed):
    """The winner of one random population, or None if it fails the test."""
    (X, T), tests, order, _, gen = problem(task, seed)
    crowd = Plain((INPUTS, 1, 1), [0] * CROWD, side=1, gen=gen)
    first = crowd.w.clone()
    for x, y in zip(X, T):
        learn(crowd, x, y)
    best = int(crowd.score().argmin())
    won = bool(solved(crowd, *tests)[best])
    return dict(task=task, seed=seed, order=order, genome=genome(crowd, best, first) if won else None)


def test(task, seed):
    """Populations of every kind on one puzzle: per check, start, kind, and circuit, its recent error
    and whether it passes; and the puzzles the others' winners came from."""
    (X, T), tests, order, rng, gen = problem(task, seed)
    winners = [w for w in torch.load(OUT / "library-winners.pt", weights_only=False) if w["genome"]]
    shape, source = (STARTS, len(KINDS), CROWD), []
    crowd = Plain((INPUTS, 1, 1), [0] * int(np.prod(shape)), side=1, gen=gen)
    for s, whose in product(range(STARTS), ("others", "own")):
        some = [w for w in winners if (w["task"] == task) == (whose == "own")]
        team = [some[k] for k in rng.choice(len(some), CROWD, replace=len(some) < CROWD)]
        if whose == "others":
            source.append([w["task"] for w in team])
        for kept, (m, w) in product(KEPT, enumerate(team)):  # the same winners for every kind
            g = w["genome"]
            if whose == "own":
                g = g | {k: reorder(g[k], w["order"], order) for k in ("first", "w")}
            at = np.ravel_multi_index((s, KINDS.index((whose, kept)), m), shape)
            plant(crowd, int(at), g, kept)

    ok, error = [], []
    for t in range(STEPS + 1):
        if t % CHECK == 0:
            ok.append(solved(crowd, *tests).reshape(shape).numpy())
            error.append(crowd.score().reshape(shape).numpy().astype(np.float16))
        if t < STEPS:
            learn(crowd, X[t], T[t])
    return dict(task=task, seed=seed, ok=np.array(ok), error=np.array(error), source=source)


@torch.inference_mode()
def job(args):
    """One run of a study."""
    torch.set_num_threads(1)
    study, *rest = args
    return dict(build=build, test=test)[study](*rest)


def passes(row, kind, size):
    """Share of passes per check: of single circuits of a kind ("one"), or of populations of it, whole
    ("all") or with every second circuit at random ("half")."""
    ok, error = (row[k].astype(float) for k in ("ok", "error"))  # (checks, starts, kinds, circuits)
    k, half = KINDS.index(kind), CROWD // 2
    if size == "one":
        return ok[:, :, k].mean((1, 2))
    o, e = (v[:, :, k] if size == "all" else np.concatenate([v[:, :, k, :half], v[:, :, 0, :half]], -1)
        for v in (ok, error))
    return np.take_along_axis(o, e.argmin(-1)[..., None], -1).mean((1, 2))


def report(rows):
    """Per puzzle, passes over the whole run and at its end, and the gain over chance."""
    tasks = [np.array([r["task"] == t for r in rows]) for t in HARD]
    print(f"{'':28}", *(f"{t:>11}" for t in HARD), f"{'mean':>11}   gain (s.e. over runs)")
    for size in ("one", "all", "half"):
        chance = np.array([passes(r, KINDS[0], "one" if size == "one" else "all") for r in rows])
        for kind in KINDS[size == "half":]:
            runs = np.array([passes(r, kind, size) for r in rows])  # (runs, checks)
            gain = (runs - chance).mean(1)
            print(f"{size:5}{kind[0]:8}{kind[1] or '':15}", *(f"{runs[t].mean():5.2f} "
                f"{runs[t, -1].mean():5.2f}" for t in tasks), f"{runs.mean():5.2f} "
                f"{runs[:, -1].mean():5.2f}   {gain.mean():+.3f} ({gain.std() / len(gain) ** 0.5:.3f})")


def transfer(rows, kept):
    """Passes at the end, over chance, of single circuits from one puzzle (rows) on another."""
    print(f"\nothers {kept}, by the puzzle they won")
    for source in HARD:
        cells = []
        for task in HARD:
            some = [r for r in rows if r["task"] == task]
            ok = np.array([r["ok"][-1] for r in some])  # (runs, starts, kinds, circuits)
            mine = np.array([r["source"] for r in some]) == source
            gain = ok[:, :, KINDS.index(("others", kept))][mine].mean() - ok[:, :, 0].mean()
            cells.append(f"{'' if task == source else f'{gain:+.2f}':>11}")
        print(f"{source:28}", *cells)


def main():
    """Every run of a study in parallel."""
    study, seeds, workers = sys.argv[1:] + ["10", "10"][len(sys.argv) - 2:]
    first = BUILD_SEED if study == "build" else TEST_SEED
    with Pool(int(workers), initializer=lower_priority) as pool:
        rows = pool.map(job, list(product([study], HARD, range(first, first + int(seeds)))),
            chunksize=1)
    if study == "build":
        torch.save(rows, OUT / "library-winners.pt")
        won = [r["task"] for r in rows if r["genome"]]
        print(*(f"{t} {won.count(t)}" for t in HARD), sep=" · ")
    else:
        torch.save(rows, OUT / "library-test.pt")
        report(rows)
        for kept in KEPT:
            transfer(rows, kept)


if __name__ == "__main__":
    main()
