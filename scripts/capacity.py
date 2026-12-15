"""Learning capacity of one v3 cell: how well it tells learned random patterns from new ones.

Usage: python scripts/capacity.py PART [WORKERS]   (PART: curve, spacing, delay, overlap, interference,
context, cells; WORKERS defaults to half the cores). Writes results/v3-capacity/PART.json. See docs/archive/studies/v3-capacity.md.
"""
import json
import os
import subprocess
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

# One math-library thread per worker: parallelism comes from the pool, not from numpy
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arlu.model import Params, State, step  # noqa: E402


H = 0.01                 # timestep (s)
ON, GAP = 2.0, 8.0       # presentation and gap (s)
EXPOSURES = 3            # presentations of each pattern in training
PROBES = 200             # most learned and new patterns probed per case
DRIVE0 = 2.0             # starting drive of a new pattern, excluding the bias
KS = (1, 2, 5, 10, 20, 50, 100, 200, 500)
OUT = ROOT / "results" / "v3-capacity"


# Patterns

def patterns(rng, count, n, k):
    """`count` random binary patterns of n inputs with k on."""
    X = np.zeros((count, n))
    for row in X:
        row[rng.choice(n, k, replace=False)] = 1.0
    return X


def unseen(rng, count, n, k, learned):
    """Up to `count` random patterns that differ from every learned one (fewer if the space of
    n-choose-k patterns runs out)."""
    seen, out = {x.tobytes() for x in learned}, []
    for _ in range(50 * count):
        x = patterns(rng, 1, n, k)[0]
        if x.tobytes() not in seen:
            seen.add(x.tobytes())
            out.append(x)
            if len(out) == count:
                break
    return np.array(out).reshape(-1, n)


def variants(rng, proto, count, q):
    """`count` members of a family: each moves a share q of the prototype's on inputs."""
    on, off = np.flatnonzero(proto), np.flatnonzero(proto == 0)
    out = np.repeat(proto[None], count, axis=0)
    moves = int(round(q * len(on)))
    for row in out:
        row[rng.choice(on, moves, replace=False)] = 0.0
        row[rng.choice(off, moves, replace=False)] = 1.0
    return out


# Running and probing

def hold(state, x, seconds, P):
    """Run input x for `seconds`; return the final state and the activation per step."""
    y = np.empty(int(round(seconds / H)))
    for j in range(len(y)):
        state, snap = step(state, x, 0.0, P, H)
        y[j] = snap["y"]
    return state, y


def response(y):
    """Share of a probe spent firing, ties broken by latency to the first firing."""
    first = np.argmax(y) if y.any() else len(y)
    return y.mean() + 1e-3 * (1 - first / len(y))


def present(state, X, P, rng, context=None, gap=GAP):
    """Show each pattern once in random order, `gap` s apart (with a context input added to the
    first half of X, if given); return the state and responses in X's order."""
    blank, out = np.zeros(X.shape[1]), np.empty(len(X))
    for i in rng.permutation(len(X)):
        x = X[i] if context is None or i >= len(X) // 2 else np.maximum(X[i], context)
        state, y = hold(state, x, ON, P)
        out[i] = response(y)
        state, _ = hold(state, blank, gap, P)
    return state, out


def train(state, X, P, rng, context=None, gap=GAP, exposures=EXPOSURES):
    """Show every pattern `exposures` times, in a new random order each round."""
    for _ in range(exposures):
        state, _ = present(state, X, P, rng, context, gap)
    return state


def frozen(state, X, P):
    """Responses of copies of `state` to each pattern: probes do not change the cell."""
    return np.array([response(hold(state, x, ON, P)[1]) for x in X[:PROBES]])


def auc(high, low):
    """ROC AUC that a `high` response exceeds a `low` one (0.5 = chance, None if empty)."""
    if not len(high) or not len(low):
        return None
    high, low = np.asarray(high)[:, None], np.asarray(low)[None, :]
    return float((high > low).mean() + 0.5 * (high == low).mean())


def score(state, old, new, P, tag=""):
    """Frozen AUC (new above learned) and mean responses."""
    a, b = frozen(state, old, P), frozen(state, new, P)
    return {f"auc{tag}": auc(b, a), f"old{tag}": float(a.mean()),
        f"new{tag}": float(b.mean()) if len(b) else None}


def start(n, k):
    """Rested cell whose weights give a new pattern of k inputs the drive DRIVE0."""
    return State.rest(np.full(n, min(1.0, DRIVE0 / k)))


# Parts: each returns metrics for one case

def curve(rng, n, k, P, spec):
    """Learn K patterns; frozen probes right after training and after 10 min of silence."""
    old = patterns(rng, spec["K"], n, k)
    new = unseen(rng, min(spec["K"], PROBES), n, k, old)
    state, row = train(start(n, k), old, P, rng), dict(n_new=len(new))
    for delay, wait in ((0, 0), (600, 600)):
        state, _ = hold(state, np.zeros(n), wait, P)
        row.update(score(state, old, new, P, f"_{delay}"))
    return row


def spacing(rng, n, k, P, spec):
    """Learn K patterns with a given gap between presentations and number of exposures."""
    old = patterns(rng, spec["K"], n, k)
    new = unseen(rng, PROBES, n, k, old)
    state = train(start(n, k), old, P, rng, gap=spec["gap"], exposures=spec["exposures"])
    state, _ = hold(state, np.zeros(n), 600, P)
    return score(state, old, new, P)


def delay(rng, n, k, P, spec):
    """Frozen probes after growing delays, then one live sequence of probes with learning on."""
    old = patterns(rng, spec["K"], n, k)
    new = unseen(rng, min(spec["K"], PROBES), n, k, old)
    state, row, waited = train(start(n, k), old, P, rng), {}, 0
    for wait in (0, 60, 600, 3600):
        state, _ = hold(state, np.zeros(n), wait - waited, P)
        waited = wait
        row.update(score(state, old, new, P, f"_{wait}"))

    # Live: learned and new probes interleaved on one cell; AUC in each half of the sequence
    m = min(len(old), len(new), PROBES)
    X = np.concatenate([old[:m], new[:m]])
    order = rng.permutation(2 * m)
    _, out = present(state, X[order], P, rng)
    is_new = order >= m
    for half, part in (("first", slice(0, m)), ("second", slice(m, 2 * m))):
        o, nw = out[part][~is_new[part]], out[part][is_new[part]]
        row[f"live_{half}"] = auc(nw, o)
    return row


def overlap(rng, n, k, P, spec):
    """Learn K members of 5 families; probe new members of the same families and of new ones."""
    protos = patterns(rng, 10, n, k)
    q, per = spec["q"], spec["K"] // 5
    old = np.concatenate([variants(rng, p, per, q) for p in protos[:5]])
    kin = np.concatenate([variants(rng, p, max(1, PROBES // 10), q) for p in protos[:5]])
    alien = np.concatenate([variants(rng, p, max(1, PROBES // 10), q) for p in protos[5:]])
    state, _ = hold(train(start(n, k), old, P, rng), np.zeros(n), 600, P)
    a, b, c = frozen(state, old, P), frozen(state, kin, P), frozen(state, alien, P)
    return dict(auc_kin=auc(b, a), auc_alien=auc(c, a), old=float(a.mean()),
        kin=float(b.mean()), alien=float(c.mean()))


def interference(rng, n, k, P, spec):
    """Learn A then B: test A before and after B (retroactive) and B against B learned alone
    (proactive)."""
    K = spec["K"]
    A, B = patterns(rng, K, n, k), patterns(rng, K, n, k)
    new = unseen(rng, min(K, PROBES), n, k, np.concatenate([A, B]))
    blank = np.zeros(n)
    state, _ = hold(train(start(n, k), A, P, rng), blank, 600, P)
    row = {key + "_A_before": v for key, v in score(state, A, new, P).items()}
    state, _ = hold(train(state, B, P, rng), blank, 600, P)
    row.update({key + "_A_after": v for key, v in score(state, A, new, P).items()})
    row.update({key + "_B_after_A": v for key, v in score(state, B, new, P).items()})
    alone, _ = hold(train(start(n, k), B, P, rng), blank, 600, P)
    row.update({key + "_B_alone": v for key, v in score(alone, B, new, P).items()})
    return row


def context(rng, n, k, P, spec):
    """Learn K patterns, half shown with a fixed context input; tested alone."""
    K = spec["K"]
    old = patterns(rng, K, n, k)
    ctx = patterns(rng, 1, n, max(1, n // 10))[0]
    new = unseen(rng, min(K, PROBES), n, k, old)
    state, _ = hold(train(start(n, k), old, P, rng, ctx), np.zeros(n), 600, P)
    paired, alone, fresh = (frozen(state, X, P) for X in (old[:K // 2], old[K // 2:], new))
    return dict(auc_select=auc(alone, paired), paired=float(paired.mean()),
        alone=float(alone.mean()), new=float(fresh.mean()), auc_paired=auc(fresh, paired),
        auc_alone=auc(fresh, alone))


def cells(rng, n, k, P, spec):
    """A random cell: the curve after 10 min of silence."""
    old = patterns(rng, spec["K"], n, k)
    new = unseen(rng, min(spec["K"], PROBES), n, k, old)
    state, _ = hold(train(start(n, k), old, P, rng), np.zeros(n), 600, P)
    return score(state, old, new, P)


PARTS = dict(curve=curve, spacing=spacing, delay=delay, overlap=overlap, interference=interference,
    context=context, cells=cells)


def random_cell(seed):
    """Rates and beta log-uniform within x/÷2 of the defaults; b log-uniform in [1/6, 1.2]."""
    rng, D = np.random.default_rng(1000 + seed), Params.load().to_dict()
    cell = {key: D[key] * 2 ** rng.uniform(-1, 1) for key in ("rho", "c_a", "tau", "beta")}
    return dict(cell, b=float((1 / 6) * 7.2 ** rng.uniform()))


def grid(part):
    """Case specs for one part of the study."""
    cases = []
    if part == "curve":
        for n, f, K, s in product((10, 100, 1000), (0.05, 0.1, 0.2, 0.5), KS, range(5)):
            if K <= 5 * n:
                cases.append(dict(n=n, size=f, K=K, seed=s))
        for f, K, s in product((0.1, 0.5), KS, range(3)):
            cases.append(dict(n=100, size=f, K=K, seed=s, params=dict(tau=1e9)))
    elif part == "spacing":
        for n, K, gap, e, s in product((10, 100, 1000), (1, 5), (8, 20, 50, 100, 200), (3, 10),
                range(5)):
            cases.append(dict(n=n, size=0.1, K=K, gap=gap, exposures=e, seed=s))
    elif part == "delay":
        for n, f, K, s in product((10, 100, 1000), (0.1, 0.5), (5, 50, 200), range(5)):
            if K <= 5 * n:
                cases.append(dict(n=n, size=f, K=K, seed=s))
    elif part == "overlap":
        for n, q, K, s in product((100, 1000), (0.1, 0.3, 0.5), (10, 50, 200), range(5)):
            cases.append(dict(n=n, size=0.1, q=q, K=K, seed=s))
    elif part in ("interference", "context"):
        for n, f, K, s in product((10, 100, 1000), (0.1, 0.5), (10, 50, 200), range(5)):
            if K <= 5 * n:
                cases.append(dict(n=n, size=f, K=K, seed=s))
    elif part == "cells":
        for c, n, K in product(range(60), (10, 100, 1000), (10, 50, 200)):
            if K <= 5 * n:
                cases.append(dict(n=n, size=0.1, K=K, seed=c, params=random_cell(c)))
    else:
        raise SystemExit(f"unknown part {part}")
    return [dict(spec, part=part) for spec in cases]


def case(spec):
    """Run one case spec; returns the spec with its metrics."""
    rng = np.random.default_rng(spec["seed"])
    n, k = spec["n"], max(1, int(round(spec["size"] * spec["n"])))
    P = Params.load(**spec.get("params", {}))
    return dict(spec, k=k, **PARTS[spec["part"]](rng, n, k, P, spec))


def lower_priority():
    """Run a worker below normal priority, so interactive programs stay responsive."""
    if sys.platform == "win32":
        import ctypes
        BELOW_NORMAL = 0x4000
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),
            BELOW_NORMAL)
    else:
        os.nice(10)


def main():
    """Run one part in parallel, largest cases first, and save the rows."""
    part = sys.argv[1] if len(sys.argv) > 1 else "curve"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, os.cpu_count() // 2)
    cases = sorted(grid(part), key=lambda c: -c["n"] * c["K"] * c.get("exposures", 3))
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(case, cases, chunksize=1)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
        capture_output=True, text=True).stdout.strip()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(commit=commit, params=Params.load().to_dict(), h=H, on=ON, gap=GAP,
        exposures=EXPOSURES, drive0=DRIVE0, probes=PROBES)
    (OUT / f"{part}.json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    print(f"{len(rows)} cases -> {OUT / f'{part}.json'}")


if __name__ == "__main__":
    main()
