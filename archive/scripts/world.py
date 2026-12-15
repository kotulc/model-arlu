"""World-model benchmark: a population of estimator cells predicts the next frame of a 1-D pixel
world from noisy observations, and fires on surprise.

World: a ring of P pixels in [0, 1]. Tasks:
- shift: bumps move ±1 pixel per frame (direction flips with probability FLIP); solvable by a
  linear map from two frames.
- action: one bump moves by an action in {-1, 0, +1}, part of the input; needs a conjunction of
  action and position (not linear in the inputs).
- echo: a driver bump moves ±1, flipping with probability ECHO_FLIP; an echo bump on the
  opposite side of the ring follows the driver one frame late. The echo's next position is
  readable half a ring away, not locally (long-range structure).
Observations add zero-mean Gaussian noise (sigma per block of BLOCK frames, drawn from a range or
fixed); targets are the next noisy observation; scores use the clean next frame.

Cell i reads a patch of radius RAD around pixel i, plus by wiring:
- local: the patch of the previous frame too.
- recurrent: the patch of last frame's estimates (its neighbours' predictions).
- single: the action, one-hot.
- gated: no action input; one pool per action, only the acting pool estimates and learns.

Usage: python scripts/world.py [WORKERS] [NAME]. Writes results/estimator/NAME.json (default
world).
"""
import json
import os
import sys
from dataclasses import astuple, replace
from itertools import product
from multiprocessing import Pool
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arlu import estimator  # noqa: E402
from capacity import lower_priority  # noqa: E402
from compare_cells import clean  # noqa: E402


P, RAD, H = 32, 2, 0.1            # pixels, patch radius, seconds per frame
TRAIN, TEST = 20000, 2000         # frames
BLOCK, FLIP, OBJECTS, ECHO_FLIP = 200, 0.02, 3, 0.2
BUMP, WIDE = np.array([0.5, 1.0, 0.5]), np.ones(5)
OUT = ROOT / "results" / "estimator"

# Surprise thresholds, in calibrated error spreads
VARIANTS = {f"theta {k}": dict(theta=k) for k in (1.5, 2.0, 3.0)}
NOISE = {"fixed 0.1": (0.1, 0.1), "varied 0-0.3": (0.0, 0.3)}
WIRING = {"shift": ("local", "recurrent"), "action": ("single", "gated")}


# World

def render(pos, shape=BUMP):
    """Frames (T, P) with one bump of `shape` centred at each position (T, K); overlaps add,
    clipped to 1."""
    F = np.zeros((len(pos), P))
    for j, v in enumerate(shape):
        idx = (pos + j - len(shape) // 2) % P
        np.add.at(F, (np.arange(len(pos))[:, None], idx), v)
    return np.minimum(F, 1.0)


def shift(rng, T, speed=1, shape=BUMP, track=False):
    """Bumps moving at ±speed pixels per frame, direction flipping now and then. Returns clean
    frames (T + 1, P) and no actions, or with `track` each bump's position and its velocity to
    the next frame (T + 1, OBJECTS)."""
    pos, v = rng.integers(P, size=OBJECTS), rng.choice([-speed, speed], OBJECTS)
    out, vel = np.empty((T + 1, OBJECTS), int), np.empty((T + 1, OBJECTS), int)
    for t in range(T + 1):
        out[t] = pos
        v = np.where(rng.random(OBJECTS) < FLIP, -v, v)
        vel[t], pos = v, (pos + v) % P
    return render(out, shape), ((out, vel) if track else None)


def action(rng, T, speed=1, shape=BUMP, switch=0.3):
    """One bump moved by actions in {-1, 0, 1} (redrawn with probability `switch` per frame), speed
    pixels per step. Returns clean frames (T + 1, P) and the action index per frame (T,)."""
    a, pos, acts, out = 1, rng.integers(P), np.empty(T, int), np.empty((T + 1, 1), int)
    for t in range(T):
        out[t] = pos
        a = rng.integers(3) if rng.random() < switch else a
        acts[t], pos = a, (pos + speed * (a - 1)) % P
    out[T] = pos
    return render(out, shape), acts


def echo(rng, T, speed=1, shape=BUMP):
    """A driver bump at ±speed per frame (flipping with probability ECHO_FLIP) and its echo half
    a ring away, one frame behind. Returns clean frames (T + 1, P) and no actions."""
    d, v, out = rng.integers(P), rng.choice([-speed, speed]), np.empty((T + 1, 2), int)
    last = d
    for t in range(T + 1):
        out[t] = d, (last + P // 2) % P
        v = -v if rng.random() < ECHO_FLIP else v
        last, d = d, (d + v) % P
    return render(out, shape), None


def observe(rng, F, sigma):
    """Noisy observations: zero-mean Gaussian noise with sigma per block, from (lo, hi)."""
    lo, hi = sigma
    s = np.repeat(rng.uniform(lo, hi, -(-len(F) // BLOCK)), BLOCK)[:len(F)]
    return F + s[:, None] * rng.standard_normal(F.shape)


# Cells

def patch(v):
    """Each pixel's neighbourhood of radius RAD on the ring: (P, 2 RAD + 1)."""
    return v[(np.arange(P)[:, None] + np.arange(-RAD, RAD + 1)) % P]


class Population:
    """P estimator cells (one pool, or one pool per action when gated) with their wiring."""

    def __init__(self, wiring, p, rng):
        self.wiring, self.p = wiring, p
        n = 2 * (2 * RAD + 1) if wiring in ("local", "recurrent") else 2 * RAD + 1 + 3 * (
            wiring == "single")
        pools = 3 if wiring == "gated" else 1
        self.s = estimator.State.rest(rng.normal(0, 0.01, (pools, P, n)))
        self.prev_x, self.prev_z = np.zeros(P), np.zeros(P)

    def inputs(self, x, a):
        """Input of every cell (P, n) for observation x and action index a."""
        parts = [patch(x)]
        if self.wiring == "local":
            parts.append(patch(self.prev_x))
        if self.wiring == "recurrent":
            parts.append(patch(self.prev_z))
        if self.wiring == "single":
            parts.append(np.broadcast_to(np.eye(3)[a], (P, 3)))
        return np.concatenate(parts, axis=1)

    def step(self, x, T, a, learn):
        """Estimate the next frame from x (and action a), learn toward T; returns z and firing."""
        k = a if self.wiring == "gated" else 0
        X = self.inputs(x, a)
        gate = np.zeros((len(self.s.w), 1))
        gate[k] = learn
        s, z, fire = estimator.step(self.s, X, T, H, self.p, gate)
        # Only the acting pool's state moves (power and error averages); others hold
        keep = gate[:, 0] > 0 if learn else np.arange(len(self.s.w)) == k
        self.s = estimator.State(*(np.where(keep.reshape(-1, *[1] * (o.ndim - 1)), n, o)
            for n, o in zip(astuple(s), astuple(self.s))))
        self.prev_x, self.prev_z = x, z[k]
        return z[k], fire[k]


def ridge(rows, targets, lam=1e-3):
    """Batch least squares per cell (with bias): the linear ceiling for a wiring."""
    X = np.concatenate([rows, np.ones(rows.shape[:2] + (1,))], axis=2)  # (T, P, n + 1)
    W = [np.linalg.solve(X[:, i].T @ X[:, i] + lam * np.eye(X.shape[2]), X[:, i].T @ targets[:, i])
        for i in range(P)]
    return np.stack(W)


def r2(z, F):
    """R² of estimates against clean frames, pooled over cells and frames."""
    return 1 - np.mean((z - F) ** 2) / np.var(F)


def auc(a, b):
    """Probability that a value from b exceeds one from a (ties count half)."""
    a, b = np.asarray(a), np.asarray(b)
    return (np.mean(b[:, None] > a[None]) + 0.5 * np.mean(b[:, None] == a[None]))


# Runs

def run_phase(pop, F, acts, O, learn):
    """Run frames; returns estimates z (T, P), firing (T, P), and the inputs seen."""
    Z, A, rows = np.empty((len(F) - 1, P)), np.empty((len(F) - 1, P)), []
    for t in range(len(F) - 1):
        a = acts[t] if acts is not None else 0
        rows.append(pop.inputs(O[t], a))
        Z[t], A[t] = pop.step(O[t], O[t + 1], a, learn)
    return Z, A, np.array(rows)


def run(spec):
    """Train one population, then test it frozen at several noise levels, on novel segments,
    and while relearning a changed world."""
    rng = np.random.default_rng(spec["seed"])
    world = {"shift": shift, "action": action}[spec["task"]]
    p = replace(estimator.Params(), **VARIANTS[spec["variant"]])
    pop = Population(spec["wiring"], p, rng)

    F, acts = world(rng, TRAIN)
    O = observe(rng, F, NOISE[spec["noise"]])
    _, A, rows = run_phase(pop, F, acts, O, 1.0)
    out = dict(spec, train_fire=A[-2000:].mean(), w_max=np.abs(pop.s.w).max())

    # Linear ceiling (shift only: the action wiring is not linear in its inputs)
    if spec["wiring"] == "local" and spec["task"] == "shift":
        W = ridge(rows, O[1:])
        Ft, _ = world(rng, TEST)
        Ot = observe(rng, Ft, (0.1, 0.1))
        Xt = np.stack([np.concatenate([patch(Ot[t]), patch(Ot[t - 1])], 1)
            for t in range(1, TEST)])
        zt = (Xt * W[None, :, :-1]).sum(-1) + W[None, :, -1]
        out["ridge_r2"] = r2(zt, Ft[2:])

    # Frozen tests: familiar world at noise levels, then novel segments
    base = {}
    for sigma in (0.0, 0.1, 0.2, 0.3):
        F, acts = world(rng, TEST)
        Z, A, _ = run_phase(pop, F, acts, observe(rng, F, (sigma, sigma)), 0.0)
        out[f"r2_{sigma}"], out[f"fire_{sigma}"] = r2(Z, F[1:]), A.mean()
        base[sigma] = A.mean(1)
    novel = {"speed 2": (dict(speed=2), 0.1), "wide": (dict(shape=WIDE), 0.1),
        "noise 0.5": ({}, 0.5)}
    for name, (kw, sigma) in novel.items():
        F, acts = world(rng, TEST, **kw)
        Z, A, _ = run_phase(pop, F, acts, observe(rng, F, (sigma, sigma)), 0.0)
        out[f"r2 {name}"], out[f"fire {name}"] = r2(Z, F[1:]), A.mean()
        out[f"auc {name}"] = auc(base[0.1], A.mean(1))

    # Relearning: the world switches to speed 2 with learning on
    F, acts = world(rng, TEST, speed=2)
    Z, A, _ = run_phase(pop, F, acts, observe(rng, F, (0.1, 0.1)), 1.0)
    out["adapt_r2"] = [r2(Z[i:i + 200], F[1 + i:201 + i]) for i in range(0, TEST, 200)]
    out["adapt_fire"] = [A[i:i + 200].mean() for i in range(0, TEST, 200)]
    return clean(out)


def main():
    """Run every task, wiring, variant, noise schedule, and seed in parallel; save the rows."""
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, os.cpu_count() // 2)
    name = sys.argv[2] if len(sys.argv) > 2 else "world"
    specs = [dict(task=t, wiring=w, variant=v, noise=n, seed=s) for t in WIRING
        for w, v, n, s in product(WIRING[t], VARIANTS, NOISE, (0, 1, 2))]
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(run, specs, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rows) + "\n")
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
