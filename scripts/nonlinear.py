"""Nonlinearity in estimator populations: which nonlinear unit lets local cells learn
action-conditioned dynamics, without hurting linear dynamics?

Every pixel's cell reads its patch (and the previous frame's patch for shift, the action one-hot
for action). Units:
- linear: one estimator cell (reference).
- gated: one pool per action, chosen from outside (action only; an oracle reference).
- relu M / binary M: a fixed random hidden pool of M units per pixel (rectified, or thresholded
  like firing) whose outputs the estimator also reads; hidden learning gated off.
- dendrites K: z = b + sum of K rectified branches, each learning by normalized LMS while active.
- experts K: K linear pools; the pool least surprised last frame predicts, the pool that fits
  the target best learns (winner-take-all on error).

Shift also runs with recurrence in place of the previous frame: last frame's neighbour estimates
(recurrent), or neighbour estimates iterated 3 times within each frame, learning on the last
(settle 3).

Usage: python scripts/nonlinear.py [WORKERS]. Writes results/estimator/nonlinear.json.
"""
import json
import os
import sys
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
from world import H, P, TEST, TRAIN, action, observe, patch, r2, shift  # noqa: E402


OUT = ROOT / "results" / "estimator"
UNITS = ("linear", "gated", "relu 16", "relu 64", "binary 64", "dendrites 4", "dendrites 16",
    "experts 3", "experts 6")
PE = estimator.Params()


class Cells:
    """One unit type for all P pixels."""

    def __init__(self, unit, n, rng):
        self.unit, kind = unit, unit.split()[0]
        k = int(unit.split()[1]) if " " in unit else 1
        self.kind, self.k = kind, k
        if kind in ("relu", "binary"):  # fixed random hidden pool
            self.A = rng.normal(0, 1 / np.sqrt(n), (P, k, n + 1))
            n = n + k
        if kind == "dendrites":
            self.W = rng.normal(0, 0.5 / np.sqrt(n), (P, k, n + 1))
            self.b, self.q = np.zeros(P), np.zeros(P)
            return
        pools = k if kind == "experts" else 3 if kind == "gated" else 1
        self.s = estimator.State.rest(rng.normal(0, 0.1, (pools, P, n)))
        self.sel = np.zeros(P, int)  # experts: pool chosen per pixel

    def hidden(self, X):
        """Inputs plus the fixed hidden pool's outputs, for relu / binary units."""
        u = (self.A * np.concatenate([X, np.ones((P, 1))], 1)[:, None]).sum(-1)
        return np.concatenate([X, np.maximum(u, 0) if self.kind == "relu" else u > 0], 1)

    def step(self, X, T, a, learn):
        """Estimate from inputs X (P, n) with action a, learn toward T; returns z (P,)."""
        if self.kind == "dendrites":
            X1 = np.concatenate([X, np.ones((P, 1))], 1)
            u = (self.W * X1[:, None]).sum(-1)
            on = u > 0
            z = self.b + np.maximum(u, 0).sum(1)
            e = T - z
            power = (X1 * X1).sum(1) * np.maximum(on.sum(1), 1) + 1
            gain = learn * PE.eta / (PE.eps + np.maximum(self.q, power))
            self.W += H * (gain * e)[:, None, None] * on[..., None] * X1[:, None]
            self.b += H * gain * e
            self.q += H * PE.rho * (power - self.q)
            return z
        if self.kind in ("relu", "binary"):
            X = self.hidden(X)
        z = estimator.estimate(self.s, X)
        pick = (np.full(P, a) if self.kind == "gated" else self.sel)
        out = z[pick, np.arange(P)]
        gate = np.zeros(z.shape)
        if self.kind == "experts":  # the best-fitting pool learns; it predicts next frame
            best = np.abs(T - z).argmin(0)
            gate[best, np.arange(P)] = learn
            self.sel = best
        else:
            gate[pick, np.arange(P)] = learn
        self.s = estimator.step(self.s, X, T, H, PE, gate)[0]
        return out


def run(spec):
    """Train one unit type on one task at noise 0.1; test frozen at noise 0 and 0.1."""
    rng = np.random.default_rng(spec["seed"])
    world = {"shift": shift, "action": action}[spec["task"]]
    n = 10 if spec["task"] == "shift" else 8
    cells = Cells(spec["unit"], n, rng)

    wiring = spec.get("wiring", "history")
    settle = int(wiring.split()[1]) if wiring.startswith("settle") else 1

    def phase(T, sigma, learn):
        F, acts = world(rng, T)
        O = observe(rng, F, (sigma, sigma))
        Z, z = np.empty((T, P)), np.zeros(P)
        for t in range(T):
            a = acts[t] if acts is not None else 0
            for k in range(settle):
                extra = (np.broadcast_to(np.eye(3)[a], (P, 3)) if acts is not None
                    else patch(O[t - 1]) if wiring == "history" else patch(z))
                gate = learn if k == settle - 1 else 0.0
                z = cells.step(np.concatenate([patch(O[t]), extra], 1), O[t + 1], a, gate)
            Z[t] = z
        return r2(Z, F[1:])

    out = dict(spec, train=phase(TRAIN, 0.1, 1.0))
    out.update(test_0=phase(TEST, 0.0, 0.0), test_01=phase(TEST, 0.1, 0.0))
    return clean(out)


def main():
    """Every unit on both tasks, three seeds."""
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, os.cpu_count() // 2)
    specs = [dict(task=t, unit=u, seed=s) for t, u, s in product(("action", "shift"), UNITS,
        (0, 1, 2)) if not (t == "shift" and u == "gated")]
    specs += [dict(task="shift", unit=u, wiring=w, seed=s) for u, w, s in product(
        ("linear", "relu 64", "dendrites 16"), ("recurrent", "settle 3"), (0, 1, 2))]
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(run, specs, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "nonlinear.json").write_text(json.dumps(rows) + "\n")
    for r in rows:
        print(r["task"], r.get("wiring", ""), r["unit"], r["seed"], round(r["test_0"], 3),
            round(r["test_01"], 3))


if __name__ == "__main__":
    main()
