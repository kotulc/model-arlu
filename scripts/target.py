"""Target-drive learning: can competitive cells learn to produce a control signal T(t)?

Each task gives noisy inputs and a target drive per step. Cells learn for TRAIN s, then are
scored with learning off on TEST s of new input. Tasks:
- levels: four random patterns, each with its own target, 4 s each with 4 s noise-only gaps at
  a resting target.
- track: a latent value drifts; inputs are tuned to it; the target is a smooth function of it.
- delay: a 0.5 s cue every 12-20 s; the target rises for 1 s after a lag. A readout cell reads
  the inputs directly, or a hidden layer of self-regulating cells (target = threshold).

Usage: python scripts/target.py SUITE [WORKERS]   (suites: see SUITES). Writes
results/competitive-iter/target-SUITE.json.
"""
import json
import os
import sys
from dataclasses import replace
from itertools import product
from multiprocessing import Pool
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arlu import cells, competitive  # noqa: E402
from arlu.model import THRESHOLD  # noqa: E402
from capacity import lower_priority  # noqa: E402
from compare_cells import clean  # noqa: E402


H, HOLD = 0.01, 25           # step (s); noise held for HOLD steps (0.25 s)
TRAIN, TEST = 1200.0, 300.0  # seconds
N = 100
OUT = ROOT / "results" / "competitive-iter"
HIDDEN = dict(spread=8.0, hyst_max=0.5)  # hidden cells: widely varied rates and hysteresis
RHYTHMIC = dict(alpha=0.02, floor=0.1)   # background that keeps hidden cells rhythmic


# Tasks: each returns inputs X (steps, N), target T (steps,), and a label per step

def noise(rng, steps, alpha=0.1, density=1.0, floor=0.0):
    """Background: a tonic floor plus noise uniform in [0, alpha] on a share `density` of
    inputs, redrawn every HOLD steps."""
    k = -(-steps // HOLD)
    frames = floor + alpha * rng.random((k, N)) * (rng.random((k, N)) < density)
    return np.repeat(frames, HOLD, axis=0)[:steps]


def levels(rng, seconds, pats, rest=0.5, **bg):
    """Patterns 4 s each with their targets, separated by 4 s of noise at the resting target."""
    targets = (0.4, 0.8, 1.3, 1.8)
    slots = int(seconds // 8)
    which = rng.integers(len(pats), size=slots)
    X, T, lab = np.zeros((slots * 800, N)), np.full(slots * 800, rest), np.full(slots * 800, -1)
    for j, k in enumerate(which):
        X[j * 800:j * 800 + 400] = pats[k]
        T[j * 800:j * 800 + 400] = targets[k]
        lab[j * 800:j * 800 + 400] = k
    return X + noise(rng, len(X), **bg), T, lab


def track(rng, seconds, width=0.05, tau=5.0, **bg):
    """Latent s drifts in [0, 1] (reflected random walk, time constant tau); input i is tuned to
    i / (N - 1); the target is 1 + 0.6 sin(3 pi s)."""
    steps = int(seconds / H)
    s = np.empty(steps)
    s[0] = 0.5
    kicks = rng.normal(0, np.sqrt(2 * H / tau) * 0.3, steps)
    for k in range(1, steps):
        v = s[k - 1] + kicks[k]
        s[k] = -v if v < 0 else (2 - v if v > 1 else v)
    X = np.exp(-(s[:, None] - np.linspace(0, 1, N)) ** 2 / (2 * width ** 2))
    return X + noise(rng, steps, **bg), 1 + 0.6 * np.sin(3 * np.pi * s), np.zeros(
        steps, int)


def delay(rng, seconds, cue, lag, rest=0.5, high=1.5, **bg):
    """A 0.5 s cue every 12-20 s; the target is `high` for 1 s starting `lag` s after cue onset.
    Labels count seconds since the last cue onset (-1 before the first)."""
    steps = int(seconds / H)
    X, T, lab = np.zeros((steps, N)), np.full(steps, rest), np.full(steps, -1.0)
    t = int(rng.uniform(2, 10) / H)
    while t < steps:
        X[t:t + 50] = cue
        T[t + int(lag / H):t + int((lag + 1) / H)] = high
        lab[t:t + 2000] = np.arange(len(lab[t:t + 2000])) * H
        t += int(rng.uniform(12, 20) / H)
    return X + noise(rng, steps, **bg), T[:steps], lab


# Cells

class Layer:
    """M competitive cells reading the inputs through a random connectivity mask. Random cells
    draw rates (eta, rho, gamma) log-uniform within x/÷ spread of the defaults and hysteresis
    uniform in [0.02, hyst_max]; `over` fixes parameters for every cell."""

    def __init__(self, M, n, rng, density=1.0, drive=2.0, k=20, spread=0.0, hyst_max=0.0,
            **over):
        self.m = (rng.random((M, n)) < density).astype(float)
        w = rng.uniform(0, 2 * drive / (k * density), (M, n)) * self.m
        base = competitive.Params(**over)
        draw = {k: getattr(base, k) * spread ** rng.uniform(-1, 1, M)
            for k in ("eta", "rho", "gamma")} if spread else {}
        if hyst_max:
            draw["hyst"] = rng.uniform(0.02, hyst_max, M)
        self.P = replace(base, **draw)
        self.s = competitive.State.rest(w)

    def step(self, x, T=THRESHOLD, learn=True):
        """One step on input x with target T; returns learned drive z and activation (M,)."""
        P = self.P if learn else replace(self.P, eta=np.zeros_like(self.P.eta))
        self.s, r = competitive.step(self.s, self.m * x, H, P, T)
        return r["z"], r["a"]


def score(d, a, T, lab):
    """Tracking R² of drive against target, firing agreement with T >= 1, and per-label means."""
    var = T.var()
    out = dict(r2=1 - np.mean((d - T) ** 2) / var if var > 0 else None,
        mae=np.mean(np.abs(d - T)), agree=np.mean(a == (T >= THRESHOLD)),
        fire_high=a[T >= THRESHOLD].mean() if (T >= THRESHOLD).any() else None,
        fire_low=a[T < THRESHOLD].mean())
    return out


def run(spec):
    """Train then test one readout (direct or through a hidden layer) on one task."""
    rng = np.random.default_rng(spec["seed"])
    stim = spec.get("stim", {})
    pats = (rng.random((4, N)) < 0.2).astype(float)
    cue = pats[0]
    make = {"levels": lambda s: levels(rng, s, pats, **stim),
        "track": lambda s: track(rng, s, **stim),
        "delay": lambda s: delay(rng, s, cue, spec.get("lag", 2.0), **stim)}[spec["task"]]
    hidden = Layer(spec["hidden"], N, rng, density=0.2, **spec.get("hidden_params", HIDDEN)
        ) if spec.get("hidden") else None
    n_out = spec["hidden"] if hidden else N
    out = Layer(1, n_out, rng, drive=1.0, k=20 if not hidden else spec["hidden"] // 2,
        **spec.get("params", {}))

    def go(seconds, learn):
        """Run a phase; scores the learned drive z against the target."""
        X, T, lab = make(seconds)
        d, a, hy = np.empty(len(X)), np.empty(len(X)), 0.0
        for k, x in enumerate(X):
            if hidden:
                x = hidden.step(x, learn=learn)[1]
                hy += x.mean()
            zk, ak = out.step(x, T[k], learn)
            d[k], a[k] = zk[0], ak[0]
        return d, a, T, lab, hy / len(X)

    d, a, T, lab, _ = go(spec.get("train", TRAIN), True)
    train = score(d[len(d) // 2:], a[len(d) // 2:], T[len(d) // 2:], lab[len(d) // 2:])
    d, a, T, lab, hidden_rate = go(TEST, False)
    res = dict(spec, train=train, test=score(d, a, T, lab), hidden_rate=hidden_rate,
        w_max=np.abs(out.s.w).max(), R=float(out.s.R[0]))
    if spec["task"] == "delay":  # mean drive by time since cue, 0.5 s bins over 10 s
        bins = np.where(lab >= 0, lab // 0.5, -1).astype(int)
        res["profile"] = [d[bins == b].mean() for b in range(20)]
    if spec["task"] == "levels":  # mean drive per pattern and in gaps
        res["level_drive"] = [d[lab == k].mean() for k in range(-1, 4)]
    return clean(res)


BACKGROUNDS = {"clean": dict(alpha=0.0), "noise 0.1": {}, "noise 0.3": dict(alpha=0.3),
    "noise 1.0": dict(alpha=1.0), "sparse": dict(alpha=0.3, density=0.1), "tonic": RHYTHMIC}
SUITES = {
    "noise": [dict(task=t, eta=e, stim=b, background=name) for t, e, (name, b) in product(
        ("levels", "track"), (0.1, 1.0), BACKGROUNDS.items())],
    "delay-min": [dict(task="delay", lag=L, hidden=h, eta=0.1, stim=b, background=name)
        for L, h, (name, b) in product((1.0, 2.0, 4.0, 8.0), (200, 400),
        (("tonic", RHYTHMIC), ("noise 0.1", {})))],
}


def specs(suite):
    """Specs for a suite, with eta folded into readout parameters."""
    out = []
    for s in SUITES[suite]:
        s = dict(s, seed=s.get("seed", 0))
        s["params"] = dict(s.get("params", {}), eta=s.pop("eta", 0.01))
        out.append(s)
    return out


def main():
    """Run a suite in parallel, print a summary, and save the rows."""
    suite = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, os.cpu_count() // 2)
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(run, specs(suite), chunksize=1)
    for r in rows:
        tag = {k: r[k] for k in ("task", "lag", "hidden", "params", "stim") if r.get(k)}
        print(json.dumps(tag), "test", {k: r["test"][k] for k in ("r2", "agree", "fire_high",
            "fire_low")}, "w_max", r["w_max"], "hidden", r["hidden_rate"])
        if r.get("profile"):
            print("   profile", np.round(r["profile"], 2).tolist())
        if r.get("level_drive"):
            print("   levels (gap, 0.4, 0.8, 1.3, 1.8):", np.round(r["level_drive"], 2).tolist())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"target-{suite}.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main()
