"""Heterogeneous populations: random connectivity and per-cell parameters on the world benchmark.

One pool, one cell per pixel; each cell reads its own index set of pixels, this frame and the
last (shift) or this frame and the action one-hot (action). Layer defaults except per-cell
weights (index sets differ per cell); "local shared" is the convolutional reference.

Connectivity (sampled once per cell):
- local: the radius-2 patch around the cell.
- near: 5 pixels drawn with probability exp(-d² / 2 s²) of ring distance d, s 4.
- random m: m of the 32 pixels, uniform, m 5, 10, 16.
- full: all 32 pixels.
- local+antipode: the patch and the patch half a ring away (reach oracle for the echo world).
- local+random m: the patch plus m random pixels.

Parameters: fixed, or sampled per cell (one at a time, then all) from RANGES. Each sampled run
also scores cells binned by their value (terciles): one run sweeps the whole range.

Training σ 0.1; tests frozen at σ 0.1; surprise AUC on a novel speed.

Usage: python scripts/hetero.py [WORKERS] -> results/estimator/hetero.json
       python scripts/hetero.py echo [WORKERS] -> results/estimator/hetero-echo.json (layouts on
       the echo world, fixed parameters)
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
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arlu.layer import EstimatorLayer  # noqa: E402
from world import H, P, RAD, TEST, TRAIN, action, auc, echo, observe, r2, shift  # noqa: E402


OUT = ROOT / "results" / "estimator"
RANGES = {"eta": (0.25, 4.0, True), "rho": (0.01, 0.25, True), "theta": (1.5, 3.0, False)}
LAYOUTS = ("local shared", "local", "near", "random 5", "random 10", "random 16", "full")
ECHO = ("local", "local+antipode", "local+random 5", "local+random 10", "near", "random 10",
    "random 16", "full")
WORLDS = {"shift": shift, "action": action, "echo": echo}


def connect(rng, layout):
    """Index sets (P, m) of the pixels each cell reads."""
    local = (np.arange(P)[:, None] + np.arange(-RAD, RAD + 1)) % P
    if layout == "local+antipode":
        return np.concatenate([local, (local + P // 2) % P], 1)
    if layout.startswith("local+"):
        return np.concatenate([local, connect(rng, layout[6:])], 1)
    if layout.startswith("local"):
        return local
    if layout == "full":
        return np.tile(np.arange(P), (P, 1))
    if layout == "near":
        d = np.abs(np.arange(P)[None] - np.arange(P)[:, None])
        w = np.exp(-np.minimum(d, P - d) ** 2 / (2 * 4.0 ** 2))
        return np.stack([rng.choice(P, 5, replace=False, p=r / r.sum()) for r in w])
    m = int(layout.split()[1])
    return np.stack([rng.choice(P, m, replace=False) for _ in range(P)])


def sample(rng, params):
    """Per-cell values for the named parameters, from RANGES (log-uniform where marked)."""
    out = {}
    for name in params:
        lo, hi, log = RANGES[name]
        u = rng.uniform(np.log(lo), np.log(hi), P) if log else rng.uniform(lo, hi, P)
        out[name] = np.exp(u) if log else u
    return out


def specs(suite):
    """Every layout with fixed parameters; parameter sampling on local and random 10. Echo
    suite: echo layouts on the echo world."""
    if suite == "echo":
        return [dict(task="echo", layout=c, params=[], seed=seed) for c in ECHO
            for seed in (0, 1, 2)]
    out = [dict(task=t, layout=c, params=[]) for t, c in product(("shift", "action"), LAYOUTS)]
    out += [dict(task=t, layout=c, params=p) for t, c, p in product(("shift", "action"),
        ("local", "random 10"), (["eta"], ["rho"], ["theta"], list(RANGES)))]
    return [dict(s, seed=seed) for s in out for seed in (0, 1, 2)]


def run(spec):
    """Train one population; score accuracy, false alarms, novelty, and per-cell terciles."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(spec["seed"])
    idx = torch.as_tensor(connect(rng, spec["layout"]))
    values = sample(rng, spec["params"])
    n = idx.shape[1] + 3 if spec["task"] == "action" else 2 * idx.shape[1]
    L = EstimatorLayer(n, P, shared=spec["layout"] == "local shared", h=H,
        gen=torch.Generator().manual_seed(spec["seed"]), **values)
    world = WORLDS[spec["task"]]

    def phase(T, learn, **kw):
        F, acts = world(rng, T, **kw)
        O = torch.as_tensor(observe(rng, F, (0.1, 0.1)))
        Z, A = np.empty((T, P)), np.empty((T, P))
        for t in range(T):
            extra = (torch.eye(3, dtype=O.dtype)[acts[t]].expand(P, 3)
                if spec["task"] == "action" else O[t - 1][idx])
            z, a = L.step(torch.cat([O[t][idx], extra], 1)[None], O[t + 1][None], learn)
            Z[t], A[t] = z[0].numpy(), a[0].numpy()
        return Z, A, F[1:]

    phase(TRAIN, 1.0)
    Z, A, F = phase(TEST, 0.0)
    out = dict(spec, r2=float(r2(Z, F)), fire=float(A.mean()))
    _, novel, _ = phase(TEST, 0.0, speed=2)
    out["auc_speed2"] = float(auc(A.mean(1), novel.mean(1)))

    # Per-cell error and false alarms by tercile of each sampled parameter
    err, fire = ((Z - F) ** 2).mean(0) / F.var(), A.mean(0)
    for name, v in values.items():
        bins = np.digitize(v, np.quantile(v, [1 / 3, 2 / 3]))
        out[f"{name}_terciles"] = [dict(mid=float(np.median(v[bins == b])),
            r2=float(1 - err[bins == b].mean()), fire=float(fire[bins == b].mean()))
            for b in range(3)]
    return out


def main():
    """Run every spec in parallel and print a summary per condition."""
    from capacity import lower_priority
    suite = "echo" if sys.argv[1:2] == ["echo"] else ""
    args = sys.argv[2:] if suite else sys.argv[1:]
    workers = int(args[0]) if args else max(1, os.cpu_count() // 2)
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(run, specs(suite), chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"hetero{'-' + suite if suite else ''}.json").write_text(json.dumps(rows) + "\n")
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
