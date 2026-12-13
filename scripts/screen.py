"""Fast screens of model variants on the noisy protocols, for iterating on designs.

Usage: python scripts/screen.py SUITE [WORKERS]   (suites: see SUITES). Prints a table and
writes results/competitive-iter/SUITE.json. Each row is one variant (kind and parameter
overrides) under one stimulus setting (noise alpha and density, signal amplitude).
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

from capacity import lower_priority  # noqa: E402
from compare_cells import case  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "competitive-iter"
PROTOCOLS = ("background", "persistent", "intermittent", "mixed")
TRAITS = ("novelty", "habituated", "rhythm_iai_mean", "novel_bottom", "return_top",
    "rested_top", "flash_late", "odd_rare", "odd_frequent", "intensity_0.5", "intensity_2",
    "spontaneous", "cycle_last", "inhibit_w_C", "w_max")
KEYS = ("rate", "onsets_per_min", "iai_mean", "iai_cv", "resource", "w_max", "differentiation",
    "p_signal", "p_background", "drift_per_h", "inhibitory")

# Suite: list of (label, variant, parameter overrides, stimulus options)
SUITES = {
    "fixes": [("competitive", "competitive", {}, {}), ("scratch", "scratch", {}, {}),
        ("baseline", "baseline", {}, {})],
    "traits-min": [("baseline", "baseline", {}, {}), ("scratch", "scratch", {}, {}),
        ("competitive", "competitive", {}, {}), ("eta 0.1", "competitive", dict(eta=0.1), {})],
    "space-min": [(bg, "competitive", {}, stim) for bg, stim in (("noise", {}),
        ("tonic", dict(alpha=0.02, floor=0.1)), ("sparse", dict(alpha=0.3, density=0.1)),
        ("silent", dict(alpha=0.0)))],
}


def specs(suite, seeds=(0,), n=100):
    """Case specs for every row of a suite: regimes on each protocol, or (suites named
    traits-*) the 10x10 trait protocols with and without noise, two seeds."""
    if suite.startswith("traits"):
        return [dict(part="traits", label=label, variant=v, params=p, protocol=f"noise {z}",
            noise=z, seed=seed) for (label, v, p, _), z, seed in product(SUITES[suite],
            (False, True), (0, 1))]
    return [dict(part="regimes", label=label, variant=v, params=p, stim=s, protocol=pr, n=n,
        seed=seed) for (label, v, p, s), pr, seed in product(SUITES[suite], PROTOCOLS, seeds)]


def table(rows, keys=KEYS):
    """Print one line per label and protocol, averaged over seeds."""
    print(f"{'':34s}" + "".join(f"{k[:9]:>10s}" for k in keys))
    groups = {}
    for r in rows:
        groups.setdefault((r["label"], r["protocol"]), []).append(r)
    for (label, pr), rs in groups.items():
        vals = [np.mean([r[k] for r in rs if r.get(k) is not None] or [np.nan]) for k in keys]
        print(f"{label[:21]:22s}{pr[:11]:12s}" + "".join(f"{v:10.3g}" for v in vals))


def main():
    """Run a suite in parallel, print the table, and save the rows."""
    suite = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, os.cpu_count() // 2)
    todo = sorted(specs(suite), key=lambda s: s["variant"] != "baseline")
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(case, todo, chunksize=1)
    table(rows, TRAITS if suite.startswith("traits") else KEYS)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{suite}.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main()
