"""Confirm the key findings of scripts/chain.py and scripts/group.py on an unused random stream.

Each claim compares variant A with variant B on the same worlds (paired by seed), at the last check:
the mean of each, the mean difference B - A with its standard error, and the seeds where B wins.

Usage: python scripts/confirm.py [SEED] [WORKERS] -> results/estimator/confirm.json
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

import chain
import group
from runs import ROOT, lower_priority


ROLL = dict(reads=("z1", "z2"), scope="local")
BANK = dict(bank=(0.5, 0.8, 0.95), reads=("z1", "z2", "bank"), scope="global")
CLAIMS = [  # name, horizon (index; None: value), A, B; each: (runner, keyword arguments)
    ("two frames beat one (ball h1)", 0, ("run", dict(world="ball", reads=("x",))),
        ("run", dict(world="ball", reads=("x", "x1")))),
    ("two frames beat one (waves h3)", 2, ("run", dict(world="waves", reads=("x",))),
        ("run", dict(world="waves", reads=("x", "x1")))),
    ("TD as good as truth in the end (ball h3)", 2, ("run", dict(world="ball", reads=("x", "x1"))),
        ("run", dict(world="ball", target="td", reads=("x", "x1")))),
    ("local rollout as good as whole frames (ball h6)", 5,
        ("run", dict(world="ball", reads=("x", "x1"))), ("run", dict(world="ball", **ROLL))),
    ("one rule for all horizons (ball h6)", 5, ("run", dict(world="ball", **ROLL)),
        ("run", dict(world="ball", share=("horizons",), first=True, **ROLL))),
    ("pixel rule: summed beats mean steps (ball h3)", 2,
        ("run", dict(world="ball", share=("horizons", "pixels"), first=True, hidden=2, **ROLL)),
        ("run", dict(world="ball", share=("horizons", "pixels"), first=True, hidden=2, pool="sum",
        **ROLL))),
    ("bank of traces beats the frame before (waves h3)", 2,
        ("run", dict(world="waves", reads=("z1", "z2"))), ("run", dict(world="waves", **BANK))),
    ("bank of traces (waves h6)", 5, ("run", dict(world="waves", reads=("z1", "z2"))),
        ("run", dict(world="waves", **BANK))),
    ("critical period beats adapting throughout (waves h3)", 2,
        ("run", dict(world="waves", differ="same", **BANK)),
        ("run", dict(world="waves", differ="critical", **BANK))),
    ("hand-picked rates beat a log-uniform draw (waves h3)", 2,
        ("run", dict(world="waves", differ="drawn", **BANK)), ("run", dict(world="waves", **BANK))),
    ("value from rollouts beats frames (ball)", None, ("drive", dict(world="ball", value=("x", "x1"))),
        ("drive", dict(world="ball", value=("x", "roll")))),
    ("learning group beats reservoir (waves h3)", 2, ("group", dict(world="waves", kind="reservoir")),
        ("group", dict(world="waves", kind="learners"))),
    ("learning group beats reservoir (ball h1)", 0, ("group", dict(world="ball", kind="reservoir")),
        ("group", dict(world="ball", kind="learners")))]


def job(args):
    """One variant: per-seed R² at the last check, at one horizon (or of the value)."""
    (runner, kw), horizon, seed = args
    out = dict(run=chain.run, drive=chain.drive, group=group.run)[runner](seed=seed, **kw)
    last = out[max(t for t in out if isinstance(t, int))]
    if runner == "group":
        return last[1] if horizon is None else last[0][horizon]
    return last if horizon is None else last[horizon]


def main():
    """Both variants of every claim in parallel; a table of means, differences, and wins."""
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    jobs = [(v, h, seed) for _, h, a, b in CLAIMS for v in (a, b)]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 10, initializer=lower_priority) as pool:
        res = pool.map(job, jobs, chunksize=1)
    rows = []
    for i, (name, *_) in enumerate(CLAIMS):
        a, b = np.array(res[2 * i]), np.array(res[2 * i + 1])
        d = b - a
        rows.append(dict(claim=name, a=a.tolist(), b=b.tolist()))
        print(f"{name:52} A {a.mean():5.2f}  B {b.mean():5.2f}  B-A {d.mean():+.3f} ± {d.std(ddof=1) / np.sqrt(len(d)):.3f}"
            f"  B wins {int((d > 0).sum())}/{len(d)}")
    (ROOT / "results" / "estimator" / f"confirm-{seed}.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main()
