"""Quick tests of coordination dynamics in a group of template cells (scripts/group.py).

One mechanism at a time, scored by the group's probes (R² at horizons 1, 3, 6 and the value) and by
two measures of its dynamics on the unseen tail, with learning off:
- lead: per cell, the lag at which its activity best matches the ball at its pixel (-3..3 steps);
  the share of cells whose best lag lies ahead, and the mean of that best match.
- spread: nudge every cell at one pixel by NUDGE; after SPREAD steps, the pixels that differ, and how
  much the nudge grew (above 1: amplified, as beyond the critical point).

Usage: python scripts/dynamics.py STUDY [WORKERS] -> results/estimator/dynamics-<STUDY>.json
- gain: cell-to-cell weights scaled, with no learning and with learning.
- slow: adaptation and lateral inhibition, alone and together.
- sweep: internal steps ahead per frame, on the group's own next-frame guesses.
- links: random long-range reads per pixel.
- both: sweeps with links, and with adaptation.
- delays: exact frames 1..d steps before, one drawn delay per cell.
- delay sweep: sweeps again, with delays.
"""
import json
import sys
from copy import deepcopy
from itertools import product
from multiprocessing import Pool

import numpy as np

import group
from runs import ROOT, lower_priority


LAGS, NUDGE, SPREAD, WARM = range(-3, 4), 0.01, 4, 200  # lags; nudge; steps it spreads; warm-up steps
STUDIES = {
    "gain": [dict(world=w, kind=k, gain=g) for w, k, g in product(("waves", "ball"),
        ("reservoir", "learners"), (0.5, 1, 2, 4, 8))],
    "slow": [dict(world="ball", kind=k, adapt=a, inhibit=i) for k, (a, i) in product(
        ("reservoir", "learners"), ((0, 0), (1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)))],
    "sweep": [dict(world=w, kind="learners", sweep=s) for w, s in product(("waves", "ball"), (1, 2, 4, 6))],
    "links": [dict(world="ball", kind=k, links=l) for k, l in product(
        ("reservoir", "learners", "far"), (0, 1, 2, 4))],
    "both": [dict(world="ball", kind="learners", sweep=s, links=l, adapt=a) for s, l, a in product(
        (1, 4, 6), (0, 2), (0, 3))],
    "delays": [dict(world="ball", kind=k, delays=d) for k, d in product(("reservoir", "learners"),
        (0, 1, 2, 3))],
    "delay sweep": [dict(world="ball", kind="learners", delays=d, sweep=s, adapt=a) for d, s, a in
        product((1, 2), (1, 2, 4, 6), (0, 3))]}


def measure(g, X, clean):
    """Lead and spread of a trained group on frames X, learning off."""
    g = deepcopy(g)
    g.rest()
    Z = []
    for x in X:
        g.step(x)
        Z.append(g.z.copy())
    Z, ball = np.array(Z), (clean > 0).astype(float)
    T = len(Z) - 2 * max(LAGS)
    z = Z[max(LAGS):max(LAGS) + T]
    z = (z - z.mean(0)) / (z.std(0) + 1e-9)
    match = []
    for k in LAGS:  # activity now against the ball k steps later, at the same pixel
        b = ball[max(LAGS) + k:max(LAGS) + k + T, ..., None]
        b = (b - b.mean(0)) / (b.std(0) + 1e-9)
        match.append((z * b).mean(0))
    match = np.abs(np.array(match))  # (lags, seeds, pixels, cells)
    best = np.array(LAGS)[match.argmax(0)]
    out = dict(ahead=float((best > 0).mean()), match=float(match.max(0).mean()))
    a, b = deepcopy(g), deepcopy(g)  # spread: two copies, one nudged at the middle pixel
    a.rest(), b.rest()
    for x in X[:WARM]:
        a.step(x), b.step(x)
    mid = X.shape[2] // 2
    b.z[:, mid] += NUDGE
    for x in X[WARM:WARM + SPREAD]:
        a.step(x), b.step(x)
    diff = np.abs(a.z - b.z)
    out["reach"] = float((diff.max(2) > NUDGE * 1e-3).sum(1).mean())
    out["grow"] = float(np.sqrt((diff ** 2).sum((1, 2))).mean() / (NUDGE * np.sqrt(g.M)))
    return out


def job(case):
    """One case: probes' R² at the last check, value, and the dynamics measures."""
    out = group.run(probe=measure, **case)
    last = out[max(t for t in out if isinstance(t, int))]
    return case | dict(r2=[float(np.mean(v)) for v in last[0]], value=float(np.mean(last[1])),
        **out["probe"])


def main():
    """Every case of a study in parallel; one line each."""
    study = sys.argv[1] if len(sys.argv) > 1 else "gain"
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 10, initializer=lower_priority) as pool:
        rows = pool.map(job, STUDIES[study], chunksize=1)
    for r in rows:
        name = " ".join(f"{k}={v}" for k, v in r.items() if k not in ("r2", "value", "ahead", "match",
            "reach", "grow"))
        print(f"{name:44} R2 {r['r2'][0]:5.2f} {r['r2'][2]:5.2f} {r['r2'][5]:5.2f} value {r['value']:5.2f}"
            f" | ahead {r['ahead']:.2f} match {r['match']:.2f} reach {r['reach']:4.1f} grow {r['grow']:6.2f}")
    (ROOT / "results" / "estimator" / f"dynamics-{study}.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main()
