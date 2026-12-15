"""Population comparison: one layer of 200 cells of each model reading the 10x10 stimulus.

Usage: python scripts/compare_population.py [SUITE] [WORKERS]   (suites: see SUITES; default
models, half the cores). Writes results/competitive/population[-SUITE].json (metrics) and .npz
(1 s firing rasters).
See docs/archive/studies/competitive.md.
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

from arlu import cells, stimuli  # noqa: E402
from arlu.record import synchrony  # noqa: E402
from capacity import lower_priority  # noqa: E402
from compare_cells import ALPHA, MODELS, clean, noise  # noqa: E402
from population import STANDARD  # noqa: E402


H, SAMPLE, SYNC = 0.01, 0.2, 30.0  # step, rate sample, synchrony window (s)
M, N = 200, stimuli.SIDE ** 2
OUT = ROOT / "results" / "competitive"

# Name: (random intrinsic parameters, background noise)
CONDITIONS = {"random-noise": (True, True), "random-clean": (True, False),
    "uniform-noise": (False, True)}

# Suite: name -> (kind, parameter overrides); "density" draws a random connectivity mask
SUITES = {"models": {m: (m, {}) for m in MODELS},
    "adopted": {"competitive": ("competitive", {})},
    "masks": {f"{m} density {k}": (m, dict(density=k)) for m in ("baseline", "competitive")
        for k in (0.1, 0.2, 0.5, 1.0)}}


def starts():
    """Start time (s) of each STANDARD block."""
    return np.cumsum([0] + [b["length"] for b in STANDARD])


def decode(R, labels):
    """Leave-one-out nearest-centroid accuracy of labels from response vectors R (trials, M)."""
    hits = 0
    for i in range(len(R)):
        rest = np.arange(len(R)) != i
        keys = np.unique(labels[rest])
        cent = np.array([R[rest & (labels == k)].mean(0) for k in keys])
        hits += keys[np.argmin(((cent - R[i]) ** 2).sum(1))] == labels[i]
    return hits / len(R)


def participation(R):
    """Participation ratio of the response covariance: effective number of dimensions."""
    ev = np.clip(np.linalg.eigvalsh(np.cov(R.T)), 0, None)
    return ev.sum() ** 2 / (ev ** 2).sum() if ev.sum() > 0 else 0.0


def similarity(W):
    """Mean pairwise correlation between cells' weight vectors (receptive fields)."""
    C = np.corrcoef(W)
    return np.nanmean(C[~np.eye(len(W), dtype=bool)])


def run(spec):
    """Run one population; returns metrics and a 1 s firing raster."""
    torch.set_num_threads(1)
    random, noisy = CONDITIONS[spec["condition"]]
    rng = np.random.default_rng(spec["seed"])
    X = stimuli.protocol(STANDARD, H)
    if noisy:
        X = X + noise(rng, N, len(X) * H, H)
    kind, over = SUITES[spec["suite"]][spec["model"]]
    over = dict(over)
    density = over.pop("density", 1.0)
    mask = (rng.random((M, N)) < density).astype(float)
    W0 = rng.uniform(0, 0.08 / density, (M, N)) * mask  # a half field gives drive about 2
    c = cells.make(kind, W0, random=random, seed=spec["seed"], mask=mask, **over)

    # Run: firing share per SAMPLE, and episode onset intervals per cell
    stride = round(SAMPLE / H)
    rates, prev = np.zeros((len(X) // stride, M)), np.zeros(M)
    drives = np.zeros_like(rates)  # mean learned drive z (effective drive d if no z)
    last, s1, s2, count = np.full(M, np.nan), np.zeros(M), np.zeros(M), np.zeros(M)
    for k, x in enumerate(X):
        d, y = c.step(x, H)
        rates[k // stride] += y / stride
        drives[k // stride] += getattr(c, "z", d) / stride
        onset = (y > prev) & ~np.isnan(last)
        gap = k * H - np.nan_to_num(last)
        s1, s2, count = s1 + gap * onset, s2 + gap ** 2 * onset, count + onset
        last, prev = np.where(y > prev, k * H, last), y
    period = np.where(count > 1, s1 / np.maximum(count, 1), np.nan)
    cv = np.sqrt(np.maximum(s2 / np.maximum(count, 1) - period ** 2, 0)) / period

    # Per-block population rate, spread across cells, silent and tonic shares, synchrony
    t0, per = starts(), round(1 / SAMPLE)
    blocks = []
    for b, a, z in zip(STANDARD, t0[:-1], t0[1:]):
        r = rates[round(a / SAMPLE):round(z / SAMPLE)]
        cell = r.mean(0)
        blocks.append(dict(pattern=b["pattern"], rate=r.mean(), spread=cell.std(),
            silent=(cell < 0.01).mean(), tonic=(cell > 0.95).mean(),
            sync=np.nanmean(synchrony(r, round(SYNC / SAMPLE))),
            first10=r[:10 * per].mean(), last30=r[-30 * per:].mean()))

    # Cycle block: responses to 30 presentations of five patterns
    a = round(t0[5] / SAMPLE)
    R = np.array([rates[a + i * 10 * per:a + i * 10 * per + 2 * per].mean(0) for i in range(30)])
    Z = np.array([drives[a + i * 10 * per:a + i * 10 * per + 2 * per].mean(0) for i in range(30)])
    labels = np.arange(30) % len(stimuli.CYCLE)
    active = R.std(0) > 0
    W = c.w
    out = dict(spec, blocks=blocks, decode=decode(R, labels), dims=participation(R[:, active])
        if active.sum() > 1 else 0.0, responsive=active.mean(), decode_z=decode(Z, labels),
        dims_z=participation(Z), drive_rest=[drives[round(a / SAMPLE):round(z / SAMPLE)].mean()
        for a, z in zip(t0[:-1], t0[1:])],
        cell_rate=np.percentile(rates.mean(0), [10, 50, 90]),
        period=np.nanpercentile(period, [10, 50, 90]) if np.isfinite(period).any() else None,
        cv=np.nanmedian(cv) if np.isfinite(cv).any() else None,
        w_max=np.abs(W).max(), inhibitory=(W < 0).mean(), rf_similarity=similarity(W),
        rf_similarity_start=similarity(W0), finite=bool(np.isfinite(W).all()))
    raster = rates[:len(rates) // per * per].reshape(-1, per, M).mean(1)
    return clean(out), np.round(255 * raster).astype(np.uint8)


def main():
    """Run every model under every condition in parallel; save metrics and rasters."""
    suite = sys.argv[1] if len(sys.argv) > 1 else "models"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, os.cpu_count() // 2)
    specs = [dict(suite=suite, model=m, condition=c, seed=0)
        for c, m in product(CONDITIONS, SUITES[suite])]
    with Pool(workers, initializer=lower_priority) as pool:
        results = pool.map(run, specs, chunksize=1)
    rows, rasters = zip(*results)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(cells=M, inputs=N, h=H, sample=SAMPLE, sync_window=SYNC, alpha=ALPHA,
        blocks=STANDARD)
    name = "population" + ("" if suite == "models" else f"-{suite}")
    (OUT / f"{name}.json").write_text(json.dumps(dict(meta=meta, rows=rows)) + "\n")
    np.savez_compressed(OUT / f"{name}.npz",
        **{f"{r['model']}_{r['condition']}": x for r, x in zip(rows, rasters)})
    for r in rows:
        print(r["model"], r["condition"], "decode", r["decode"], "decode z", r["decode_z"],
            "sync", [b["sync"] and round(b["sync"], 2) for b in r["blocks"]])


if __name__ == "__main__":
    main()
