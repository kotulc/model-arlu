"""Estimator layer on the world benchmark: branches K, signed or positive branch sums, shared or
per-cell weights, and bounded recurrence; plus step timing at scale. Squash suite: the estimate
bounded to [0, 1] by a tanh with margin m, vs unbounded.

Each pixel's cell reads its patch and, by task: the previous frame's patch (shift), the action
one-hot (action), or neighbours' last estimates (shift, recurrent; bounded: clipped to [0, 1]).
Training noise σ 0.1; tests frozen at σ 0 and 0.1; surprise on a novel speed.

Usage: python scripts/layer_bench.py [WORKERS]   -> results/estimator/layer.json
       python scripts/layer_bench.py squash [WORKERS] -> results/estimator/layer-squash.json
       python scripts/layer_bench.py time [DEVICE] -> results/estimator/layer-time-DEVICE.json
"""
import json
import os
import sys
import time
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
from world import H, P, RAD, TEST, TRAIN, action, auc, observe, r2, shift  # noqa: E402


OUT = ROOT / "results" / "estimator"
IDX = torch.as_tensor((np.arange(P)[:, None] + np.arange(-RAD, RAD + 1)) % P)


def specs():
    """Branches and layouts on both tasks; recurrence on shift."""
    out = []
    for task, k, shared, signed in product(("shift", "action"), (1, 2, 4, 8), (False, True),
            (False, True)):
        if k == 1 and signed:
            continue
        out.append(dict(task=task, wiring="input", k=k, shared=shared, signed=signed))
    for k, shared, bounded in product((1, 4, 8), (False, True), (False, True)):
        out.append(dict(task="shift", wiring="recurrent bounded" if bounded else "recurrent",
            k=k, shared=shared, signed=True))
    return [dict(s, seed=seed) for s in out for seed in (0, 1, 2)]


def squash_specs():
    """Unbounded vs tanh-bounded estimates (margins 0.1, 0.25) at K 1 and 4, on each wiring."""
    tasks = (("shift", "input"), ("shift", "recurrent"), ("action", "input"))
    return [dict(task=t, wiring=w, k=k, shared=True, signed=True, margin=m, seed=seed)
        for (t, w), k, m, seed in product(tasks, (1, 4), (None, 0.1, 0.25), (0, 1, 2))]


def run(spec):
    """Train one layer; score learning speed, frozen accuracy, and surprise."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(spec["seed"])
    gen = torch.Generator().manual_seed(spec["seed"])
    world = {"shift": shift, "action": action}[spec["task"]]
    n = 2 * (2 * RAD + 1) if spec["task"] == "shift" else 2 * RAD + 1 + 3
    L = EstimatorLayer(n, P, k=spec["k"], shared=spec["shared"], signed=spec["signed"], h=H,
        bound=None if spec.get("margin") is None else (0.0, 1.0), margin=spec.get("margin") or 0,
        gen=gen)
    recurrent, bound = spec["wiring"].startswith("recurrent"), "bounded" in spec["wiring"]

    def phase(T, sigma, learn, **kw):
        F, acts = world(rng, T, **kw)
        O = torch.as_tensor(observe(rng, F, (sigma, sigma)))
        Z, A, z = torch.empty(T, P, dtype=O.dtype), torch.empty(T, P, dtype=O.dtype), O[0] * 0
        for t in range(T):
            if spec["task"] == "action":
                extra = torch.eye(3, dtype=O.dtype)[acts[t]].expand(P, 3)
            elif recurrent:
                extra = (z.clamp(0, 1) if bound else z)[IDX]
            else:
                extra = O[t - 1][IDX]
            X = torch.cat([O[t][IDX], extra], 1)[None]
            zt, at = L.step(X, O[t + 1][None], learn)
            Z[t], A[t], z = zt[0], at[0], zt[0]
        return Z.numpy(), A.numpy(), F

    Z, _, F = phase(TRAIN, 0.1, 1.0)
    finite = bool(np.isfinite(Z).all())
    out = dict(spec, early=r2(Z[:1000], F[1:1001]), mid=r2(Z[1000:3000], F[1001:3001]),
        late=r2(Z[-2000:], F[-2000:]), finite=finite)
    for sigma in (0.0, 0.1):
        Z, A, F = phase(TEST, sigma, 0.0)
        out[f"r2_{sigma}"], out[f"fire_{sigma}"] = r2(Z, F[1:]), A.mean()
    familiar = A.mean(1)
    Z, A, F = phase(TEST, 0.1, 0.0, speed=2)
    out["auc_speed2"] = auc(familiar, A.mean(1))
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def timing(device):
    """Seconds per learning step for layers of P cells, n 10 inputs, K branches, batch 1."""
    rows, n = [], 10
    for cells, k, shared in product((1024, 16384, 262144), (1, 4, 16), (False, True)):
        L = EstimatorLayer(n, cells, k=k, shared=shared, device=device, dtype=torch.float32)
        X = torch.rand(1, cells, n, device=device)
        T = torch.rand(1, cells, device=device)
        for _ in range(3):
            L.step(X, T)
        reps = 20
        sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
        sync()
        t0 = time.perf_counter()
        for _ in range(reps):
            L.step(X, T)
        sync()
        rows.append(dict(device=device, cells=cells, k=k, shared=shared,
            seconds=(time.perf_counter() - t0) / reps))
        print(rows[-1])
    return rows


def main():
    """Run the comparison in parallel, or the timing on one device."""
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "time":
        device = sys.argv[2] if len(sys.argv) > 2 else "cpu"
        torch.set_num_threads(max(1, os.cpu_count() // 2))
        (OUT / f"layer-time-{device}.json").write_text(json.dumps(timing(device)) + "\n")
        return
    from capacity import lower_priority
    squash = len(sys.argv) > 1 and sys.argv[1] == "squash"
    args = sys.argv[2:] if squash else sys.argv[1:]
    workers = int(args[0]) if args else max(1, os.cpu_count() // 2)
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(run, squash_specs() if squash else specs(), chunksize=1)
    (OUT / ("layer-squash.json" if squash else "layer.json")).write_text(json.dumps(rows) + "\n")
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
