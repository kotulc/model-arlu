"""Per-dynamic pools: one pool per action or direction, learning only under its control signal.

Worlds: shift (pools: left, right; per-cell label = direction of the nearest bump within RAD + 1,
cells without a bump nearby learn in every pool) and action with persistent actions (pools:
-1, 0, +1; switch probability SWITCH). Pool cells read this frame's patch only, so the dynamic
must come from the pool.

Test, learning off and no control signal; the pool is picked by:
- oracle: the true label (unlabelled cells: the mean of the pools).
- surprise: the lowest recent surprise rate (binary a).
- error: the lowest recent graded error e² / (v + eps).
Rates use last frame's results only, smoothed at SMOOTH; shift routes per cell (patch mean),
action per pool (mean over cells). Ties take the mean of the tied pools.
References: one pool reading this frame only, and one with full information (two frames, or the
action one-hot).

Usage: python scripts/dynamics.py [WORKERS] -> results/estimator/dynamics.json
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
from world import H, P, RAD, TEST, TRAIN, action, observe, r2, shift  # noqa: E402


OUT = ROOT / "results" / "estimator"
IDX = (np.arange(P)[:, None] + np.arange(-RAD, RAD + 1)) % P
SWITCH, SMOOTH = 0.05, 0.5


def frames(rng, world, T):
    """Noisy observations, clean frames, per-cell labels (T, P; -1 none), and actions."""
    if world == "shift":
        F, (pos, vel) = shift(rng, T, track=True)
        d = np.abs(np.arange(P)[None, :, None] - pos[:T, None])  # (T, P, objects)
        d = np.minimum(d, P - d)
        near = d.argmin(-1)
        lab = (np.take_along_axis(vel[:T, None].repeat(P, 1), near[..., None], -1)[..., 0] > 0)
        lab = np.where(d.min(-1) <= RAD + 1, lab.astype(int), -1)
        acts = None
    else:
        F, acts = action(rng, T, switch=SWITCH)
        lab = np.repeat(acts[:, None], P, 1)
    return torch.as_tensor(observe(rng, F, (0.1, 0.1))), F, lab, acts


def inputs(O, t, mode, acts):
    """Per-cell inputs (1, P, n): this frame's patch, plus the last frame or the action."""
    X = [O[t][IDX]]
    if mode == "full":
        X.append(O[t - 1][IDX] if acts is None else
            torch.eye(3, dtype=O.dtype)[acts[t]].expand(P, 3))
    return torch.cat(X, 1)[None]


def route(Z, S, lab, world):
    """Estimates (T, P) from pools' estimates Z and signals S (K, T, P), picking the lowest
    recent signal (or the label when `lab` is given); returns estimates and the weight on the
    pools as (K, T, P)."""
    if lab is not None:
        W = np.stack([(lab == k) | (lab < 0) for k in range(len(Z))]).astype(float)
    else:
        S = S[:, :, IDX].mean(-1) if world == "shift" else S.mean(-1, keepdims=True)
        R = np.zeros_like(S)
        for t in range(1, S.shape[1]):  # smoothed, from last frame's signals only
            R[:, t] = R[:, t - 1] + SMOOTH * (S[:, t - 1] - R[:, t - 1])
        W = np.broadcast_to(R == R.min(0), Z.shape).astype(float)
    W /= W.sum(0)
    return (W * Z).sum(0), W


def run(spec):
    """Train one setup; test frozen with each routing."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(spec["seed"])
    gen = torch.Generator().manual_seed(spec["seed"])
    world, mode = spec["world"], spec["mode"]
    n = 2 * RAD + 1 + (0 if mode != "full" else 2 * RAD + 1 if world == "shift" else 3)
    K = (2 if world == "shift" else 3) if mode == "pools" else 1
    pools = [EstimatorLayer(n, P, h=H, gen=gen) for _ in range(K)]

    def phase(T, learn):
        O, F, lab, acts = frames(rng, world, T)
        Z, A, G = (np.empty((K, T - 1, P)) for _ in range(3))
        for t in range(1, T):
            X, T_ = inputs(O, t, mode, acts), O[t + 1][None]
            for k, L in enumerate(pools):
                gate = learn * torch.as_tensor((lab[t] == k) | (lab[t] < 0) if K > 1 else 1.0,
                    dtype=O.dtype)
                z, a = L.step(X, T_, gate)
                Z[k, t - 1], A[k, t - 1] = z[0].numpy(), a[0].numpy()
                G[k, t - 1] = ((T_ - z) ** 2 / (L.v + L.eps))[0].numpy()
        return Z, A, G, F[2:T + 1], lab[1:]

    phase(TRAIN, 1.0)
    Z, A, G, F, lab = phase(TEST, 0.0)
    out = dict(spec)
    if K == 1:
        return dict(out, r2=float(r2(Z[0], F)))
    on = lab >= 0
    for name, S, L in (("oracle", None, lab), ("surprise", A, None), ("error", G, None)):
        Zr, W = route(Z, S, L, world)
        out[f"r2_{name}"] = float(r2(Zr, F))
        out[f"pick_{name}"] = float(np.take_along_axis(W, np.maximum(lab, 0)[None], 0)[0][on]
            .mean())
    # Surprise on own vs other dynamics, in cells with a bump in their patch next frame
    own, near = np.stack([lab == k for k in range(K)]), on & (F[:, IDX].max(-1) > 0)
    out["fire_own"] = float(A[own & near].mean())
    out["fire_other"] = float(A[~own & near].mean())
    return out


def main():
    """Pools and both references on each world, 3 seeds."""
    from capacity import lower_priority
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, os.cpu_count() // 2)
    specs = [dict(world=w, mode=m, seed=s) for w, m, s in product(("shift", "action"),
        ("one frame", "full", "pools"), (0, 1, 2))]
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(run, specs, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dynamics.json").write_text(json.dumps(rows) + "\n")
    for r in rows:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
