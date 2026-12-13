"""Surprise-gated learning between estimator pools on the shift world.

Sequential regimes: objects move at speed 1 for PHASE frames, then at speed 2 for PHASE frames.
Conditions:
- single: one pool, always learning.
- single on surprise: one pool learning only when it is surprised.
- pair ungated: pools A and B, both always learning.
- pair B gated: A always learns; B learns only where A is surprised (same frame).
- pair gated: as B gated, and in phase 2 A learns only where it was not surprised last frame.
- pair A frozen: A's learning is switched off in phase 2 (consolidated); B always learns then.
- pair residual: A frozen in phase 2; B learns A's error T - z_A where A is surprised; the
  output is z_A + z_B (B starts near 0).
- pair recruit: no phases: A learns while its surprise rate stays below RECRUIT times its
  baseline (a slow average of that rate while it learns); otherwise A holds and B learns.
In phase 1, B learns only in the ungated pair. Other pairs predict with the pool whose recent
surprise rate (smoothed over about 10 frames) is lower.

Also stationary (speed 1 throughout): single vs single on surprise, accuracy and update share.

Usage: python scripts/surprise_gate.py [WORKERS] -> results/estimator/surprise-gate.json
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
from world import H, P, RAD, TEST, observe, r2, shift  # noqa: E402


OUT = ROOT / "results" / "estimator"
PHASE, SIGMA, SMOOTH, RECRUIT = 10000, 0.1, 0.1, 3.0
IDX = torch.as_tensor((np.arange(P)[:, None] + np.arange(-RAD, RAD + 1)) % P)
CONDITIONS = ("single", "single on surprise", "pair ungated", "pair B gated", "pair gated",
    "pair A frozen", "pair residual", "pair recruit")


def frames(rng, speeds, block):
    """Noisy observations, clean frames, and the regime per frame, for blocks of `block` frames
    at each speed in turn."""
    F, lab = [], []
    for s in speeds:
        f, _ = shift(rng, block, speed=s)
        F.append(f[:-1])
        lab += [s] * block
    F = np.concatenate(F + [f[-1:]])
    return torch.as_tensor(observe(rng, F, (SIGMA, SIGMA))), F, np.array(lab)


def run(spec):
    """Train one condition on its schedule; test frozen on each regime and on alternation."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(spec["seed"])
    gen = torch.Generator().manual_seed(spec["seed"])
    cond = spec["condition"]
    pair = cond.startswith("pair")
    pools = [EstimatorLayer(4 * RAD + 2, P, h=H, gen=gen) for _ in range(2 if pair else 1)]
    residual = cond == "pair residual"
    if residual:
        pools[1].w *= 0.1
    rate, base = [0.0] * len(pools), [1.0]  # surprise rates; A baseline, settles as A learns

    def go(O, learn, phase=1):
        """Step through observations; returns the routed estimate, each pool's estimate, and
        the share of cells that learned per pool."""
        Z, each = np.empty((len(O) - 1, P)), np.empty((len(pools), len(O) - 1, P))
        used, prev_a = np.zeros(len(pools)), torch.zeros(1, P, dtype=O.dtype)
        for t in range(1, len(O) - 1):
            X = torch.cat([O[t][IDX], O[t - 1][IDX]], 1)[None]
            T = O[t + 1][None]
            if not pair:
                z, a = pools[0].step(X, T, learn, on_surprise=learn and cond.endswith("surprise"))
                zs, As = [z], [a]
                used[0] += (float(a.mean()) if cond.endswith("surprise") else 1.0) * learn
            else:
                frozen = phase == 2 and cond in ("pair A frozen", "pair residual")
                if cond == "pair recruit":  # A holds while surprised well above its baseline
                    frozen = rate[0] > RECRUIT * base[0]
                    if learn and not frozen:
                        base[0] += 0.001 * (rate[0] - base[0])
                gate_a = learn * (0.0 if frozen else (1 - prev_a) if cond == "pair gated"
                    and phase == 2 else 1.0)
                za, aa = pools[0].step(X, T, gate_a)
                gate_b = learn * (1.0 if cond in ("pair ungated", "pair A frozen") and (
                    phase == 2 or cond == "pair ungated") else float(frozen)
                    if cond == "pair recruit" else aa if phase == 2 else 0.0)
                zb, ab = pools[1].step(X, T - za if residual else T, gate_b)
                zs, As, prev_a = [za, za + zb if residual else zb], [aa, ab], aa
                used += [float(torch.as_tensor(g).mean()) for g in (gate_a, gate_b)]
            # Route by the lower recent surprise rate (known one frame late); residual: A + B
            best = 1 if residual else int(np.argmin(rate))
            Z[t] = zs[best][0].numpy()
            for i, (z, a) in enumerate(zip(zs, As)):
                each[i, t] = z[0].numpy()
                rate[i] += SMOOTH * (float(a.mean()) - rate[i])
        return Z, each, used / (len(O) - 2)

    if spec["schedule"] == "sequential":
        out = dict(spec)
        for phase, speed in ((1, 1), (2, 2)):
            O, _, _ = frames(rng, [speed], PHASE)
            _, _, used = go(O, 1.0, phase)
            out[f"learned_{phase}"] = used.tolist()
        for name, speeds in (("speed1", [1]), ("speed2", [2]), ("alternate", [1, 2] * 5)):
            O, F, _ = frames(rng, speeds, TEST // len(speeds) * (1 if len(speeds) == 1 else 2))
            Z, each, _ = go(O, 0.0)
            out[f"r2_{name}"] = r2(Z[1:], F[2:])
            out[f"pools_{name}"] = [r2(e[1:], F[2:]) for e in each]
    else:
        O, _, _ = frames(rng, [1], 2 * PHASE)
        _, _, used = go(O, 1.0)
        O, F, _ = frames(rng, [1], TEST)
        Z, _, _ = go(O, 0.0)
        out = dict(spec, learned_1=used.tolist(), r2_speed1=r2(Z[1:], F[2:]))
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def main():
    """Every condition on the sequential schedule, and single pools on the stationary one."""
    from capacity import lower_priority
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, os.cpu_count() // 2)
    specs = [dict(schedule="sequential", condition=c, seed=s) for c, s in product(CONDITIONS,
        (0, 1, 2))]
    specs += [dict(schedule="stationary", condition=c, seed=s) for c, s in product(
        CONDITIONS[:2], (0, 1, 2))]
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(run, specs, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "surprise-gate.json").write_text(json.dumps(rows) + "\n")
    for r in rows:
        print(r["schedule"], r["condition"], r["seed"], {k: (np.round(v, 3).tolist()
            if isinstance(v, (list, float)) else v) for k, v in r.items() if k[:2] in ("r2",
            "le", "po")})


if __name__ == "__main__":
    main()
