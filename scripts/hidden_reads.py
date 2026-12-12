"""Random reads in a hidden pool: does relay through a hidden pool reward non-local reads?

Input pool "in" (local, shared): this frame and its own last estimate (radius-2 patches) -> next
frame. Hidden pool "hid" (per-cell weights): in's estimate and surprise through its own index
set (hetero.connect layouts) -> next frame. Roles:
- decoder: hid is the output.
- feedback: in also reads hid's estimate (local patch); in is the output.
Reference: in alone. Shift world (or echo), σ 0.1; scored frozen on the output's next-frame
estimate.

Usage: python scripts/hidden_reads.py [WORKERS] -> results/estimator/hidden-reads.json
       python scripts/hidden_reads.py echo [WORKERS] -> results/estimator/hidden-reads-echo.json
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
from arlu.network import Network  # noqa: E402
from hetero import ECHO, WORLDS, connect  # noqa: E402
from world import H, P, RAD, TEST, TRAIN, observe, r2  # noqa: E402


OUT = ROOT / "results" / "estimator"
IDX = torch.as_tensor((np.arange(P)[:, None] + np.arange(-RAD, RAD + 1)) % P)
LAYOUTS = ("local", "near", "random 5", "random 10", "random 16", "full")


def build(spec, rng, gen):
    """Input pool, plus a hidden pool with sampled reads in the spec's role."""
    reads = {"in": [("obs", IDX), ("in.z-1", IDX)]}
    pools = {}
    if spec["role"] != "alone":
        idx = torch.as_tensor(connect(rng, spec["layout"]))
        reads["hid"] = [("in.z", idx), ("in.a", idx)]
        if spec["role"] == "feedback":
            reads["in"].append(("hid.z", IDX))
        pools["hid"] = EstimatorLayer(2 * idx.shape[1], P, shared=False, h=H, gen=gen)
    pools = {"in": EstimatorLayer(len(reads["in"]) * (2 * RAD + 1), P, h=H, gen=gen)} | pools
    return Network(pools, reads, {name: "next" for name in pools})


def run(spec):
    """Train one network; score the output pool frozen at σ 0.1."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(spec["seed"])
    net = build(spec, rng, torch.Generator().manual_seed(spec["seed"]))
    net.reset()
    out = "hid" if spec["role"] == "decoder" else "in"

    def phase(T, learn):
        F, _ = WORLDS[spec["world"]](rng, T)
        O = torch.as_tensor(observe(rng, F, (0.1, 0.1)))[:, None]
        Z = np.empty((T - 1, P))
        for t in range(1, T):
            s = net.step(dict(obs=O[t], next=O[t + 1]), {name: learn for name in net.pools})
            Z[t - 1] = s[out + ".z"][0].numpy()
        return Z, F[2:T + 1]

    phase(TRAIN, 1.0)
    return dict(spec, r2=float(r2(*phase(TEST, 0.0))))


def main():
    """Each role and hidden layout, plus the input pool alone; 3 seeds."""
    from capacity import lower_priority
    world = "echo" if sys.argv[1:2] == ["echo"] else "shift"
    args = sys.argv[2:] if world == "echo" else sys.argv[1:]
    workers = int(args[0]) if args else max(1, os.cpu_count() // 2)
    specs = [dict(role="alone", layout="-")] + [dict(role=r, layout=c) for r, c in product(
        ("decoder", "feedback"), ECHO if world == "echo" else LAYOUTS)]
    specs = [dict(s, world=world, seed=seed) for s in specs for seed in (0, 1, 2)]
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(run, specs, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    name = "hidden-reads-echo" if world == "echo" else "hidden-reads"
    (OUT / f"{name}.json").write_text(json.dumps(rows) + "\n")
    for role, layout in dict.fromkeys((r["role"], r["layout"]) for r in rows):
        v = [r["r2"] for r in rows if (r["role"], r["layout"]) == (role, layout)]
        print(f"{role:9} {layout:10} {min(v):.2f}-{max(v):.2f}")


if __name__ == "__main__":
    main()
