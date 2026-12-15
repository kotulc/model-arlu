"""Pool configurations on the shift world, wired with arlu.network.

Every pool: layer defaults (K 4, signed, shared, estimate bounded to [0, 1]), radius-2
patches. Scored on the output pool's estimate of the next frame, learning off.

Configs (pool: reads -> target; "ahead": predicts its target one frame ahead):
- two frames: in: this and last frame -> next (feedforward reference).
- memory: in: this frame, own last estimate -> next.
- memory feedback: as memory, plus hid's estimate; hid: in's estimate and surprise -> next.
- hidden ahead: as memory feedback, but hid predicts in's estimate one frame ahead.
- decoder: memory, plus dec: in's estimate and surprise -> next; output dec.
- encoder-decoder: hidden ahead, plus dec: in's and hid's estimates -> next; output dec.
- encoder-decoder now: as encoder-decoder, but in estimates this frame (denoises) and reads
  hid's prediction instead of its own last estimate; hid carries the dynamics.
- two frames decoder: two frames, plus dec as in decoder.
Each at 1 and 3 settling steps per frame.

Usage: python scripts/configs.py [WORKERS] -> results/estimator/configs.json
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
from world import H, P, RAD, TEST, TRAIN, observe, r2, shift  # noqa: E402


OUT = ROOT / "results" / "estimator"
IDX = torch.as_tensor((np.arange(P)[:, None] + np.arange(-RAD, RAD + 1)) % P)
ENC = {"in": (["obs", "in.z-1", "hid.z"], "next"), "hid": (["in.z", "in.a"], "in.z")}
DEC = {"dec": (["in.z", "in.a"], "next")}
CONFIGS = {  # name: (pools {name: (signals read through patches, target)}, ahead, output)
    "two frames": ({"in": (["obs", "obs-1"], "next")}, (), "in"),
    "memory": ({"in": (["obs", "in.z-1"], "next")}, (), "in"),
    "memory feedback": (ENC | {"hid": (["in.z", "in.a"], "next")}, (), "in"),
    "hidden ahead": (ENC, ("hid",), "in"),
    "decoder": ({"in": (["obs", "in.z-1"], "next")} | DEC, (), "dec"),
    "encoder-decoder": (ENC | {"dec": (["in.z", "hid.z"], "next")}, ("hid",), "dec"),
    "encoder-decoder now": ({"in": (["obs", "hid.z"], "obs"), "hid": (["in.z", "in.a"], "in.z"),
        "dec": (["in.z", "hid.z"], "next")}, ("hid",), "dec"),
    "two frames decoder": ({"in": (["obs", "obs-1"], "next")} | DEC, (), "dec"),
}


def build(config, gen, settle):
    """A network of the config's pools."""
    wiring, ahead, _ = CONFIGS[config]
    pools = {name: EstimatorLayer(len(src) * (2 * RAD + 1), P, h=H, gen=gen)
        for name, (src, _) in wiring.items()}
    reads = {name: [(s, IDX) for s in src] for name, (src, _) in wiring.items()}
    targets = {name: target for name, (_, target) in wiring.items()}
    return Network(pools, reads, targets, settle, ahead)


def run(spec):
    """Train one config; score the output pool's estimate frozen at σ 0 and 0.1."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(spec["seed"])
    net = build(spec["config"], torch.Generator().manual_seed(spec["seed"]), spec["settle"])
    net.reset()
    out = CONFIGS[spec["config"]][2]

    def phase(T, sigma, learn):
        F, _ = shift(rng, T)
        O = torch.as_tensor(observe(rng, F, (sigma, sigma)))[:, None]
        Z = np.empty((T - 1, P))
        for t in range(1, T):
            s = net.step(dict(obs=O[t], next=O[t + 1]), {name: learn for name in net.pools})
            Z[t - 1] = s[out + ".z"][0].numpy()
        return Z, F[2:T + 1]

    phase(TRAIN, 0.1, 1.0)
    return dict(spec, **{f"r2_{sigma}": float(r2(*phase(TEST, sigma, 0.0)))
        for sigma in (0.0, 0.1)})


def main():
    """Every config at 1 and 3 settling steps, 3 seeds."""
    from capacity import lower_priority
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, os.cpu_count() // 2)
    specs = [dict(config=c, settle=s, seed=seed) for c, s, seed in product(CONFIGS, (1, 3),
        (0, 1, 2))]
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(run, specs, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "configs.json").write_text(json.dumps(rows) + "\n")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
