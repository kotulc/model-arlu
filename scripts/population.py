"""Record named population experiments for the replay page (docs/archive/dashboards/v3-population.mdx).

Usage: python scripts/population.py NAME [NAME ...]   (or "all"; CPU threads: half the cores)
Writes site/assets/populations/NAME.json and refreshes index.json there. Runs on the best
device; GPU builds of torch live in their own environment (see the user guide).
"""
import base64
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arlu import stimuli  # noqa: E402
from arlu.population import Layer, Network, cell_params, device  # noqa: E402
from arlu.record import record, residual, synchrony  # noqa: E402


H, SAMPLE, SYNC = 0.01, 0.2, 30.0  # step, sample (s), synchrony window (s)
SNAP, FIELDS = 30.0, 48             # receptive-field snapshot interval (s), cells shown
OUT = ROOT / "site" / "assets" / "populations"


def block(pattern, length, period=10.0, duration=2.0):
    """One stimulus block, as in arlu.stimuli.protocol."""
    return dict(pattern=pattern, length=length, duration=duration, period=period,
        amplitude=1.0, onset=0.0)


# Rest, habituation and novelty, rest, a cycle of patterns, noise
STANDARD = [block("off", 120), block("top", 300), block("bottom", 120), block("top", 120),
    block("off", 120), block("cycle", 300), block("noise", 120)]

# Layers: cells, feedforward and lateral starting weights (mean, spread), lateral density
TWO = "200 random cells on the 10×10 input, then 50 on their output. Starting weights give a "\
    "half field a drive near 2. "
EXPERIMENTS = {
    "feedforward": dict(title="Two layers, feedforward", about=TWO + "No lateral connections.",
        layers=[dict(cells=200, ff=(0.04, 0.04), rec=None),
            dict(cells=50, ff=(0.033, 0.033), rec=None)],
        blocks=STANDARD, seed=0),
    "sparse": dict(title="Two layers, sparse lateral",
        about=TWO + "Each cell also reads 2% of its own layer, through small signed weights.",
        layers=[dict(cells=200, ff=(0.04, 0.04), rec=(0.0, 0.02, 0.02)),
            dict(cells=50, ff=(0.033, 0.033), rec=(0.0, 0.02, 0.02))],
        blocks=STANDARD, seed=0),
    "dense": dict(title="Two layers, dense lateral",
        about=TWO + "Each cell also reads every cell of its own layer, through small signed "
            "weights.",
        layers=[dict(cells=200, ff=(0.04, 0.04), rec=(0.0, 0.02, 1.0)),
            dict(cells=50, ff=(0.033, 0.033), rec=(0.0, 0.02, 1.0))],
        blocks=STANDARD, seed=0),
}


def build(spec, gen, dev):
    """Network of random cells; per layer, feedforward starting weights (mean, spread) and
    lateral ones (mean, spread, density), or no lateral connections (rec None)."""
    layers, n = [], stimuli.SIDE ** 2
    recurrent = spec["layers"][0]["rec"] is not None
    for L in spec["layers"]:
        m, (mean, spread), rec = L["cells"], L["ff"], L["rec"]
        w0, sd, dens = [mean] * n, [spread] * n, [1.0] * n
        if recurrent:
            w0, sd, dens = w0 + [rec[0]] * m, sd + [rec[1]] * m, dens + [rec[2]] * m
        layers.append(Layer(len(w0), m, params=cell_params(m, random=True, gen=gen), w0=w0,
            spread=sd, density=dens, gen=gen, device=dev))
        n = m
    return Network(layers, recurrent)


def encode(a, dtype):
    """Base64 of an array's bytes, row-major."""
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def rounded(a, digits=4):
    """List of floats rounded for JSON, NaN as None."""
    return [None if np.isnan(v) else round(float(v), digits) for v in a]


def run(name):
    """Record one experiment and write its replay file; returns its index entry."""
    spec, dev = EXPERIMENTS[name], device()
    gen = torch.Generator().manual_seed(spec["seed"])
    net = build(spec, gen, dev)
    X = stimuli.protocol(spec["blocks"], H)
    stride = round(SAMPLE / H)

    start = time.perf_counter()
    rec = record(net, X, H, stride, round(SNAP / H), FIELDS)
    seconds = time.perf_counter() - start

    # Spontaneous rate: firing share in "off" blocks
    off = np.zeros(len(rec["rates"][0]), bool)
    t = 0.0
    for b in spec["blocks"]:
        if b["pattern"] == "off":
            off[round(t / SAMPLE):round((t + b["length"]) / SAMPLE)] = True
        t += b["length"]

    layers = []
    for L, rates, cells in zip(net.layers, rec["rates"], rec["cells"]):
        P = {k: rounded(v.cpu().numpy()) for k, v in L.P.items()}
        lateral = rates.shape[1] if net.recurrent else 0
        locked = residual(rates, spec["blocks"], SAMPLE)
        layers.append(dict(cells=rates.shape[1], inputs=L.w.shape[2] - lateral,
            raster=encode(np.round(255 * rates), np.uint8),
            sync=rounded(synchrony(rates, round(SYNC / SAMPLE)), 3),
            sync_residual=rounded(synchrony(locked, round(SYNC / SAMPLE)), 3),
            params=P, rate=rounded(rates.mean(0), 3), spont=rounded(rates[off].mean(0), 3),
            period=rounded(cells["period"], 2), cv=rounded(cells["cv"], 2),
            onsets=cells["onsets"].astype(int).tolist()))

    # First-layer receptive fields: feedforward weights, as int8 scaled by `scale`
    snaps = rec["snaps"][:, :, :stimuli.SIDE ** 2]
    scale = float(np.abs(snaps).max()) or 1.0
    fields = dict(every=SNAP, cells=FIELDS, scale=scale,
        data=encode(np.round(127 * snaps / scale), np.int8))

    T = sum(b["length"] for b in spec["blocks"])
    data = dict(name=name, title=spec["title"], about=spec["about"], h=H, dt=SAMPLE,
        n=len(rec["rates"][0]), T=T, blocks=spec["blocks"], sync_window=SYNC, layers=layers,
        fields=fields, device=str(dev), seconds=round(seconds, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(data, separators=(",", ":")))
    print(f"{name}: {T} s simulated in {seconds:.0f} s on {dev}; "
        + "; ".join(f"layer {i + 1} rate {np.mean(L['rate']):.2f}, spont "
            f"{np.nanmean(np.array(L['spont'], float)):.2f}" for i, L in enumerate(layers)))
    return dict(name=name, title=spec["title"], about=spec["about"], T=T)


def main():
    """Record the named experiments and refresh the index of all recorded ones."""
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    names = list(EXPERIMENTS) if sys.argv[1:] == ["all"] else sys.argv[1:]
    for name in names:
        run(name)
    index = [dict(name=k, title=v["title"], about=v["about"],
        T=sum(b["length"] for b in v["blocks"]))
        for k, v in EXPERIMENTS.items() if (OUT / f"{k}.json").exists()]
    (OUT / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
