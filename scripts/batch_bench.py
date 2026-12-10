"""Throughput of the batched model (arlu/population.py) on the best available device.

Usage: python scripts/batch_bench.py [THREADS]   (CPU threads default to half the cores)
Prints steps per second and synapse updates per second (and per second of model time at
h = 0.01) for a few network sizes, in float32.
"""
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arlu.population import cell_params, device, stack  # noqa: E402


CASES = [  # (sizes, batch)
    ([100, 100], 1), ([100, 100], 64), ([100, 1000], 1), ([1000, 1000], 1),
    ([100, 1000, 1000], 1), ([1000, 1000, 1000], 8)]
STEPS = 200


def bench(sizes, batch, dev):
    """Steps per second for a recurrent network of random cells on random sparse input."""
    gen = torch.Generator().manual_seed(0)
    params = [cell_params(m, random=True, gen=gen) for m in sizes[1:]]
    net = stack(sizes, recurrent=True, params=params, batch=batch, w0=0.5, spread=0.5,
        gen=gen, device=dev)
    X = (torch.rand((STEPS, batch, sizes[0]), generator=gen) < 0.1).float().to(dev)
    net.step(X[0], 0.01)  # warm up
    start = time.perf_counter()
    for x in X:
        net.step(x, 0.01)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return STEPS / (time.perf_counter() - start)


def main():
    """Run every case; print rates."""
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count() // 2)
    dev = device()
    print(f"device {dev}, {torch.get_num_threads()} threads")
    for sizes, batch in CASES:
        synapses = batch * sum((n + m) * m for n, m in zip(sizes[:-1], sizes[1:]))
        rate = bench(sizes, batch, dev)
        print(f"sizes {sizes} batch {batch}: {synapses:,} synapses, {rate:,.0f} steps/s, "
            f"{rate * synapses:.2e} synapse updates/s, {rate / 100:.1f}x real time at h 0.01")


if __name__ == "__main__":
    main()
