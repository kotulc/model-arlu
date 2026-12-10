"""Check that the batched torch model (arlu/population.py) matches the numpy model, cell by cell.

Usage: python scripts/batch_parity.py
Runs a recurrent two-layer network of random cells (one a pacemaker) on two different stimulus
protocols at once, with partial connectivity, in float64; steps every cell with arlu.model.step
on the same inputs and compares activations and final state. Runs on the best device.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arlu import stimuli  # noqa: E402
from arlu.model import Params, State, step  # noqa: E402
from arlu.population import cell_params, device, stack  # noqa: E402


H, SECONDS, SIZES = 0.01, 120, [100, 6, 4]
BLOCK = {"period": 10.0, "amplitude": 1.0}
PROTOCOLS = [[{"pattern": "top", "length": SECONDS, "duration": 2.0, **BLOCK}],
    [{"pattern": "cycle", "length": SECONDS, "duration": 4.0, **BLOCK}]]


def reference(net, X):
    """Step every cell of `net` (before running it) with the numpy model; returns activations
    per layer (T, B, M) and final states [layer][batch][cell]."""
    T, B, _ = X.shape
    cells = [[[State(w=L.w[b, j].cpu().numpy(), w0=L.w0[b, j].cpu().numpy(),
        m=L.m[j].cpu().numpy(), R=1.0, u=np.ones(L.w.shape[2]), v=1.0, y=0.0)
        for j in range(L.w.shape[1])] for b in range(B)] for L in net.layers]
    params = [[Params(**{k: float(v[j].cpu()) for k, v in L.P.items()})
        for j in range(L.w.shape[1])] for L in net.layers]
    ys = [np.zeros((T, B, L.w.shape[1])) for L in net.layers]

    for t in range(T):
        for b in range(B):
            x = X[t, b].cpu().numpy()
            for i, L in enumerate(net.layers):
                prev = np.array([c.y for c in cells[i][b]])  # own activations, previous step
                inp = np.concatenate([x, prev]) if net.recurrent else x
                for j, P in enumerate(params[i]):
                    cells[i][b][j], snap = step(cells[i][b][j], inp, 0.0, P, H)
                    ys[i][t, b, j] = snap["y"]
                x = ys[i][t, b]
    return ys, cells


def main():
    """Compare activations and final states; exit non-zero on a mismatch."""
    gen = torch.Generator().manual_seed(0)
    params = [cell_params(m, random=True, gen=gen) for m in SIZES[1:]]
    params[0]["b"][0] = 1.1  # one pacemaker in the first layer
    net = stack(SIZES, recurrent=True, params=params, batch=len(PROTOCOLS), w0=0.3,
        spread=0.5, density=0.7, gen=gen, device=device(), dtype=torch.float64)

    frames = [stimuli.protocol(p, H) for p in PROTOCOLS]
    X = torch.tensor(np.stack(frames, axis=1), device=net.layers[0].w.device)
    ref_y, ref_cells = reference(net, X)
    ys = net.run(X, H)

    ok = True
    for i, (L, y, ry) in enumerate(zip(net.layers, ys, ref_y)):
        y = y.cpu()
        flips = int((y.numpy() != ry).sum())
        err = max(max(np.abs(L.w[b, j].cpu().numpy() - c.w).max(),
            np.abs(L.w0[b, j].cpu().numpy() - c.w0).max(),
            np.abs(L.u[b, j].cpu().numpy() - c.u).max(),
            abs(float(L.R[b, j]) - c.R), abs(float(L.v[b, j]) - c.v))
            for b, row in enumerate(ref_cells[i]) for j, c in enumerate(row))
        rate = y.mean(0).numpy().round(2).tolist()
        print(f"{L.w.device} layer {i + 1}: activation mismatches {flips}, "
            f"max state diff {err:.1e}, firing share per copy and cell {rate}")
        ok &= flips == 0 and err < 1e-9
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
