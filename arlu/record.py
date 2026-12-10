"""Record a population run for replay and analysis: sampled firing of every cell, the timing of
firing episodes at full resolution, and snapshots of first-layer input weights.

Runs one copy (batch 1) of an arlu.population.Network on the network's device; everything is
gathered on the device and copied back once at the end.
"""
import numpy as np
import torch


def record(net, X, h, stride, snap_every=0, snap_cells=0):
    """Run net on input frames X (T, n_in); returns, per layer, firing rates (samples of
    `stride` steps, (n, M)) and episode stats per cell (onsets, mean period and CV of onset
    intervals), plus first-layer weight snapshots (K, snap_cells, n_in) every snap_every steps."""
    first = net.layers[0]
    dev, dtype = first.w.device, first.w.dtype
    X = torch.as_tensor(X, dtype=dtype, device=dev)
    T, n_in, n = len(X), X.shape[1], len(X) // stride
    zeros = lambda *shape: torch.zeros(shape, dtype=torch.float64, device=dev)
    sizes = [L.y.shape[1] for L in net.layers]
    rates = [zeros(n, M) for M in sizes]
    last = [torch.full((M,), float("nan"), dtype=torch.float64, device=dev) for M in sizes]
    stats = [dict(onsets=zeros(M), s1=zeros(M), s2=zeros(M)) for M in sizes]
    snaps = []

    for k in range(n * stride):
        prev = [L.y[0] for L in net.layers]
        ys = net.step(X[k][None], h)
        for i, y in enumerate(ys):
            rates[i][k // stride] += y[0]

            # Episode onsets: rising edges; intervals between consecutive onsets
            on = (y[0] > prev[i]).double()
            gap = torch.nan_to_num(k * h - last[i], nan=0.0) * on
            seen = on * ~torch.isnan(last[i])
            S = stats[i]
            S["onsets"] += on
            S["s1"] += gap * seen
            S["s2"] += gap ** 2 * seen
            last[i] = torch.where(on > 0, k * h, last[i])
        if snap_every and k % snap_every == 0:
            snaps.append(first.w[0, :snap_cells, :n_in].clone())

    out = dict(rates=[(r / stride).float().cpu().numpy() for r in rates], cells=[])
    for S in stats:
        count = (S["onsets"] - 1).clamp(min=1)
        mean = S["s1"] / count
        sd = (S["s2"] / count - mean ** 2).clamp(min=0).sqrt()
        valid = S["onsets"] > 2  # at least two intervals
        out["cells"].append(dict(onsets=S["onsets"].cpu().numpy(),
            period=torch.where(valid, mean, torch.nan).cpu().numpy(),
            cv=torch.where(valid, sd / mean, torch.nan).cpu().numpy()))
    out["snaps"] = torch.stack(snaps).float().cpu().numpy() if snaps else None
    return out


def synchrony(rates, window):
    """Synchrony χ per window of `window` samples (Golomb 2007): the standard deviation of the
    population rate over the root mean variance of single cells; near 1/√M for independent
    cells, 1 when all move together. NaN where no cell varies."""
    n = len(rates) // window
    out = np.full(n, np.nan)
    for j in range(n):
        r = rates[j * window:(j + 1) * window]
        single = r.var(0).mean()
        if single > 0:
            out[j] = np.sqrt(r.mean(1).var() / single)
    return out


def residual(rates, blocks, dt):
    """Rates minus their stimulus-locked mean: within each block, the mean over presentations
    at each phase of the period (five periods for a cycle); for rest, the block mean."""
    out, start = rates.copy(), 0
    for b in blocks:
        n = round(b["length"] / dt)
        seg = out[start:start + n]
        cycle = 5 if b["pattern"] == "cycle" else 1
        period = n if b["pattern"] == "off" else round(cycle * b["period"] / dt)
        k = n // period
        if k > 1:
            locked = seg[:k * period].reshape(k, period, -1)
            locked -= locked.mean(0)
            seg[:k * period] = locked.reshape(k * period, -1)
            if k * period < n:
                seg[k * period:] -= seg[k * period:].mean(0)
        else:
            seg -= seg.mean(0)
        start += n
    return out
