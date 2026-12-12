"""Bank: M pools of the same shape held in one estimator layer, for batched use and selection.

Pool m is cells m P .. (m + 1) P - 1 and weight sets m G .. (m + 1) G - 1 (`groups` (P,) gives
each cell's set within its pool; None: one set per pool). Every pool reads the same per-cell
inputs. Traits that may vary by pool (eta, theta, leak, h) are per-cell tensors, so pools with
different traits still learn in one call.

- `estimate(X, slots, within)`: estimates of the chosen pools in one call, (B, len(slots), P),
  optionally of some of their cells only.
- `step(X, T, learn)`: all pools learn in one call; targets and gates per pool or shared.
- `vary(m, scale)`: pool m's traits varied: eta, theta, h scaled by exp(N(0, scale)), leak
  moved by N(0, scale / 6) (within [0, 1]); scale 0.3 for clones, larger for new candidates.
- `clone(src, dst)`: pool dst becomes a varied copy of pool src (weights and statistics).
"""
import math

import torch

from arlu.layer import EstimatorLayer


VARIED = ("eta", "theta", "h", "leak")


class Bank:
    """M pools of P cells sharing their inputs."""

    def __init__(self, n, P, M, groups=None, rng=None, **opts):
        self.n, self.P, self.M = n, P, M
        groups = torch.zeros(P, dtype=torch.long) if groups is None else torch.as_tensor(groups)
        self.G = int(groups.max()) + 1
        ids = torch.cat([groups + m * self.G for m in range(M)])
        traits = {name: opts.pop(name) for name in VARIED if name in opts}
        self.layer = EstimatorLayer(n, M * P, groups=ids, **opts)
        for name, value in traits.items():  # per cell, so pools can differ later
            setattr(self.layer, name, torch.full((M * P,), float(value), dtype=torch.float64))
        for name in VARIED:
            if name not in traits:
                v = getattr(self.layer, name)
                setattr(self.layer, name, v.expand(M * P).clone() if v.dim() == 0 else v)
        self.rng = rng

    def cells(self, slots, within=None):
        """Cell indices of the pools `slots` (a sequence), in order (only the cells `within`,
        indices inside a pool, when given)."""
        within = torch.arange(self.P) if within is None else torch.as_tensor(within)
        return torch.cat([m * self.P + within for m in slots])

    def estimate(self, X, slots, within=None):
        """Estimates (B, len(slots), P') of the chosen pools for per-cell inputs X (B, P', n)
        of all their cells, or only of the cells `within` (P' of them)."""
        z = self.layer.estimate(X.repeat(1, len(slots), 1), self.cells(slots, within))[1]
        return z.reshape(len(X), len(slots), -1)

    def step(self, X, T, learn):
        """Every pool learns from inputs X (B, P, n) toward targets T and gated by learn, both
        broadcast to (B, M, P) (e.g. T (B, 1, P): the same for every pool; learn (1, M, 1): per
        pool); returns the estimates (B, M, P) from before the step."""
        shape = (len(X), self.M, self.P)
        T, learn = (torch.broadcast_to(torch.as_tensor(v, dtype=torch.float64), shape)
            .reshape(len(X), -1) for v in (T, learn))
        z, _ = self.layer.step(X.repeat(1, self.M, 1), T, learn)
        return z.reshape(shape)

    def vary(self, m, scale=0.3):
        """Vary pool m's traits."""
        cells = self.cells([m])
        for name in VARIED:
            v, noise = getattr(self.layer, name), scale * float(self.rng.standard_normal())
            v[cells] = (v[cells] + noise / 6).clamp(0, 1) if name == "leak" else (v[cells]
                * math.exp(noise))

    def clone(self, src, dst):
        """Pool dst becomes a varied copy of pool src."""
        L, s, d = self.layer, self.cells([src]), self.cells([dst])
        gs, gd = slice(src * self.G, (src + 1) * self.G), slice(dst * self.G, (dst + 1) * self.G)
        L.w[gd], L.b[gd] = L.w[gs], L.b[gs]
        for name in ("q", "v", "m", "s"):
            getattr(L, name)[d] = getattr(L, name)[s]
        self.vary(dst)
