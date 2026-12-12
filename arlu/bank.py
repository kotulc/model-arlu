"""Bank: M pools of the same shape held in one estimator layer, for batched use and selection.

Pool m is cells m P .. (m + 1) P - 1 and weight sets m G .. (m + 1) G - 1 (`groups` (P,) gives
each cell's set within its pool, in equal consecutive blocks; None: one set per pool). Every
pool reads the same per-cell inputs, so one matrix product per set serves all pools. Traits that may vary by pool (eta, theta, h) are per-cell tensors, so pools with
different traits still learn in one call.

- `estimate(X, slots)`: estimates of the chosen pools in one call, (B, len(slots), P).
- `step(X, T, learn)`: all pools learn in one call; targets and gates per pool or shared.
- `vary(m, scale)`: pool m's traits varied: eta, theta, h scaled by exp(N(0, scale)); scale
  0.3 for clones, larger for new candidates.
- `clone(src, dst)`: pool dst becomes a varied copy of pool src (weights and statistics).
"""
import math

import torch

from arlu.layer import EstimatorLayer


VARIED = ("eta", "theta", "h")


class Bank:
    """M pools of P cells sharing their inputs."""

    def __init__(self, n, P, M, groups=None, rng=None, **opts):
        self.n, self.P, self.M = n, P, M
        groups = torch.zeros(P, dtype=torch.long) if groups is None else torch.as_tensor(groups)
        self.G = int(groups.max()) + 1
        if not torch.equal(groups, torch.arange(self.G).repeat_interleave(P // self.G)):
            raise ValueError("groups must be equal, consecutive blocks of cells")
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

    def cells(self, m):
        """Cells of pool m."""
        return slice(m * self.P, (m + 1) * self.P)

    def estimate(self, X, slots):
        """Estimates (B, len(slots), P') of the chosen pools for per-cell inputs X (B, P', n);
        pools with one weight set take any number of cells P'."""
        return self.drive(X, slots)[1].transpose(1, 2)

    def drive(self, X, slots):
        """Branch drives (B, P', len(slots), K) and estimates (B, P', len(slots))."""
        L, G, S, (B, P, n) = self.layer, self.G, len(slots), X.shape
        pick = torch.as_tensor(slots)
        w = L.w.reshape(self.M, G, L.k, n)[pick].transpose(0, 1).reshape(G, S * L.k, n)
        b = L.b.reshape(self.M, G)[pick]  # (S, G)
        u = X.reshape(B, G, P // G, n) @ w.transpose(1, 2)  # (B, G, P' / G, S K)
        u = u.reshape(B, G, P // G, S, L.k)
        return u.reshape(B, P, S, L.k), L.sum(u, b.T[:, None]).reshape(B, P, S)

    def step(self, X, T, learn, seen=None):
        """Every pool learns from inputs X (B, P, n) toward targets T and gated by learn, both
        broadcast to (B, M, P) (e.g. T (B, 1, P): the same for every pool; learn (1, M, 1): per
        pool); returns the estimates (B, M, P) from before the step. `seen`: what `drive` gave
        for X and every pool, if already known."""
        L, G, M, (B, P, n) = self.layer, self.G, self.M, X.shape
        T, learn = (torch.broadcast_to(torch.as_tensor(v, dtype=torch.float64), (B, M, P))
            .reshape(B, -1) for v in (T, learn))
        u, z = self.drive(X, range(M)) if seen is None else seen
        u, z = u.transpose(1, 2).reshape(B, M * P, -1), z.transpose(1, 2).reshape(B, -1)
        push, ge, mass, _ = L.lesson(u, z, T, (X * X).sum(-1).repeat(1, M), learn)

        # Sum over the batch and the cells of each weight set
        push = push.reshape(B, M, G, P // G, -1).permute(2, 1, 4, 0, 3).reshape(G, -1, B * P // G)
        dw = push @ X.reshape(B, G, P // G, n).transpose(0, 1).reshape(G, -1, n)  # (G, M K, n)
        dw = dw.reshape(G, M, -1, n).transpose(0, 1).reshape(M * G, -1, n)
        L.apply(dw, *(v.reshape(B, M * G, -1).sum((0, 2)) for v in (ge, mass)))
        return z.reshape(B, M, P)

    def vary(self, m, scale=0.3):
        """Vary pool m's traits."""
        cells = self.cells(m)
        for name in VARIED:
            getattr(self.layer, name)[cells] *= math.exp(scale * float(self.rng.standard_normal()))

    def clone(self, src, dst):
        """Pool dst becomes a varied copy of pool src."""
        L, s, d = self.layer, self.cells(src), self.cells(dst)
        gs, gd = slice(src * self.G, (src + 1) * self.G), slice(dst * self.G, (dst + 1) * self.G)
        L.w[gd], L.b[gd] = L.w[gs], L.b[gs]
        for name in ("v", "m", "s"):
            getattr(L, name)[d] = getattr(L, name)[s]
        self.vary(dst)
