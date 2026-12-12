"""Estimator layer: a population of estimator cells stepped together in torch, on any device.

Each cell reads an input vector of length n (a patch, a masked full input, or anything the
caller assembles) and estimates its target with K dendritic branches:

    u_k = w_k·x,   z = b + sum_k s_k relu(u_k)   (K = 1: z = b + w·x, the linear cell)

With a `bound` (lo, hi), the estimate is squashed into the range plus a margin m on each side:
z = c + r tanh((z - c) / r), c the range centre, r its half-width times (1 + m). The slope is 1
at the centre, and learning ignores it (the error drives the update as for the unbounded cell),
so saturated cells keep learning.

Branch signs s_k are fixed: alternating +1, -1 when `signed`, else all +1. Each branch learns by
the cell's own error while active (normalized LMS through the active branches, as in
arlu.estimator); the bias reads a constant input of 1. With `leak` > 0, an inactive branch
whose sign agrees with the error (it would reduce the error if active) learns at that fraction:
a cell whose branches of one sign are all off can recover, and cells that are right are not
disturbed (estimates are unchanged). Surprise fires when e² >= theta² (v +
eps), v the squared error averaged while learning.

Layouts, by the weight shape:
- shared: one set of K branches for every cell (a convolution when inputs are patches).
- per cell: each cell its own branches (locally connected on patches, or fully connected on a
  shared input, optionally masked).
- groups: cells with the same group id (`groups`, (P,)) share one set of branches, e.g. one
  set per channel (a multi-channel convolution); overrides `shared`.
Updates are the sum of the cells' gated updates divided by the gate mass of each weight set
(at least 1): a mean over the cells that learn, so gating most cells off does not shrink the
step, while a lone cell's gate still scales it. With `pooling` "surprise", shared and grouped
updates weight each cell by its graded surprise e² / (v + eps): uniform errors give the mean,
while a few badly wrong cells (a small object in a large frame) dominate instead of being
diluted by every cell that predicts noise correctly.

Defaults (adopted 2026-12-11): K 4, signed, shared, estimate bounded to [0, 1] with margin 0.1
(bound None: unbounded), leak 0.1. A shared layer needs per-cell inputs (patches) or a mask; on one
unmasked input every cell would be identical.

Learning is gated from outside (`learn`: a number, (P,), or (B, P), e.g. another pool's
surprise) and, optionally, by the cell's own surprise (`on_surprise`: learn only when
surprised).

A layer above can set this layer's targets: `wish` turns its errors into the change it wants in
its inputs, so hidden cells stay ordinary estimators.

Initial weights: normal with std scale / sqrt(n); by default scale 0.5, or 0 for K 1 (hidden
K 1 layers need a nonzero scale, or every cell stays the same).

Parameters eta, rho, theta, eps, h, leak: scalars, or (P,) tensors for per-cell values (h
scales each cell's contribution to its weight set's update).

Shapes: inputs X (B, P, n) for P cells and a batch of B independent copies (or (B, n), read by
every cell); targets T (B, P).
"""
import torch


class EstimatorLayer:
    """P estimator cells with K branches each."""

    def __init__(self, n, P, k=4, shared=True, signed=True, mask=None, eta=1.0, rho=0.05,
            theta=2.0, eps=0.01, h=0.1, scale=None, bound=(0.0, 1.0), margin=0.1, groups=None,
            leak=0.1, pooling="mean", gen=None, **opts):
        opts = dict(dtype=torch.float64, device="cpu") | opts
        self.k, self.shared, self.pooling = k, shared, pooling
        self.eta, self.rho, self.theta, self.eps, self.h, self.leak = (torch.as_tensor(x, **opts)
            for x in (eta, rho, theta, eps, h, leak))  # scalars or per-cell (P,)
        self.bound = None if bound is None else ((bound[0] + bound[1]) / 2,
            (bound[1] - bound[0]) / 2 * (1 + margin))  # centre, half-width
        self.group = None if groups is None else torch.as_tensor(groups, device=opts["device"])
        cells = 1 if shared else P
        if self.group is not None:
            self.shared, cells = False, int(self.group.max()) + 1
        scale = (0.5 if k > 1 else 0.0) if scale is None else scale
        std = scale / n ** 0.5
        self.w = torch.randn((cells, k, n), generator=gen, **opts) * std
        self.b = torch.zeros(cells, **opts)
        sign = torch.ones(k, **opts)
        if signed and k > 1:
            sign[1::2] = -1.0
        self.sign = sign
        self.mask = None if mask is None else torch.as_tensor(mask, **opts)  # (P, n)
        self.q, self.v = torch.zeros(P, **opts), torch.zeros(P, **opts)
        self.m, self.s = torch.zeros(P, **opts), torch.zeros(P, **opts)  # target mean, spread

    def inputs(self, X):
        """Per-cell inputs (B, P, n): a shared input broadcast to every cell, then masked."""
        if X.dim() == 2:
            if (self.shared or self.group is not None) and self.mask is None:
                raise ValueError("a shared layer needs per-cell inputs or a mask")
            X = X[:, None].expand(-1, len(self.q), -1)
        return X if self.mask is None else X * self.mask

    def estimate(self, X, cells=None):
        """Branch drives u (B, P, K) and estimates z (B, P) for per-cell inputs X (of the
        `cells`, an index tensor, when given)."""
        P = len(self.q) if cells is None else len(cells)
        if self.group is None:
            w, b = (self.w, self.b) if self.shared or cells is None else (self.w[cells],
                self.b[cells])
        else:
            g = self.group if cells is None else self.group[cells]
            w, b = self.w[g], self.b[g]
        u = torch.einsum("bpn,pkn->bpk", X, w.expand(P, -1, -1))
        z = b + (u if self.k == 1 else self.sign * torch.relu(u)).sum(-1)
        if self.bound is not None:
            c, r = self.bound
            z = c + r * torch.tanh((z - c) / r)
        return u, z

    def step(self, X, T, learn=1.0, on_surprise=False):
        """Estimate from X, learn toward T (gated by `learn`, and by own surprise if
        `on_surprise`); returns estimates z and surprise a (B, P), both from the state before
        the step."""
        X = self.inputs(X)
        u, z = self.estimate(X)
        e = T - z
        a = (e * e >= self.theta ** 2 * (self.v + self.eps)).to(z.dtype)
        learn = torch.as_tensor(learn, dtype=z.dtype, device=z.device) * (a if on_surprise else 1)

        # Normalized LMS through the active branches (all of them for the linear cell)
        leak = self.leak[:, None] if self.leak.dim() else self.leak
        on = torch.ones_like(u) if self.k == 1 else torch.where(u > 0, 1.0,
            leak * (self.sign * e[..., None] > 0).to(u.dtype))
        power = (X * X).sum(-1) * on.sum(-1).clamp(min=1) + 1.0
        gain = learn * self.h * self.eta / (self.eps + torch.maximum(self.q, power))  # (B, P)
        ge = gain * e
        mass = torch.broadcast_to(learn, ge.shape)
        if self.pooling == "surprise" and (self.shared or self.group is not None):
            weight = e * e / (self.v + self.eps)  # graded surprise: weights of shared updates
            ge, mass = ge * weight, mass * weight
        floor = 1.0 if self.pooling == "mean" else float(self.eps.min())
        if self.shared:  # one weight set, without per-cell intermediates
            mass = mass.sum().clamp(min=floor)
            dw = torch.einsum("bp,bpk,bpn->kn", ge, on * self.sign, X)[None] / mass
            db = (ge.sum() / mass).reshape(1)
        else:
            dw = torch.einsum("bp,bpk,bpn->pkn", ge, on * self.sign, X)
            db, mass = ge.sum(0), mass.sum(0)
            if self.group is not None:  # pool cells into their group's weight set
                G = len(self.b)
                dw = dw.new_zeros(G, *dw.shape[1:]).index_add_(0, self.group, dw)
                db = db.new_zeros(G).index_add_(0, self.group, db)
                mass = mass.new_zeros(G).index_add_(0, self.group, mass)
            mass = mass.clamp(min=1 if self.group is None else floor)
            dw, db = dw / mass[:, None, None], db / mass
        self.w += dw
        self.b += db

        # Slow averages (over the batch) of input power and, while learning, squared error and
        # the target's mean and spread
        rate = self.h * self.rho
        self.q += rate * (power.mean(0) - self.q)
        gate = torch.broadcast_to(learn, e.shape)  # per example, so a gated-off one adds nothing
        self.v += rate * (gate * (e * e - self.v)).mean(0)
        self.s += rate * (gate * ((T - self.m) ** 2 - self.s)).mean(0)
        self.m += rate * (gate * (T - self.m)).mean(0)
        return z, a

    def wish(self, X, e):
        """Change of the inputs (B, P, n) that each cell's error e (B, P) asks for: normalized
        LMS with the roles of input and weights swapped. Sent down, it sets the targets of the
        cells that produced those inputs (their estimate plus the wish)."""
        w = (self.w if self.group is None else self.w[self.group]).expand(len(self.q), -1, -1)
        if self.k > 1:
            on = (torch.einsum("bpn,pkn->bpk", X, w) > 0) * self.sign
            w = torch.einsum("bpk,pkn->bpn", on, w)
        else:
            w = w[None, :, 0]
        return e[..., None] * w / ((w * w).sum(-1, keepdim=True) + 1.0)

    def skill(self, cells=slice(None)):
        """Share of the target's spread the cells explain, 1 - sum v / sum s (as R²): 0 before
        any learning, about 0 for cells that learned nothing however well calibrated their
        surprise."""
        return float(1 - (self.v[cells].sum() + self.eps) / (self.s[cells].sum() + self.eps))
