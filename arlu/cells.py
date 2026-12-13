"""Cells of three models behind one interface, for side-by-side studies.

Each class holds M cells reading N shared inputs, with weights `w` (M, N), a cell resource
`resource` (M,), and step(x, h) -> (d, y): the drive and activation used, each (M,).

| Kind | Model | Resource reported |
|---|---|---|
| baseline | v3 (arlu.model), stepped by arlu.population.Layer | mean synaptic resource u |
| scratch | arlu.scratch_cell, batched here | cell resource R |
| competitive | arlu.competitive | cell resource R |

`make` builds M cells with default or random intrinsic parameters (rates ×/÷ SPREAD).
"""
import numpy as np
import torch

from arlu import competitive, scratch_cell
from arlu.model import THRESHOLD
from arlu.population import Layer, cell_params


KINDS = ("baseline", "scratch", "competitive")
SPREAD = 2.0
RANDOM = {"scratch": ("recovery", "depletion", "eta", "competition", "hysteresis"),
    "competitive": ("eta", "rho", "gamma", "hyst")}


class Baseline:
    """v3 cells through the batched torch layer (float64, CPU)."""

    def __init__(self, w, P, mask):
        M, N = w.shape
        self.layer = Layer(N, M, params=P, dtype=torch.float64)
        self.layer.m = torch.as_tensor(mask, dtype=torch.float64)
        self.layer.w = torch.as_tensor(w * mask, dtype=torch.float64)[None].clone()
        self.layer.w0 = self.layer.w.clone()

    @property
    def w(self):
        return self.layer.w[0].numpy()

    @property
    def resource(self):
        return self.layer.u[0].mean(1).numpy()

    def step(self, x, h):
        L, xt = self.layer, torch.as_tensor(x, dtype=torch.float64)
        d = (L.w[0] * L.m * L.u[0]) @ xt + L.P["b"] * L.v[0]  # drive before the step
        y = L.step(xt[None], h)[0]
        return d.numpy(), y.numpy()


class Scratch:
    """Scratch cells: arlu.scratch_cell.step, vectorized over cells with per-cell parameters."""

    def __init__(self, w, P, mask):
        self.w, self.P, self.m = np.array(w * mask, float), P, mask
        self.resource = np.ones(len(w))
        self.firing = np.zeros(len(w), bool)

    def step(self, x, h):
        P, R, x = self.P, self.resource, self.m * x  # x per cell (M, N)
        d = R * (self.w * x).sum(1)
        self.firing = d >= THRESHOLD - np.where(self.firing, P["hysteresis"], 0.0)
        self.resource = np.where(self.firing, np.maximum(0.0, R - h * P["depletion"]),
            1.0 - (1.0 - R) * np.exp(-h * P["recovery"]))
        e = THRESHOLD - d
        dw = (e * R)[:, None] * x - (P["competition"] * np.abs(e))[:, None] * self.w * self.m
        self.w = self.w + h * P["eta"][:, None] * dw
        return d, self.firing.astype(float)


class Competitive:
    """Competitive cells (arlu.competitive); step takes an optional target drive T for z (a
    control signal; default the threshold)."""

    def __init__(self, w, P, mask):
        self.s, self.P, self.m = competitive.State.rest(w * mask), P, mask

    @property
    def w(self):
        return self.s.w

    @property
    def resource(self):
        return self.s.R

    def step(self, x, h, T=THRESHOLD):
        self.s, r = competitive.step(self.s, self.m * x, h, self.P, T)
        self.z = r["z"]  # learned drive used this step
        return r["d"], r["a"]


def params(kind, M, random=False, seed=0, **overrides):
    """Per-cell parameters for M cells: defaults, or random cells (rates log-uniform ×/÷ SPREAD
    around the defaults; for the baseline also the bias b, as in arlu.population)."""
    rng = np.random.default_rng(seed)
    if kind == "baseline":
        gen = torch.Generator().manual_seed(seed)
        return cell_params(M, random=random, gen=gen, **overrides)

    base = vars(scratch_cell.Params() if kind == "scratch" else competitive.Params())
    P = {k: np.full(M, float(v)) for k, v in base.items()}
    if random:
        for k in RANDOM[kind]:
            P[k] = P[k] * SPREAD ** rng.uniform(-1, 1, M)
        hyst = "hysteresis" if kind == "scratch" else "hyst"
        P[hyst] = np.minimum(P[hyst], 0.99)
    P.update({k: np.broadcast_to(np.asarray(v, float), (M,)).copy()
        for k, v in overrides.items()})
    return P if kind == "scratch" else competitive.Params(**P)


def make(kind, w, random=False, seed=0, mask=None, **overrides):
    """Cells of `kind` with starting weights w (M, N), parameters from `params`, and an
    optional connectivity mask (M, N) of 0/1 (default: every cell reads every input)."""
    w = np.atleast_2d(w)
    mask = np.ones_like(w) if mask is None else np.asarray(mask, float)
    P = params(kind, len(w), random, seed, **overrides)
    return {"baseline": Baseline, "scratch": Scratch, "competitive": Competitive}[kind](
        w, P, mask)
