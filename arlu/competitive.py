"""Competitive neuron: a cell that learns to produce a target drive from noisy input.

State: weights w (signed, unclipped), a bias b, one cell resource R in [0, 1], a slow average q
of the input power, and the firing latch y. The learned (intended) drive is z = w·x + b; the
effective drive is d = R z. The cell starts firing at d >= 1 and stops below 1 - hyst
(hysteresis); firing drains R at a constant rate gamma and R recovers toward 1 at rho.

Weights and bias follow normalized LMS toward a target drive T for z: the threshold
(self-regulation) unless a control signal is given. The bias is the weight of a constant input
of 1, so it learns the drive held without input. Updates are scaled by R² (plasticity fades as
the resource runs out) and normalized by max(q, ‖x‖² + 1): weak input (noise alone) is scaled by
the remembered power, and a step never exceeds a normalized LMS step. Fatigue gates firing, not learning: the
cell does not raise its weights to make up for a depleted resource.

Arrays broadcast: w (..., N), b, R, q, y (...), and any parameter may be an array of shape (...)
for populations of cells with their own parameters. Input x is shared (N,) or per cell (..., N),
e.g. masked by each cell's connectivity.
"""
from dataclasses import dataclass, fields, replace

import numpy as np

from arlu.model import THRESHOLD


@dataclass(frozen=True)
class Params:
    """Rates per second."""
    eta: float = 0.01   # plasticity rate
    rho: float = 0.05   # resource recovery; also the rate of the input-power average q
    gamma: float = 0.1  # resource depletion while firing
    hyst: float = 0.05  # hysteresis: once firing, the cell stops only below drive 1 - hyst
    eps: float = 0.01   # normalization regularizer

    def __post_init__(self):
        values = [np.asarray(getattr(self, f.name), float) for f in fields(self)]
        if not all(np.isfinite(v).all() and (v >= 0).all() for v in values):
            raise ValueError("parameters must be finite and nonnegative")
        if np.any(np.asarray(self.eps) <= 0) or np.any(np.asarray(self.hyst) >= THRESHOLD):
            raise ValueError("eps must be positive and hyst below the threshold")


@dataclass(frozen=True)
class State:
    """Weights w (..., N); resource R, input-power average q, firing latch y, and bias b, each
    (...)."""
    w: np.ndarray
    R: np.ndarray
    q: np.ndarray
    y: np.ndarray
    b: np.ndarray = 0.0

    @classmethod
    def rest(cls, w):
        """Rested, silent cells with weights w and no bias; no input seen yet (q = 0)."""
        w = np.asarray(w, float)
        zeros = np.zeros(w.shape[:-1])
        return cls(w=w, R=zeros + 1.0, q=zeros, y=zeros, b=zeros)


def col(v):
    """A per-cell value as a column, to broadcast against per-synapse arrays."""
    return np.asarray(v, float)[..., None]


def rates(s, x, p, T=THRESHOLD):
    """Time derivatives of w, b, R, q at state s for target T, with learned drive z, effective
    drive d, activation a, and error e = T - z."""
    z = (s.w * x).sum(-1) + s.b
    d = s.R * z
    a = (d >= THRESHOLD - p.hyst * s.y).astype(float)
    e = T - z

    # Learning: normalized LMS on z, faded by the resource, normalized by remembered power;
    # the bias is the weight of a constant input of 1
    power = (x * x).sum(-1) + 1.0
    gain = p.eta * s.R ** 2 / (p.eps + s.R ** 2 * np.maximum(s.q, power))
    dw = col(gain * e) * x
    db = gain * e

    # Resource: recovery toward 1, constant drain while firing; input power: slow average
    dR = p.rho * (1 - s.R) - p.gamma * a
    dq = p.rho * (power - s.q)
    return dict(w=dw, b=db, R=dR, q=dq, z=z, d=d, a=a, e=e)


def step(s, x, h, p, T=THRESHOLD):
    """Simultaneous Euler step of length h; R kept in [0, 1], the latch takes the activation
    used. Returns the new state and the rates dict (z, d, a, e used)."""
    r = rates(s, x, p, T)
    new = State(w=s.w + h * r["w"], R=np.clip(s.R + h * r["R"], 0.0, 1.0), q=s.q + h * r["q"],
        y=r["a"], b=s.b + h * r["b"])
    return new, r


def window(s, X, h, p, T=THRESHOLD):
    """Discrete-window integration over inputs X (K, N): R, q, and the latch step every h with
    w and b held fixed; their derivatives accumulate and apply once at the end. Returns the state and
    per-step z and a."""
    dw, db, zs, As = np.zeros_like(s.w), 0.0, [], []
    for x in X:
        r = rates(s, x, p, T)
        dw, db = dw + h * r["w"], db + h * r["b"]
        s = replace(s, R=np.clip(s.R + h * r["R"], 0.0, 1.0), q=s.q + h * r["q"], y=r["a"])
        zs.append(r["z"])
        As.append(r["a"])
    return replace(s, w=s.w + dw, b=s.b + db), np.array(zs), np.array(As)
