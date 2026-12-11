"""Estimator cell: learns to map noisy input to a target drive, and fires on surprise.

The cell's output is its estimate z = w·x + b of a target T (for example the next value of a
pixel). Weights and bias follow normalized LMS on the error e = T - z; the bias reads a constant
input of 1. Firing is a surprise signal: the cell fires when R |e| >= theta and, once firing,
stops below theta - hyst. Firing drains the cell resource R (recovery toward 1 at rho), which
adapts the surprise signal and fades plasticity (gain ∝ R²). Updates are normalized by
max(q, ‖x‖² + 1), q a slow average of the input power.

Ablations through parameters: gamma = 0 keeps R at 1 (no resource), hyst = 0 (no hysteresis).
Learning is gated from outside with `learn` (per cell or shared, 0 to 1).

Arrays broadcast: w (..., N), b, R, q, y (...); parameters may be arrays of shape (...).
"""
from dataclasses import dataclass, fields

import numpy as np


@dataclass(frozen=True)
class Params:
    """Rates per second; theta and hyst in units of the target."""
    eta: float = 1.0    # plasticity rate
    rho: float = 0.05   # resource recovery; also the rate of the input-power average q
    gamma: float = 0.1  # resource depletion while firing
    theta: float = 0.25  # surprise threshold on R |e|
    hyst: float = 0.05  # once firing, the cell stops only below theta - hyst
    eps: float = 0.01   # normalization regularizer

    def __post_init__(self):
        values = [np.asarray(getattr(self, f.name), float) for f in fields(self)]
        if not all(np.isfinite(v).all() and (v >= 0).all() for v in values):
            raise ValueError("parameters must be finite and nonnegative")
        if np.any(np.asarray(self.eps) <= 0) or np.any(np.asarray(self.hyst) >= self.theta):
            raise ValueError("eps must be positive and hyst below theta")


@dataclass(frozen=True)
class State:
    """Weights w (..., N); bias b, resource R, input-power average q, firing latch y (...)."""
    w: np.ndarray
    b: np.ndarray
    R: np.ndarray
    q: np.ndarray
    y: np.ndarray

    @classmethod
    def rest(cls, w):
        """Rested, silent cells with weights w and no bias; no input seen yet."""
        w = np.asarray(w, float)
        zeros = np.zeros(w.shape[:-1])
        return cls(w=w, b=zeros, R=zeros + 1.0, q=zeros, y=zeros)


def estimate(s, x):
    """The cells' estimates z = w·x + b."""
    return (s.w * x).sum(-1) + s.b


def step(s, x, T, h, p, learn=1.0):
    """Euler step of length h on input x with target T; learning scaled by `learn`. Returns the
    new state, the estimate z made before the step, and the surprise activation a."""
    z = estimate(s, x)
    e = T - z
    a = (s.R * np.abs(e) >= p.theta - p.hyst * s.y).astype(float)

    # Learning: normalized LMS on z, faded by the resource, gated from outside
    power = (x * x).sum(-1) + 1.0
    gain = learn * p.eta * s.R ** 2 / (p.eps + s.R ** 2 * np.maximum(s.q, power))
    w, b = s.w + h * (gain * e)[..., None] * x, s.b + h * gain * e

    # Resource: recovery toward 1, drain while surprised; input power: slow average
    R = np.clip(s.R + h * (p.rho * (1 - s.R) - p.gamma * a), 0.0, 1.0)
    q = s.q + h * p.rho * (power - s.q)
    return State(w=w, b=b, R=R, q=q, y=a), z, a
