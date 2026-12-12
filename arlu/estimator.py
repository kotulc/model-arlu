"""Estimator cell: learns to map noisy input to a target drive, and fires on surprise.

The cell's output is its estimate z = w·x + b of a target T (for example the next value of a
pixel). Weights and bias follow normalized LMS on the error e = T - z; the bias reads a constant
input of 1. Updates are normalized by max(q, ‖x‖² + 1), q a slow average of the input power.

Firing is a surprise signal, in either direction: e² >= theta² (v + eps), where v is a running
average of e² taken only while learning (surprise as a z-score against the error spread the cell
calibrated as it learned). q and v average at rate rho.
Learning is gated from outside with `learn` (per cell or shared, 0 to 1).

Arrays broadcast: w (..., N), b, q, v (...); parameters may be arrays of shape (...).
"""
from dataclasses import dataclass, fields

import numpy as np


@dataclass(frozen=True)
class Params:
    """Rates per second; theta in units of the calibrated error spread."""
    eta: float = 1.0    # plasticity rate
    rho: float = 0.05   # rate of the input-power and error-variance averages
    theta: float = 2.0  # surprise threshold
    eps: float = 0.01   # normalization regularizer; error-variance floor

    def __post_init__(self):
        values = [np.asarray(getattr(self, f.name), float) for f in fields(self)]
        if not all(np.isfinite(v).all() and (v >= 0).all() for v in values):
            raise ValueError("parameters must be finite and nonnegative")
        if np.any(np.asarray(self.eps) <= 0):
            raise ValueError("eps must be positive")


@dataclass(frozen=True)
class State:
    """Weights w (..., N); bias b, input-power average q, error variance v (...)."""
    w: np.ndarray
    b: np.ndarray
    q: np.ndarray
    v: np.ndarray

    @classmethod
    def rest(cls, w):
        """Cells with weights w, no bias, no input or error seen yet."""
        w = np.asarray(w, float)
        zeros = np.zeros(w.shape[:-1])
        return cls(w=w, b=zeros, q=zeros, v=zeros)


def estimate(s, x):
    """The cells' estimates z = w·x + b."""
    return (s.w * x).sum(-1) + s.b


def step(s, x, T, h, p, learn=1.0):
    """Euler step of length h on input x with target T; learning scaled by `learn`. Returns the
    new state, the estimate z made before the step, and the surprise activation a."""
    z = estimate(s, x)
    e = T - z
    a = (e * e >= p.theta ** 2 * (s.v + p.eps)).astype(float)

    # Learning: normalized LMS on z, gated from outside
    power = (x * x).sum(-1) + 1.0
    gain = learn * p.eta / (p.eps + np.maximum(s.q, power))
    w, b = s.w + h * (gain * e)[..., None] * x, s.b + h * gain * e

    # Slow averages of input power and (while learning) squared error
    q, v = s.q + h * p.rho * (power - s.q), s.v + h * p.rho * learn * (e * e - s.v)
    return State(w=w, b=b, q=q, v=v), z, a
