"""Single-resource threshold cell. Inputs are already combined by the experiment."""
from dataclasses import dataclass
from math import exp

import numpy as np

from arlu.model import THRESHOLD


@dataclass(frozen=True)
class Params:
    recovery: float = 0.05
    depletion: float = 0.1
    eta: float = 0.3
    competition: float = 0.025
    hysteresis: float = 0.05

    def __post_init__(self):
        if not all(np.isfinite(v) for v in vars(self).values()):
            raise ValueError("parameters must be finite")
        if min(self.recovery, self.depletion, self.eta, self.competition) < 0:
            raise ValueError("rates must be nonnegative")
        if not 0 < self.hysteresis < THRESHOLD:
            raise ValueError("invalid hysteresis width")


@dataclass(frozen=True)
class State:
    w: np.ndarray
    R: float = 1.0
    firing: bool = False


def step(s, u, p, h):
    """Start-of-step drive and latch, Euler learning, exact within-mode resource step."""
    d = s.R * float(s.w @ u)
    firing = d >= THRESHOLD - (p.hysteresis if s.firing else 0.0)
    resource = (max(0.0, s.R - h * p.depletion) if firing
                else 1.0 - (1.0 - s.R) * exp(-h * p.recovery))
    error = THRESHOLD - d
    dw = error * s.R * u - p.competition * abs(error) * s.w
    return State(s.w + h * p.eta * dw, resource, firing), d
