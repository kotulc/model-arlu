"""ARLU single-neuron model v1: signed tags, competitive consolidation, shared resources.

The continuous equations are the reference (docs/models/v1). `step` is a first-order
exponential update with coefficients frozen at the start of the step, which keeps every
state inside its bounds. Execution settings (timestep, windows, initial weights) live in
arlu.simulate, not here.
"""
import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np


MODEL = "v1"
DEFAULTS = Path(__file__).parent.parent / "configs" / "default.json"
TOLERANCE = 1e-12  # roundoff allowed outside state bounds before a state is invalid


@dataclass(frozen=True)
class Params:
    """The eight intrinsic parameters; rates are per second."""
    eta: float   # shared plasticity rate
    rho: float   # resource recovery rate
    c_a: float   # activation drain rate
    c_w: float   # resource cost per allocated tag unit
    f: float     # preference oscillation frequency (Hz)
    phi: float   # preference phase offset (rad)
    b: float     # preference bias
    s: float     # threshold fraction

    @classmethod
    def load(cls, path=DEFAULTS, **overrides):
        """Load parameters from a JSON file, apply keyword overrides, and validate."""
        values = json.loads(Path(path).read_text())
        return replace(cls(**values), **overrides).validate()

    def to_dict(self):
        """Return parameters as a plain dict."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def validate(self):
        """Raise ValueError for a parameter outside its domain; return self."""
        if not all(np.isfinite(v) for v in self.to_dict().values()):
            raise ValueError(f"non-finite parameter in {self}")

        # Each rule is (holds, message)
        rules = [(self.eta >= 0, "eta >= 0"), (self.rho > 0, "rho > 0"),
            (self.c_a >= 0, "c_a >= 0"), (self.c_w >= 0, "c_w >= 0"), (self.f > 0, "f > 0"),
            (0 <= self.phi < 2 * np.pi, "0 <= phi < 2pi"), (-1 <= self.b <= 1, "-1 <= b <= 1"),
            (0 < self.s <= 1, "0 < s <= 1")]
        broken = [message for holds, message in rules if not holds]
        if broken:
            raise ValueError(f"invalid parameters: {', '.join(broken)}")
        return self


@dataclass(frozen=True)
class State:
    """Weights w in [0, 1], signed tags z in [-1, 1], shared resource R in [0, 1]."""
    w: np.ndarray
    z: np.ndarray
    R: float

    @classmethod
    def rest(cls, n, w0=0.5):
        """Fully resourced neuron with no pending evidence and uniform weights w0."""
        return cls(w=np.full(n, float(w0)), z=np.zeros(n), R=1.0)

    def validate(self):
        """Raise ValueError if any value is non-finite or outside its bounds; return self."""
        values = np.concatenate([self.w, self.z, [self.R]])
        if not np.all(np.isfinite(values)):
            raise ValueError("non-finite state")

        lo, hi = -TOLERANCE, 1 + TOLERANCE
        if self.w.min() < lo or self.w.max() > hi or np.abs(self.z).max() > hi \
                or not lo <= self.R <= hi:
            raise ValueError(f"state outside bounds: w [{self.w.min()}, {self.w.max()}], "
                f"|z| max {np.abs(self.z).max()}, R {self.R}")
        return self


def preference(t, P):
    """Signed temporal preference p(t) in [-1, 1]: a biased, normalized sinusoid."""
    return (np.sin(2 * np.pi * P.f * t + P.phi) + P.b) / (1 + abs(P.b))


def threshold(n, P):
    """Fixed activation threshold: s times the largest possible drive (all w = x = 1)."""
    return P.s * n


def activation(w, x, R, P):
    """Binary activation: 1 when resource-scaled drive R * sum(w x) reaches the threshold."""
    return float(R * (w @ x) >= threshold(len(w), P))


def allocation(z, R, P):
    """Competitive consolidation: per-tag rate k, signed allocation q, and load L = Q / (eta R)."""
    D = 1 + np.abs(z).sum()
    k = P.eta * R / D
    return k, k * z, (D - 1) / D


def rates(state, x, t, P, w_active=None):
    """Continuous right-hand side at one snapshot; w_active (default w) sets activation."""
    w, z, R = state.w, state.z, state.R
    y = activation(state.w if w_active is None else w_active, x, R, P)
    p = preference(t, P)
    k, q, L = allocation(z, R, P)

    # Allocation strengthens toward 1 or weakens toward 0, and consumes the tag either way
    dw = np.maximum(q, 0) * (1 - w) - np.maximum(-q, 0) * w
    dz = P.eta * R * x * (p - z) - q
    use = P.c_a * R * y + P.c_w * P.eta * R * L
    dR = P.rho * (1 - R) - use

    return dict(w=dw, z=dz, R=dR, y=y, p=p, q=q, use=use)


def gain(a, h):
    """Fraction of the way to target after time h at rate a: 1 - exp(-a h), zero at a = 0."""
    return -np.expm1(-a * h)


def step(state, x, t, P, h, w_active=None):
    """Advance h with frozen coefficients; returns the new state and the snapshot used.

    Every quantity is evaluated from the old state, then each variable moves a fraction
    gain(a, h) toward its frozen target, a convex combination that stays in bounds.
    """
    w, z, R = state.w, state.z, state.R
    y = activation(w if w_active is None else w_active, x, R, P)
    p = preference(t, P)
    k, q, L = allocation(z, R, P)

    # Weights: rate |q|, toward 1 for positive allocation and 0 for negative
    w_new = w + gain(np.abs(q), h) * ((q > 0) - w)

    # Tags: targeting at rate A = eta R x and consumption at rate k, jointly
    A = P.eta * R * x
    a_z = A + k
    target = np.divide(A * p, a_z, out=z.copy(), where=a_z > 0)
    z_new = z + gain(a_z, h) * (target - z)

    # Resources: every drain is proportional to R, so the frozen target stays in [0, 1]
    a_R = P.rho + P.c_a * y + P.c_w * P.eta * L
    R_new = R + gain(a_R, h) * (P.rho / a_R - R)

    use = P.c_a * R * y + P.c_w * P.eta * R * L
    return State(w=w_new, z=z_new, R=float(R_new)), dict(y=y, p=p, q=q, use=use)
