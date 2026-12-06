"""ARLU single-neuron model v2: rhythm-signed tags, homeostatic windowed consolidation.

Resources R track short-term activity. Their deviation from equilibrium shifts the rhythm's
bias (the sign of new evidence) and, averaged over each window, sets how much the weights
change. Tags also collect each input's firing against the target duty y* = rho / (2 c_a), so
inputs active while the cell over-fires lose and those active while it under-fires gain.
Inputs left unused while a stimulus is present slowly decay toward 0. Tags, the resource
average, and decay only act on steps with a stimulus. Execution settings (timestep,
initial weights, connectivity) live in arlu.simulate, not here.
"""
import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np


MODEL = "v2"
DEFAULTS = Path(__file__).parent.parent / "configs" / "default.json"
TOLERANCE = 1e-12  # roundoff allowed outside state bounds before a state is invalid
TARGET = 0.5       # resource equilibrium the cell regulates toward
THRESHOLD = 1.0    # activation threshold: the unit of drive


@dataclass(frozen=True)
class Params:
    """The six intrinsic parameters; rates are per second."""
    rho: float   # resource recovery rate
    c_a: float   # activation drain rate
    f: float     # preference oscillation frequency (Hz)
    phi: float   # preference phase offset (rad)
    W: float     # learning window (s)
    lam: float   # decay rate of weights unused during stimulus (1/s)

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
        rules = [(self.rho > 0, "rho > 0"), (self.c_a >= 0, "c_a >= 0"), (self.f > 0, "f > 0"),
            (0 <= self.phi < 2 * np.pi, "0 <= phi < 2pi"), (self.W > 0, "W > 0"),
            (self.lam >= 0, "lam >= 0")]
        broken = [message for holds, message in rules if not holds]
        if broken:
            raise ValueError(f"invalid parameters: {', '.join(broken)}")
        return self


@dataclass(frozen=True)
class State:
    """Weights w in [-1, 1], connectivity mask m, resource R in [0, 1], and the open window:
    tags z, summed resource during stimulus R_sum, and stimulus time T_stim (s)."""
    w: np.ndarray
    m: np.ndarray
    R: float
    z: np.ndarray
    R_sum: float = 0.0
    T_stim: float = 0.0

    @classmethod
    def rest(cls, w, m=None):
        """Fully resourced neuron with given weights, mask (default all connected), empty window."""
        w = np.asarray(w, dtype=float)
        m = np.ones_like(w) if m is None else np.asarray(m, dtype=float)
        return cls(w=w, m=m, R=1.0, z=np.zeros_like(w))

    def validate(self):
        """Raise ValueError if any value is non-finite or outside its bounds; return self."""
        values = np.concatenate([self.w, self.z, [self.R, self.R_sum, self.T_stim]])
        if not np.all(np.isfinite(values)):
            raise ValueError("non-finite state")
        if np.abs(self.w).max() > 1 + TOLERANCE or not -TOLERANCE <= self.R <= 1 + TOLERANCE:
            raise ValueError(f"state outside bounds: |w| max {np.abs(self.w).max()}, R {self.R}")
        return self


def bias(R):
    """Preference bias from resources: the log-odds ln(R / (1 - R)), infinite at R = 0 or 1."""
    if R <= 0 or R >= 1:
        return np.inf if R >= 1 else -np.inf
    return np.log(R / (1 - R))


def preference(t, R, P):
    """Signed temporal preference p in [-1, 1]: the rhythm shifted by the resource bias."""
    b = bias(R)
    if np.isinf(b):
        return float(np.sign(b))  # limit of (sin + b) / (1 + |b|)
    return (np.sin(2 * np.pi * P.f * t + P.phi) + b) / (1 + abs(b))


def duty(P):
    """Target firing fraction y* = rho / (2 c_a): mean dR/dt = 0 at R = TARGET."""
    return P.rho * (1 - TARGET) / P.c_a if P.c_a > 0 else 1.0


def activation(w, x, R):
    """Binary activation: 1 when resource-scaled drive R * sum(w x) exceeds the threshold."""
    return float(R * (w @ x) > THRESHOLD)


def resource_rate(R, y, P):
    """dR/dt = rho (1 - R) - c_a y: recovery minus a fixed drain while active."""
    return P.rho * (1 - R) - P.c_a * y


def decay(w, unused, P, h):
    """Unused weights shrink by dw/dt = -lam w|w|, stepped exactly: w / (1 + lam h |w|)."""
    return np.where(unused, w / (1 + P.lam * h * np.abs(w)), w)


def gain(a, h):
    """Fraction of the way to target after time h at rate a: 1 - exp(-a h), zero at a = 0."""
    return -np.expm1(-a * h)


def step(state, x, t, P, h):
    """Advance h within a window; returns the new state and the snapshot used.

    Activation, preference, and tag evidence are read from the start-of-step state. R moves
    by an exact exponential step toward its frozen target, clamped at 0, so it stays in [0, 1].
    """
    w, m, R = state.w, state.m, state.R
    x = m * x  # unconnected synapses see no input
    y = activation(w, x, R)
    p = preference(t, R, P)

    # Tags (preference plus firing against the target duty) and the resource average only
    # accumulate on steps with a stimulus
    present = bool(x.any())
    z = state.z + x * (p + duty(P) - y) * h if present else state.z
    w = decay(w, (m > 0) & (x == 0), P, h) if present else w
    R_sum = state.R_sum + R * h if present else state.R_sum
    T_stim = state.T_stim + h if present else state.T_stim

    # Resources: recovery toward 1 at rate rho, shifted down by the fixed drain while active
    R_new = max(0.0, R + gain(P.rho, h) * (1 - P.c_a * y / P.rho - R))

    new = State(w=w, m=m, R=float(R_new), z=z, R_sum=R_sum, T_stim=T_stim)
    return new, dict(y=y, p=p, drive=float(w @ x), use=P.c_a * y)


def consolidate(state):
    """Close a window: share the budget |E| among tags, move weights, and reset the window;
    returns (state, info).

    E = mean R during stimulus - TARGET sets the magnitude; each tag's sign sets the direction;
    shares z_i / (1 + sum|z|) add to less than 1, so total change stays below |E|.
    """
    zero = np.zeros_like(state.z)
    empty = replace(state, z=zero, R_sum=0.0, T_stim=0.0)
    if state.T_stim == 0:
        return empty, dict(E=0.0, q=zero)

    E = state.R_sum / state.T_stim - TARGET
    q = abs(E) * state.z / (1 + np.abs(state.z).sum())
    w = state.w + np.maximum(q, 0) * (1 - state.w) - np.maximum(-q, 0) * (1 + state.w)
    return replace(empty, w=w), dict(E=E, q=q)
