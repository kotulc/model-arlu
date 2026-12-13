"""ARLU single-neuron model v3 (B''): continuous baseline.

Drive d = sum(w u x) + b v: input synapses plus a background bias, an always-on input of fixed
weight b with its own resource v. The cell starts firing when d reaches 1 and stops when d
falls below 1 - beta (hysteresis), so firing comes in episodes: a rhythm. Firing depresses the
synapses whose input is on (u) and the bias (v); both recover at rest, so a familiar pattern
settles into steady rhythmic firing, a novel one bursts, and a cell with b > 1 fires on its own
as a pacemaker. The cell's target drive R relaxes toward 1 plus the freshness of its input
and is drained by firing; weights follow a normalized delta rule toward it, unbounded. While
the cell fires to input, synapses whose input is off relax toward their resting weights
(heterosynaptic forgetting), and the resting weights slowly track the weights (consolidation).
Every quantity but the firing latch is an ODE.
Execution settings (timestep, initial weights, connectivity) live in arlu.simulate.
"""
import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np


MODEL = "v3"
DEFAULTS = Path(__file__).parent.parent / "configs" / "default.json"
TOLERANCE = 1e-12  # roundoff allowed outside state bounds before a state is invalid
THRESHOLD = 1.0    # activation threshold: the unit of drive


@dataclass(frozen=True)
class Params:
    """The seven intrinsic parameters; rates are per second."""
    rho: float   # recovery of synapses; relaxation of the target
    c_a: float   # depression of synapses and of the target while firing
    tau: float   # learning time constant (s)
    beta: float  # hysteresis: once firing, the cell stops only below drive 1 - beta
    b: float     # background bias: weight of an always-on input; above 1, a pacemaker
    lam: float   # forgetting: unused synapses relax to rest while the cell fires to input
    kappa: float  # consolidation: resting weights track the weights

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
        rules = [(self.rho > 0, "rho > 0"), (self.c_a >= 0, "c_a >= 0"),
            (self.tau > 0, "tau > 0"), (0 < self.beta < 1, "0 < beta < 1"),
            (self.b >= 0, "b >= 0"), (self.lam >= 0, "lam >= 0"),
            (self.kappa >= 0, "kappa >= 0")]
        broken = [message for holds, message in rules if not holds]
        if broken:
            raise ValueError(f"invalid parameters: {', '.join(broken)}")
        return self


@dataclass(frozen=True)
class State:
    """Weights w (unbounded) and their resting (consolidated) values w0, connectivity mask m, target drive
    R >= 0 (1 at rest), synaptic resources u in [0, 1], bias resource v in [0, 1], and the firing
    latch y (0 or 1)."""
    w: np.ndarray
    w0: np.ndarray
    m: np.ndarray
    R: float
    u: np.ndarray
    v: float
    y: float

    @classmethod
    def rest(cls, w, m=None):
        """Fully resourced, silent neuron with given weights, which are also its resting
        weights, and mask (default all connected)."""
        w = np.asarray(w, dtype=float)
        m = np.ones_like(w) if m is None else np.asarray(m, dtype=float)
        return cls(w=w, w0=w.copy(), m=m, R=1.0, u=np.ones_like(w), v=1.0, y=0.0)

    def validate(self):
        """Raise ValueError if any value is non-finite or outside its bounds; return self."""
        values = np.concatenate([self.w, self.u, [self.R, self.v]])
        if not np.all(np.isfinite(values)):
            raise ValueError("non-finite state")
        low, high = -TOLERANCE, 1 + TOLERANCE
        u = np.append(self.u, self.v)
        if self.R < low or u.min() < low or u.max() > high or self.y not in (0.0, 1.0):
            raise ValueError(f"state outside bounds: R {self.R}, "
                f"u [{self.u.min()}, {self.u.max()}], v {self.v}, y {self.y}")
        return self


def drive(state, x, P):
    """Drive d = sum(m w u x) + b v and activation y: on at d >= 1, held on while d >= 1 - beta."""
    d = float((state.m * state.w * state.u) @ x) + P.b * state.v
    floor = THRESHOLD - P.beta if state.y else THRESHOLD
    return d, float(d >= floor)


def rates(state, x, t, P, y=None):
    """Time derivatives of (R, u, v, w, w0) for input x (t is unused: the model is autonomous), plus
    the d and y used. A given y holds the activation fixed (the reference solver's latch)."""
    d, fire = drive(state, x, P)
    y = fire if y is None else y
    mx = state.m * x
    a = mx * state.u               # effective input: gates each synapse's update
    on = mx > 0
    s = float(a[on].mean()) if on.any() else 0.0  # freshness: mean effective input that is on

    # Target: relaxes toward 1 + freshness, drained in proportion to firing
    dR = P.rho * (1 + s - state.R) - P.c_a * y * state.R

    # Short-term depression: firing drains the synapses whose input is on; recovery at rho
    du = P.rho * (1 - state.u) - P.c_a * y * mx * state.u
    dv = P.rho * (1 - state.v) - P.c_a * y * state.v  # the bias: a synapse whose input is on

    # Learning: normalized delta rule toward the target, paced by each synapse's effective
    # input (normalized by raw input, so fatigue cannot inflate it)
    norm = mx @ mx
    dw = a * (state.R - d) / (P.tau * norm) if norm > 0 else np.zeros_like(state.w)

    # Heterosynaptic forgetting: while the cell fires to input, connected synapses whose input
    # is off relax toward their resting weights
    unused = state.m * ~on if y and on.any() else np.zeros_like(state.w)
    dw = dw + P.lam * unused * (state.w0 - state.w)

    # Consolidation: resting weights slowly track the weights
    dw0 = P.kappa * state.m * (state.w - state.w0)
    return dict(R=dR, u=du, v=dv, w=dw, w0=dw0, d=d, y=y)


def step(state, x, t, P, h):
    """Advance h; returns the new state and the snapshot used (rates from the start of step).

    u and v move by exact exponential steps toward their frozen targets; R and weights (w, w0)
    by Euler steps. The latch takes the activation used. The snapshot holds activation y and drive d.
    """
    r = rates(state, x, t, P)
    k = P.rho + P.c_a * r["y"] * np.append(state.m * x, 1.0)  # bias input is always on
    eq = P.rho / k
    uv = eq + (np.append(state.u, state.v) - eq) * np.exp(-k * h)
    new = replace(state, w=state.w + r["w"] * h, w0=state.w0 + r["w0"] * h, R=float(state.R + r["R"] * h), u=uv[:-1],
        v=float(uv[-1]), y=r["y"])
    return new, dict(y=r["y"], d=r["d"])
