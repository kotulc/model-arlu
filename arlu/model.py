"""ARLU single-neuron dynamics: parameters, state, rates, and one Euler step."""
import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np


DEFAULTS = Path(__file__).parent.parent / "configs" / "default.json"


@dataclass(frozen=True)
class Params:
    """Model parameters; field docs follow the concept's notation."""
    rho: float        # resource replenishment rate
    c_a: float        # activation cost
    c_p: float        # plasticity cost
    eta_h: float      # suppression rate scale
    lambda_h: float   # suppression decay
    eta_z: float      # association rate scale
    lambda_z: float   # association decay
    eta_w: float      # consolidation rate scale
    lambda_w: float   # persistent weight decay
    p: float          # consolidation resource exponent
    tau_y: float      # activation time constant
    theta: float      # activation threshold
    gain: float       # activation gain
    w0: float         # initial persistent weight

    @classmethod
    def load(cls, path=DEFAULTS, **overrides):
        """Load parameters from a JSON file, then apply keyword overrides."""
        values = json.loads(Path(path).read_text())
        return replace(cls(**values), **overrides)

    def to_dict(self):
        """Return parameters as a plain dict."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class State:
    """Neuron state (R, y) and per-synapse state (h, z, w)."""
    R: float
    y: float
    h: np.ndarray
    z: np.ndarray
    w: np.ndarray

    @classmethod
    def rest(cls, n, params):
        """Fully resourced, silent neuron with small initial weights."""
        zeros = np.zeros(n)
        return cls(R=1.0, y=0.0, h=zeros, z=zeros.copy(), w=np.full(n, params.w0))


def activation(u, gain):
    """Bounded rectified activation: zero below threshold, saturates at 1."""
    return np.tanh(gain * np.maximum(u, 0.0))


def drive(state, x):
    """Net synaptic drive: sum of effective weights times input."""
    w_eff = (state.w + state.z) * np.exp(-state.h)
    return float(w_eff @ x)


def rates(state, x, params):
    """Time derivatives of every state variable plus cost terms, from the current state."""
    P, R, y = params, state.R, state.y

    # Per-synapse plasticity, each gated by available resources
    dh = P.eta_h * (1 - R) * x - P.lambda_h * state.h
    dz = P.eta_z * R * x * y - P.lambda_z * state.z
    dw = P.eta_w * R ** P.p * state.z - P.lambda_w * state.w

    # Mean plasticity magnitude per synapse, so cost is independent of input count
    C = float((np.abs(dh) + np.abs(dz) + np.abs(dw)).mean())
    use = R * (P.c_a * y + P.c_p * C)
    dR = P.rho * (1 - R) - use

    # Activation relaxes toward the thresholded drive
    dy = (activation(drive(state, x) - P.theta, P.gain) - y) / P.tau_y

    return dict(R=dR, y=dy, h=dh, z=dz, w=dw, C=C, use=use)


def step(state, x, params, dt):
    """Advance one forward-Euler step; all updates use the previous state."""
    d = rates(state, x, params)

    # Clip to valid bounds; record how far the raw step overshot them
    raw = dict(R=state.R + dt * d["R"], y=state.y + dt * d["y"],
        h=state.h + dt * d["h"], z=state.z + dt * d["z"], w=state.w + dt * d["w"])
    new = State(R=float(np.clip(raw["R"], 0, 1)), y=float(np.clip(raw["y"], 0, 1)),
        h=np.maximum(raw["h"], 0), z=np.maximum(raw["z"], 0), w=np.maximum(raw["w"], 0))

    overshoot = max(abs(raw["R"] - new.R), abs(raw["y"] - new.y),
        float(np.max(new.h - raw["h"])), float(np.max(new.z - raw["z"])),
        float(np.max(new.w - raw["w"])))

    return new, d, overshoot
