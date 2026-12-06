"""Execution of the model: discrete stepping with windowed consolidation, and a reference solver.

Timestep, initial weights, connectivity, and inputs are execution settings, not parameters.
Inputs are arrays X of shape (steps, n), held constant over each step of length h. Windows
are aligned to absolute time: a window closes whenever t reaches a multiple of P.W.
"""
import time

import numpy as np
from scipy.integrate import solve_ivp

from arlu.model import (State, activation, consolidate, duty, preference, resource_rate,
    step)


class Unstable(RuntimeError):
    """Raised when a state becomes non-finite or leaves its bounds."""


def initial(n, w0=0.5, density=1.0, seed=0):
    """Initial state: weights w0 (a number, or 'random' for uniform in [-1, 1]) and a random
    connectivity mask keeping each synapse with probability `density`."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1, 1, n) if w0 == "random" else np.full(n, float(w0))
    m = (rng.random(n) < density).astype(float) if density < 1 else np.ones(n)
    return State.rest(w, m)


def closes(t, h, P):
    """Whether the step from t to t + h ends a window."""
    per = max(1, round(P.W / h))
    return round((t + h) / h) % per == 0


def run(params, X, h, state=None, t0=0.0, every=1, **init):
    """Step through inputs X; return a history dict sampled every `every` steps.

    Keyword arguments other than these build the initial state (see `initial`). `E` holds the
    last closed window's error; `windows` lists each window's end time, error, mean R, and
    firing fraction, the last two over stimulus steps only.
    """
    steps, n = X.shape
    state = state or initial(n, **init)
    keys = ("t", "R", "y", "p", "E", "use", "w", "z")
    hist = {k: [] for k in keys}
    wins = {"t": [], "E": [], "R_bar": [], "y": []}
    E, fired, start = 0.0, 0.0, time.perf_counter()

    for k in range(steps):
        t = t0 + k * h
        new, snap = step(state, X[k], t, params, h)
        fired += snap["y"] if new.T_stim > state.T_stim else 0.0

        # Record the pre-step state and the snapshot used
        if k % every == 0:
            row = dict(t=t, R=state.R, y=snap["y"], p=snap["p"], E=E, use=snap["use"],
                w=state.w, z=state.z)
            for key in keys:
                hist[key].append(row[key])

        # Close the window: consolidate tags into weights
        if closes(t, h, params):
            R_bar = new.R_sum / new.T_stim if new.T_stim else np.nan
            y_bar = fired * h / new.T_stim if new.T_stim else np.nan
            new, info = consolidate(new)
            E = info["E"]
            for key, value in zip(wins, (t + h, E, R_bar, y_bar)):
                wins[key].append(value)
            fired = 0.0

        # Fail loudly: invalid states are errors, never clipped
        try:
            state = new.validate()
        except ValueError as error:
            raise Unstable(f"{error} at t={t:.3f}") from None

    out = {k: np.array(v) for k, v in hist.items()}
    out["windows"] = {k: np.array(v) for k, v in wins.items()}
    out["final"] = state
    out["seconds"] = time.perf_counter() - start
    return out


def reference(params, X, h, state=None, t0=0.0, max_step=0.05, rtol=1e-8, atol=1e-10, **init):
    """Integrate R, tags, the resource average, and weight decay with an adaptive solver
    (RK45) between window ends and input changes; consolidate at each window end as `run` does.

    Activation and preference are evaluated inside the right-hand side, so the solver sees the
    hard threshold as a discontinuity and resolves it by step-size control.
    """
    steps, n = X.shape
    state = state or initial(n, **init)
    start = time.perf_counter()

    def fun(t, Y, x, present, unused):
        """Right-hand side of (R, w, z, R_sum, T_stim) for one constant input."""
        R, w = Y[0], Y[1:n + 1]
        y = activation(w, x, R)
        dR = resource_rate(R, y, params)
        if not present:
            return np.concatenate([[dR], np.zeros(2 * n + 2)])
        dw = -params.lam * w * np.abs(w) * unused
        dz = x * (preference(t, R, params) + duty(params) - y)
        return np.concatenate([[dR], dw, dz, [R, 1.0]])

    # Segments end at input changes and at window ends
    change = np.any(np.diff(X, axis=0) != 0, axis=1)
    ends = [k + 1 for k in range(steps - 1) if change[k] or closes(t0 + k * h, h, params)]
    bounds = [0] + ends + [steps]
    for a, b in zip(bounds[:-1], bounds[1:]):
        x = state.m * X[a]
        Y0 = np.concatenate([[state.R], state.w, state.z, [state.R_sum, state.T_stim]])
        unused = (state.m > 0) & (x == 0)
        sol = solve_ivp(fun, (t0 + a * h, t0 + b * h), Y0, args=(x, bool(x.any()), unused),
            method="RK45", max_step=max_step, rtol=rtol, atol=atol)
        if not sol.success:
            raise Unstable(f"reference solver failed at t={t0 + a * h:.3f}: {sol.message}")
        Y = sol.y[:, -1]
        state = State(w=Y[1:n + 1], m=state.m, R=float(Y[0]), z=Y[n + 1:2 * n + 1],
            R_sum=float(Y[-2]), T_stim=float(Y[-1]))
        if closes(t0 + (b - 1) * h, h, params):
            state, _ = consolidate(state)

    return dict(final=state, seconds=time.perf_counter() - start)


def distance(a, b):
    """Largest absolute difference between two states' weights, tags, and resources."""
    return max(np.abs(a.w - b.w).max(), np.abs(a.z - b.z).max(), abs(a.R - b.R))
