"""Execution of the model: discrete and windowed stepping, and a continuous reference solver.

Timestep, window length, initial state, and inputs are execution settings, not parameters.
Inputs are arrays X of shape (steps, n), held constant over each step of length h.
"""
import time

import numpy as np
from scipy.integrate import solve_ivp

from arlu.model import State, rates, step


class Unstable(RuntimeError):
    """Raised when a state becomes non-finite or leaves its bounds."""


def run(params, X, h, state=None, t0=0.0, window=1, every=1, w0=0.5):
    """Step through inputs X; return a history dict sampled every `every` steps.

    Weights are committed every `window` steps: activation reads the committed weights
    while the stepped (shadow) weights evolve, and a partial final window is flushed.
    With window = 1 this is ordinary discrete stepping.
    """
    steps, n = X.shape
    state = state or State.rest(n, w0)
    committed = state.w
    keys = ("t", "R", "y", "p", "Q", "use", "w", "z")
    hist = {k: [] for k in keys}
    start = time.perf_counter()

    for k in range(steps):
        t = t0 + k * h
        new, snap = step(state, X[k], t, params, h, w_active=committed)

        # Fail loudly: invalid states are errors, never clipped
        try:
            new.validate()
        except ValueError as error:
            raise Unstable(f"{error} at t={t:.3f}") from None

        # Record the pre-step snapshot: committed weights and the rates used
        if k % every == 0:
            row = dict(t=t, R=state.R, y=snap["y"], p=snap["p"], Q=np.abs(snap["q"]).sum(),
                use=snap["use"], w=committed, z=state.z)
            for key in keys:
                hist[key].append(row[key])

        state = new
        if (k + 1) % window == 0:
            committed = state.w

    out = {k: np.array(v) for k, v in hist.items()}
    out["final"] = state  # shadow weights are committed at the end, so final.w is committed
    out["seconds"] = time.perf_counter() - start
    return out


def reference(params, X, h, state=None, t0=0.0, w0=0.5, max_step=0.05, rtol=1e-8, atol=1e-10):
    """Integrate the continuous equations with an adaptive Runge-Kutta solver (RK45).

    The input is the same piecewise-constant X; integration restarts at every input change.
    Activation is evaluated inside the right-hand side (>= convention), so the solver sees
    the hard threshold as a discontinuity and resolves it by step-size control.
    """
    steps, n = X.shape
    state = state or State.rest(n, w0)
    y0 = np.concatenate([state.w, state.z, [state.R]])
    start = time.perf_counter()

    def fun(t, Y, x):
        """Flattened right-hand side for one constant input."""
        d = rates(State(w=Y[:n], z=Y[n:2 * n], R=Y[-1]), x, t, params)
        return np.concatenate([d["w"], d["z"], [d["R"]]])

    # Split at input discontinuities: each segment holds one input row
    changes = np.flatnonzero(np.any(np.diff(X, axis=0) != 0, axis=1)) + 1
    bounds = np.concatenate([[0], changes, [steps]])
    for a, b in zip(bounds[:-1], bounds[1:]):
        sol = solve_ivp(fun, (t0 + a * h, t0 + b * h), y0, args=(X[a],), method="RK45",
            max_step=max_step, rtol=rtol, atol=atol)
        if not sol.success:
            raise Unstable(f"reference solver failed at t={t0 + a * h:.3f}: {sol.message}")
        y0 = sol.y[:, -1]

    final = State(w=y0[:n], z=y0[n:2 * n], R=float(y0[-1]))
    return dict(final=final, seconds=time.perf_counter() - start)


def distance(a, b):
    """Largest absolute difference between two states."""
    return max(np.abs(a.w - b.w).max(), np.abs(a.z - b.z).max(), abs(a.R - b.R))
