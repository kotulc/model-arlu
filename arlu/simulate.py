"""Execution of the model: discrete stepping and an adaptive reference solver.

Timestep, initial weights, connectivity, and inputs are execution settings, not parameters.
Inputs are arrays X of shape (steps, n), held constant over each step of length h.
"""
import time

import numpy as np
from scipy.integrate import solve_ivp

from arlu.model import THRESHOLD, State, drive, rates, step


class Unstable(RuntimeError):
    """Raised when a state becomes non-finite or leaves its bounds."""


def initial(n, w0=0.0, spread=1.0, density=1.0, seed=0):
    """Initial state: weights uniform in w0 / density +- spread (default uniform in [-1, 1]),
    also the resting weights, and a connectivity mask keeping each synapse with probability
    `density`. Dividing by density keeps the starting drive of a pattern independent of
    connectivity."""
    rng = np.random.default_rng(seed)
    w = w0 / density + spread * rng.uniform(-1, 1, n)
    m = (rng.random(n) < density).astype(float) if density < 1 else np.ones(n)
    return State.rest(w, m)


def run(params, X, h, state=None, t0=0.0, every=1, **init):
    """Step through inputs X; return a history dict sampled every `every` steps.

    Keyword arguments other than these build the initial state (see `initial`). Rows hold the
    start-of-step state and the snapshot used: drive d and activation y.
    """
    steps, n = X.shape
    state = state or initial(n, **init)
    keys = ("t", "R", "v", "y", "d", "w", "u")
    hist = {k: [] for k in keys}
    start = time.perf_counter()

    for k in range(steps):
        t = t0 + k * h
        new, snap = step(state, X[k], t, params, h)

        # Record the pre-step state and the snapshot used
        if k % every == 0:
            row = dict(t=t, R=state.R, v=state.v, w=state.w, u=state.u, **snap)
            for key in keys:
                hist[key].append(row[key])

        # Fail loudly: invalid states are errors, never clamped
        try:
            state = new.validate()
        except ValueError as error:
            raise Unstable(f"{error} at t={t:.3f}") from None

    out = {k: np.array(v) for k, v in hist.items()}
    out["final"] = state
    out["seconds"] = time.perf_counter() - start
    return out


def reference(params, X, h, state=None, t0=0.0, max_step=0.05, rtol=1e-8, atol=1e-10, **init):
    """Integrate the continuous state (R, v, u, w, w0) with RK45 between input changes and switches.

    The firing latch is held fixed within each solver run; an event ends the run when the
    drive crosses the threshold for switching (1 to start, 1 - beta to stop), and the latch
    flips.
    """
    steps, n = X.shape
    state = state or initial(n, **init)
    start = time.perf_counter()

    def pack(s):
        return np.concatenate([[s.R, s.v], s.u, s.w, s.w0])

    def unpack(Y, y):
        return State(w=Y[n + 2:2 * n + 2], w0=Y[2 * n + 2:], m=state.m, R=float(Y[0]),
            u=Y[2:n + 2], v=float(Y[1]), y=y)

    def fun(t, Y, x, y):
        r = rates(unpack(Y, y), x, t, params, y)
        return np.concatenate([[r["R"], r["v"]], r["u"], r["w"], r["w0"]])

    def switch(t, Y, x, y):
        d = drive(unpack(Y, y), x, params)[0]
        return d - (THRESHOLD - params.beta if y else THRESHOLD)
    switch.terminal = True

    # Segments end at input changes; within each, runs end at switches
    change = np.any(np.diff(X, axis=0) != 0, axis=1)
    bounds = [0] + [k + 1 for k in range(steps - 1) if change[k]] + [steps]
    for a, b in zip(bounds[:-1], bounds[1:]):
        x, t, end = X[a], t0 + a * h, t0 + b * h
        y = drive(state, x, params)[1]
        while t < end:
            switch.direction = -1 if y else 1
            sol = solve_ivp(fun, (t, end), pack(state), args=(x, y), method="RK45", events=switch,
                max_step=max_step, rtol=rtol, atol=atol)
            if not sol.success:
                raise Unstable(f"reference solver failed at t={t:.3f}: {sol.message}")
            state, t = unpack(sol.y[:, -1], y), sol.t[-1]
            if sol.status == 1:
                y = 1.0 - y
        state = unpack(pack(state), y)

    return dict(final=state, seconds=time.perf_counter() - start)


def distance(a, b):
    """Largest absolute difference between two states' weights, resources, and targets."""
    return max(np.abs(a.w - b.w).max(), np.abs(a.w0 - b.w0).max(), np.abs(a.u - b.u).max(),
        abs(a.R - b.R), abs(a.v - b.v))
