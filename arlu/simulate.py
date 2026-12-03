"""Fixed-step simulation, state-history recording, and timestep convergence checks."""
import numpy as np

from arlu.model import State, drive, step


class Unstable(RuntimeError):
    """Raised when the state becomes non-finite or a step overshoots its bounds."""


def run(params, X, dt, state=None, every=1, tolerance=0.05):
    """Simulate inputs X (steps, n); return a history dict sampled every `every` steps."""
    steps, n = X.shape
    state = state or State.rest(n, params)
    keys = ("t", "R", "y", "u", "C", "use", "h", "z", "w")
    hist = {k: [] for k in keys}

    for k in range(steps):
        new, d, overshoot = step(state, X[k], params, dt)

        # Fail loudly rather than silently clipping a diverging integration
        if not np.isfinite(new.R + new.y + new.h.sum() + new.z.sum() + new.w.sum()):
            raise Unstable(f"non-finite state at t={k * dt:.3f}")
        if overshoot > tolerance:
            raise Unstable(f"step overshoot {overshoot:.3g} at t={k * dt:.3f}; reduce dt")

        # Record the pre-step state with the rates computed from it
        if k % every == 0:
            row = dict(t=k * dt, R=state.R, y=state.y, u=drive(state, X[k]), C=d["C"],
                use=d["use"], h=state.h, z=state.z, w=state.w)
            for key in keys:
                hist[key].append(row[key])
        state = new

    out = {k: np.array(v) for k, v in hist.items()}
    out["final"] = state
    return out


def convergence(params, make_X, dts):
    """Final-state difference of each dt against the finest dt, for a stimulus factory."""
    finals = [run(params, make_X(dt), dt)["final"] for dt in dts]
    ref = finals[-1]

    def diff(s):
        return max(abs(s.R - ref.R), abs(s.y - ref.y), np.abs(s.h - ref.h).max(),
            np.abs(s.z - ref.z).max(), np.abs(s.w - ref.w).max())

    return {dt: diff(s) for dt, s in zip(dts[:-1], finals[:-1])}
