"""Single-neuron experiments from the concept's protocol, reported as plain-text metrics.

Usage: python -m arlu.experiments [name ...]   (no names runs all)
"""
import sys

import numpy as np

from arlu import stimuli
from arlu.model import Params
from arlu.simulate import convergence, run


DT = 0.01
EVERY = 10  # record every 0.1 s


def peaks(H, period, start=0.0):
    """Peak activation in each stimulus period of a history."""
    t, y = H["t"] - start, H["y"]
    k = (t // period).astype(int)
    return np.array([y[k == i].max() for i in range(k.max() + 1)])


def rest(T):
    """Blank input for T seconds."""
    return np.zeros((int(round(T / DT)), stimuli.SIDE ** 2))


def flash(T, **kw):
    """Repeated whole-field flash (2 s on, 10 s period unless overridden)."""
    return stimuli.train("flash", T, DT, **kw)


def chain(P, *blocks):
    """Run input blocks back to back, carrying state; returns one history per block."""
    out, state = [], None
    for X in blocks:
        H = run(P, X, DT, state=state, every=EVERY)
        out.append(H)
        state = H["final"]
    return out


def exp_resting(P):
    """No stimulation: activation stays silent, resources stay full."""
    (H,) = chain(P, rest(300))
    return {"y max": H["y"].max(), "R min": H["R"].min()}


def exp_impulse(P):
    """One 2 s flash: bounded response, then resource recovery."""
    (H,) = chain(P, stimuli.train("flash", 200, DT, duration=2, period=1000))
    recovered = H["t"][(H["t"] > 2) & (H["R"] > 0.99)]
    return {"y peak": H["y"].max(), "R min": H["R"].min(),
        "R > 0.99 after (s)": recovered[0] if len(recovered) else np.nan}


def exp_habituation(P):
    """Repeated flashes: response falls, then settles at a partial equilibrium."""
    (H,) = chain(P, flash(300))
    y = peaks(H, 10)
    return {"first": y[0], "5th": y[4], "last": y[-1], "last / first": y[-1] / y[0]}


def exp_recovery(P):
    """Habituate, rest, re-test: spontaneous recovery and savings."""
    A, _, B = chain(P, flash(200), rest(200), flash(100))
    a, b = peaks(A, 10), peaks(B, 10, start=B["t"][0])
    return {"naive": a[0], "habituated": a[-1], "after rest": b[0],
        "re-habituated (5th)": b[4], "naive 5th": a[4]}


def exp_intensity(P):
    """Stronger stimulation drives deeper depletion and more suppression."""
    out = {}
    for a in (0.25, 0.5, 1.0, 2.0):
        (H,) = chain(P, flash(200, amplitude=a))
        out[f"a={a}: R min / h mean / last y"] = (round(H["R"].min(), 3),
            round(H["h"][-1].mean(), 3), round(peaks(H, 10)[-1], 3))
    return out


def exp_specificity(P):
    """Habituate to the dot, then test the loom; compare against a naive loom."""
    P = Params.load(**{**P.to_dict(), "theta": 0.02})
    dot = stimuli.train("dot", 200, DT)
    loom = stimuli.train("loom", 30, DT)
    trained = chain(P, dot, loom)
    (naive,) = chain(P, loom)
    d = peaks(trained[0], 10)
    h = trained[0]["final"].h.reshape(stimuli.SIDE, stimuli.SIDE)
    return {"dot first": d[0], "dot last": d[-1], "loom after dot": trained[1]["y"].max(),
        "loom naive": naive["y"].max(), "h max in dot quadrant": h[:5, :5].max(),
        "h max elsewhere": h[5:, 5:].max()}


def exp_cost(P):
    """Plasticity cost sweep: does suppression's own cost lock resources low?"""
    out = {}
    for c_p in (0.0, 0.001, 0.002, 0.003, 0.005, 0.01):
        A, B = chain(Params.load(**{**P.to_dict(), "c_p": c_p}), flash(300), rest(300))
        out[f"c_p={c_p}: last y / R end stim / h end / R end rest"] = (
            round(peaks(A, 10)[-1], 3), round(A["R"][-1], 3), round(A["h"][-1].mean(), 2),
            round(B["R"][-1], 3))
    return out


def exp_retention(P):
    """Train, rest for an hour, recall: persistent weights outlast transient ones."""
    A, B, C = chain(P, flash(300), rest(3600), flash(10))
    (naive,) = chain(P, flash(10))
    return {"w gain after training": A["final"].w.mean() - P.w0,
        "w gain after 1 h rest": B["final"].w.mean() - P.w0,
        "z after 1 h rest": B["final"].z.mean(), "recall y": C["y"].max(),
        "naive y": naive["y"].max()}


def exp_spacing(P):
    """Massed vs spaced: 30 presentations at 4 s vs 30 s periods."""
    out = {}
    for name, period in (("massed", 4.0), ("spaced", 30.0)):
        (H,) = chain(P, flash(30 * period, period=period))
        gain = H["final"].w.mean() - P.w0
        used = H["use"].sum() * DT * EVERY
        out[name + ": w gain / resource used / gain per use"] = (f"{gain:.2e}",
            round(used, 2), f"{gain / used:.2e}")
    return out


def exp_stability(P):
    """Spaced flashes for an hour: is Hebbian weight growth bounded?"""
    (H,) = chain(P, flash(3600, period=30))
    y = peaks(H, 30)
    return {"first y": y[0], "last y": y[-1], "w final / w0": H["final"].w.mean() / P.w0}


def exp_convergence(P):
    """Final-state error against dt = 0.0025 for a 100 s flash train."""
    errs = convergence(P, lambda dt: stimuli.train("flash", 100, dt), [0.04, 0.02, 0.01, 0.0025])
    return {f"dt={dt}": f"{e:.2e}" for dt, e in errs.items()}


EXPERIMENTS = {name[4:]: fn for name, fn in globals().items() if name.startswith("exp_")}


def main(names):
    """Run the named experiments (all by default) with default parameters."""
    P = Params.load()
    for name in names or EXPERIMENTS:
        fn = EXPERIMENTS[name]
        print(f"\n{name}: {fn.__doc__}")
        for key, value in fn(P).items():
            value = tuple(map(float, value)) if isinstance(value, tuple) else value
            value = f"{value:.4g}" if isinstance(value, float) else value
            print(f"  {key:52s} {value}")


if __name__ == "__main__":
    main(sys.argv[1:])
