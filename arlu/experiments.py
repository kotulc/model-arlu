"""Single-neuron experiments for model v2, each returning a dict of metrics.

Usage: python -m arlu.experiments [name ...] [--set KEY=VALUE ...] [--save NAME]
No names runs all. --set overrides default parameters (e.g. W=50). --save writes one
JSON record per experiment to results/NAME/.
"""
import argparse
import json
import platform
import subprocess
import time
from datetime import date
from pathlib import Path

import numpy as np

from arlu import stimuli
from arlu.model import MODEL, TARGET, Params, bias, duty, preference
from arlu.simulate import distance, reference, run


DT = 0.01
EVERY = 10  # record every 0.1 s
N = stimuli.SIDE ** 2
T = 1200    # default run length (s): 120 windows at W = 10
GROUP_A = np.arange(N) < 10                 # top row of pixels
GROUP_B = (np.arange(N) >= 10) & (np.arange(N) < 20)  # second row
RESULTS = Path(__file__).parent.parent / "results"


def blank(T):
    """No input for T seconds."""
    return np.zeros((int(round(T / DT)), N))


def steady(T, mask=None):
    """Continuous input for T seconds on the masked pixels (default all)."""
    X = np.ones((int(round(T / DT)), N))
    return X if mask is None else X * mask


def pulses(T, center, mask=None, width=0.5, period=10.0):
    """Pulses of `width` s every `period` s centered at `center` s, on the masked pixels."""
    X = stimuli.train("flash", T, DT, duration=width, period=period, onset=center - width / 2)
    return X if mask is None else X * mask


def chain(P, *blocks, state=None, **init):
    """Run input blocks back to back, carrying state and time; returns one history per block."""
    out, t0 = [], 0.0
    for X in blocks:
        H = run(P, X, DT, state=state, t0=t0, every=EVERY, **init)
        out.append(H)
        state, t0 = H["final"], t0 + len(X) * DT
    return out


def peak_time(P, sign=1):
    """First time the rhythm sin(2 pi f t + phi) reaches its positive (1) or negative (-1) peak."""
    return ((0.25 if sign > 0 else 0.75) - P.phi / (2 * np.pi)) % 1 / P.f


def settle(H, last=10):
    """Firing fraction, mean R, and error over the last `last` windows with a stimulus."""
    win = H["windows"]
    shown = ~np.isnan(win["R_bar"])
    y, R_bar, E = (win[k][shown][-last:] for k in ("y", "R_bar", "E"))
    return (y.mean(), R_bar.mean(), E.mean()) if len(E) else (np.nan,) * 3


def exp_preference(P):
    """Bias b(R) = ln(R / (1 - R)) and the resulting range of p at several resource levels."""
    out = {}
    t = np.linspace(0, 1 / P.f, 1000)
    for R in (0.1, 0.27, 0.4, 0.5, 0.6, 0.73, 0.9, 1.0):
        p = np.array([preference(s, R, P) for s in t])
        out[f"R = {R:.2f}: b / p min / p max"] = (np.clip(bias(R), -1e9, 1e9), p.min(), p.max())
    return out


def exp_quiescence(P):
    """No input: no window updates, weights unchanged, R stays 1."""
    (H,) = chain(P, blank(600))
    return {"y max": H["y"].max(), "R min": H["R"].min(),
        "w change": np.abs(H["final"].w - 0.5).max(), "|E| max": np.abs(H["windows"]["E"]).max()}


def exp_equilibrium(P):
    """Continuous input to group A: does firing settle at mean R = 0.5 (duty rho / (2 c_a))?"""
    (H,) = chain(P, steady(T, GROUP_A))
    y, R_bar, E = settle(H)
    return {"target duty rho / (2 c_a)": duty(P), "y fraction, last 10 windows": y,
        "R-bar, last 10 windows": R_bar, "E, last 10 windows": E,
        "w A end": H["final"].w[GROUP_A].mean(), "w others end": H["final"].w[~GROUP_A].mean()}


def exp_overdrive(P):
    """Continuous whole-field input for 3600 s: over-activity drives weights down."""
    (H,) = chain(P, steady(3 * T))
    y, R_bar, E = settle(H)
    win = H["windows"]
    off = win["t"][np.abs(win["E"]) >= 0.05]
    return {"y fraction, last 10 windows": y, "R-bar, last 10 windows": R_bar,
        "E, last 10 windows": E, "w mean end": H["final"].w.mean(),
        "|E| < 0.05 from (s)": off[-1] if len(off) else 0.0}


def exp_phase(P):
    """Pulses on group A at eight phases, from rest: does the sign of dw follow the rhythm?"""
    out = {}
    for k in range(8):
        center = (k + 0.5) / 8 / P.f
        (H,) = chain(P, pulses(300, center, GROUP_A))
        _, R_bar, _ = settle(H)
        out[f"phase {k}/8: dw A / R-bar"] = (H["final"].w[GROUP_A].mean() - 0.5, R_bar)
    return out


def exp_differentiation(P):
    """Group A at the positive peak and group B at the negative peak, together."""
    X = pulses(T, peak_time(P), GROUP_A) + pulses(T, peak_time(P, -1), GROUP_B)
    (H,) = chain(P, X)
    return {"w A end": H["final"].w[GROUP_A].mean(), "w B end": H["final"].w[GROUP_B].mean(),
        "y fraction / R-bar / E, last 10 windows": settle(H)}


def exp_patterns(P):
    """Each 10x10 pattern (2 s every 10 s) for 1200 s: firing, mean R, error, weights."""
    out = {}
    for pattern in ("flash", "loom", "bar", "dot", "noise"):
        (H,) = chain(P, stimuli.train(pattern, T, DT))
        lit = stimuli.train(pattern, 10, DT).max(axis=0) > 0
        out[f"{pattern}: y / R-bar / E / w lit mean"] = (*settle(H), H["final"].w[lit].mean())
    return out


def exp_sparse(P):
    """Brief pulses (0.5 s every 10 s) on all pixels for 3600 s: the target cannot be reached."""
    (H,) = chain(P, pulses(3 * T, peak_time(P)))
    return {"y fraction / R-bar / E, last 10 windows": settle(H),
        "w mean at 1200 s / end": (H["w"][len(H["t"]) // 3].mean(), H["final"].w.mean())}


def exp_competition(P):
    """One window of pulses at the positive peak on 10 to 100 pixels: per-synapse change."""
    out = {}
    for n in (10, 20, 50, 100):
        mask = (np.arange(N) < n).astype(float)
        (H,) = chain(P, pulses(P.W, peak_time(P), mask))
        out[f"{n:3d} tagged px: dw per synapse / total |dw|"] = (
            H["final"].w[0] - 0.5, np.abs(H["final"].w - 0.5).sum())
    return out


def exp_window(P):
    """Continuous input to group A with windows of 2, 5, 10, 50 s: speed and final state."""
    out = {}
    for W in (2.0, 5.0, 10.0, 50.0):
        Pw = Params.load(**{**P.to_dict(), "W": W})
        (H,) = chain(Pw, steady(T, GROUP_A))
        y, R_bar, E = settle(H, last=max(1, int(100 / W)))
        out[f"W = {W:g}: y / R-bar / E / w A end"] = (y, R_bar, E, H["final"].w[GROUP_A].mean())
    return out


def exp_decay(P):
    """Flashes on the top half for 1200 s, then rest: unused weights decay only under stimulus."""
    top = (np.arange(N) < N // 2).astype(float)
    on, rest = chain(P, stimuli.train("flash", T, DT, onset=1.5) * top, blank(T))
    half = top > 0
    return {"w lit / unlit after flashes": (on["final"].w[half].mean(), on["final"].w[~half].mean()),
        "w lit / unlit after rest": (rest["final"].w[half].mean(), rest["final"].w[~half].mean()),
        "y fraction / R-bar / E, last 10 windows": settle(on)}


def exp_drain(P):
    """Flashes (2 s every 10 s) at the positive and negative peaks across c_a: can brief
    stimuli reach the target?"""
    out = {}
    for c_a in (0.05, 0.1, 0.15, 0.2):
        Pc = Params.load(**{**P.to_dict(), "c_a": c_a})
        for sign in (1, -1):
            (H,) = chain(Pc, stimuli.train("flash", T, DT, onset=peak_time(Pc, sign) - 1))
            label = f"c_a = {c_a:g}, {'+' if sign > 0 else '-'} peak: y / R-bar / E / w"
            out[label] = (*settle(H), H["final"].w.mean())
    return out


def exp_initial(P):
    """Random weights in [-1, 1] and half the synapses connected, under three inputs."""
    out = {}
    cases = (("continuous A", steady(T, GROUP_A)), ("noise", stimuli.train("noise", T, DT)),
        ("A +phase, B -phase",
            pulses(T, peak_time(P), GROUP_A) + pulses(T, peak_time(P, -1), GROUP_B)))
    for name, X in cases:
        (H,) = chain(P, X, w0="random", density=0.5, seed=1)
        out[f"{name}: y / R-bar / E / w mean"] = (*settle(H), H["final"].w.mean())
    return out


def exp_threshold(P):
    """Each pattern's largest lit area: lowest R that fires at w = 1 and at w = 0.5."""
    out = {}
    for pattern in ("flash", "loom", "bar", "dot", "noise"):
        lit = stimuli.train(pattern, 10, DT).sum(axis=1).max()
        out[f"{pattern}: max lit px / fires above R, w = 1 / w = 0.5"] = (lit, 1 / lit, 2 / lit)
    return out


def exp_timestep(P):
    """Steps h vs the RK45 reference over 30 s of group A / B pulses at the rhythm's peaks.

    Pulses keep R away from the threshold: steady input settles on it, where y toggles and
    the reference solver crawls (minutes per simulated second).
    """
    def make(h):
        def at(sign):
            return stimuli.train("flash", 30, h, duration=0.5, onset=peak_time(P, sign) - 0.25)
        return at(1) * GROUP_A + at(-1) * GROUP_B

    ref = reference(P, make(0.005), 0.005)
    out = {"reference runtime (s)": ref["seconds"]}
    for h in (0.04, 0.02, 0.01, 0.005):
        H = run(P, make(h), h)
        out[f"h={h}: error / runtime (s)"] = (distance(H["final"], ref["final"]), H["seconds"])
    return out


EXPERIMENTS = {name[4:]: fn for name, fn in globals().items() if name.startswith("exp_")}


def clean(value):
    """Convert numpy scalars and tuples to plain JSON values."""
    if isinstance(value, tuple):
        return [clean(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    value = float(value)
    return None if np.isnan(value) else value


def provenance():
    """Model version, code commit, and environment for a results record."""
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True,
            cwd=RESULTS.parent).stdout.strip()

    return {"model": MODEL, "commit": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "arlu", "configs")),
        "date": date.today().isoformat(), "python": platform.python_version(),
        "numpy": np.__version__}


def show(name, metrics, seconds):
    """Print one experiment's metrics as aligned rows."""
    print(f"\n{name}: {EXPERIMENTS[name].__doc__}  [{seconds:.1f} s]")
    for key, value in metrics.items():
        if isinstance(value, list):
            value = " / ".join("—" if v is None else f"{v:.4g}" for v in value)
        elif isinstance(value, float):
            value = f"{value:.4g}"
        print(f"  {key:56s} {value}")


def main():
    """Run the named experiments (all by default) with default or overridden parameters."""
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("names", nargs="*", help=f"any of: {', '.join(EXPERIMENTS)}")
    args.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
        help="override default parameters")
    args.add_argument("--save", metavar="NAME", help="write JSON records to results/NAME/")
    opts = args.parse_args()
    unknown = set(opts.names) - set(EXPERIMENTS)
    if unknown:
        args.error(f"unknown experiments: {', '.join(sorted(unknown))}")
    overrides = {k: float(v) for k, v in (item.split("=", 1) for item in opts.set)}
    P = Params.load(**overrides)

    for name in opts.names or EXPERIMENTS:
        start = time.perf_counter()
        metrics = {k: clean(v) for k, v in EXPERIMENTS[name](P).items()}
        seconds = time.perf_counter() - start
        show(name, metrics, seconds)

        # One self-describing record per experiment
        if opts.save:
            folder = RESULTS / opts.save
            folder.mkdir(parents=True, exist_ok=True)
            record = {"experiment": name, "about": EXPERIMENTS[name].__doc__, **provenance(),
                "params": P.to_dict(), "settings": {"h": DT, "w0": 0.5, "density": 1.0,
                "target": TARGET}, "runtime_s": round(seconds, 3), "metrics": metrics}
            (folder / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
