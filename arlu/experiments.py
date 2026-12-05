"""Single-neuron experiments for model v1, each returning a dict of metrics.

Usage: python -m arlu.experiments [name ...] [--save NAME]
No names runs all. --save writes one JSON record per experiment to results/NAME/.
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
from arlu.model import MODEL, Params, preference, threshold
from arlu.simulate import distance, reference, run


DT = 0.01
EVERY = 10  # record every 0.1 s
N = stimuli.SIDE ** 2
GROUP_A = np.arange(N) < 10                 # top row of pixels
GROUP_B = (np.arange(N) >= 10) & (np.arange(N) < 20)  # second row
RESULTS = Path(__file__).parent.parent / "results"


def blank(T):
    """No input for T seconds."""
    return np.zeros((int(round(T / DT)), N))


def pulses(T, center, mask=None, width=0.5, period=10.0):
    """Pulses of `width` s every `period` s centered at `center` s, on the masked pixels."""
    X = stimuli.train("flash", T, DT, duration=width, period=period, onset=center - width / 2)
    return X if mask is None else X * mask


def chain(P, *blocks, state=None, w0=0.5):
    """Run input blocks back to back, carrying state; returns one history per block."""
    out, t0 = [], 0.0
    for X in blocks:
        H = run(P, X, DT, state=state, t0=t0, every=EVERY, w0=w0)
        out.append(H)
        state, t0 = H["final"], t0 + len(X) * DT
    return out


def peak_time(P, sign=1):
    """First time the preference reaches its positive (sign 1) or negative (-1) extreme."""
    return ((0.25 if sign > 0 else 0.75) - P.phi / (2 * np.pi)) % 1 / P.f


def exp_quiescence(P):
    """No input from rest, then rest after a brief tagging flash: nothing drifts, tags clear."""
    (A,) = chain(P, blank(600))
    B, C = chain(P, pulses(5, 2.5, width=5), blank(600))
    late = C["w"][-1000:]
    return {"y max at rest": A["y"].max(), "w change at rest": np.abs(A["final"].w - 0.5).max(),
        "R min at rest": A["R"].min(), "|z| max after tagging": np.abs(B["final"].z).max(),
        "|z| max after 600 s": np.abs(C["final"].z).max(), "R after 600 s": C["final"].R,
        "w drift, last 100 s": np.abs(late[-1] - late[0]).max()}


def exp_fatigue(P):
    """Continuous whole-field input for 120 s, then rest: fatigue, silencing, recovery."""
    A, B = chain(P, pulses(120, 60, width=120, period=1000), blank(300))
    silent = A["t"][(A["t"] > 0) & (A["y"] == 0)]
    recovered = B["t"][B["R"] > 0.99]
    return {"y fraction during input": A["y"].mean(), "first silence (s)": first(silent),
        "y switches (0.1 s samples)": np.abs(np.diff(A["y"])).sum(),
        "R min": A["R"].min(), "R end of input": A["final"].R,
        "R > 0.99 after rest (s)": first(recovered - 120),
        "w mean end": A["final"].w.mean()}


def exp_phase(P):
    """Pulses on group A at eight phases of the preference: weight change follows p."""
    out = {}
    for k in range(8):
        center = k / 8 / P.f + 0.5 / 8 / P.f
        _, H = chain(P, pulses(100, center, GROUP_A), blank(200))
        p = preference(center, P)
        out[f"phase {k}/8 (p = {p:+.2f}): dw A"] = H["final"].w[GROUP_A].mean() - 0.5
    return out


def exp_bias(P):
    """Continuous input to group A at bias -1, 0, 1: one-sided, balanced, one-sided."""
    out = {}
    for b in (-1.0, 0.0, 1.0):
        Pb = Params.load(**{**P.to_dict(), "b": b})
        (H,) = chain(Pb, pulses(200, 100, GROUP_A, width=200, period=1000))
        out[f"b = {b:+.0f}: w A end"] = H["final"].w[GROUP_A].mean()
    return out


def exp_competition(P):
    """Group A pulsed alone vs alongside 0, 10, 40, 90 other pixels at the same phase."""
    out, center = {}, peak_time(P)
    for extra in (0, 10, 40, 90):
        mask = (np.arange(N) < 10 + extra).astype(float)
        (H,) = chain(P, pulses(50, center, mask))
        out[f"{10 + extra:3d} tagged px: dw A / max Q / eta R"] = (
            H["final"].w[GROUP_A].mean() - 0.5, (H["Q"] / (P.eta * H["R"])).max())
    return out


def exp_contradiction(P):
    """Group A pulsed at the positive peak, then at the negative peak, then rest."""
    # Blocks start on whole preference periods, so peak times are block-relative
    plus, minus = peak_time(P), peak_time(P, -1)
    A, B, C = chain(P, pulses(200, plus, GROUP_A), pulses(200, minus, GROUP_A), blank(300))
    return {"w A after positive": A["final"].w[GROUP_A].mean(),
        "w A after negative": B["final"].w[GROUP_A].mean(),
        "w A after rest": C["final"].w[GROUP_A].mean(),
        "w others change": np.abs(C["final"].w[~GROUP_A] - 0.5).max()}


def exp_saturation(P):
    """Saturated weights (w = 1) pulsed at the positive peak: tags consumed, resources charged."""
    A, B = chain(P, pulses(50, peak_time(P), GROUP_A), blank(300), w0=1.0)
    (E,) = chain(Params.load(**{**P.to_dict(), "eta": 0.0}), pulses(50, peak_time(P), GROUP_A),
        w0=1.0)
    used, base = A["use"].sum() * DT * EVERY, E["use"].sum() * DT * EVERY
    return {"w A min": min(A["w"][:, GROUP_A].min(), B["final"].w[GROUP_A].min()),
        "|z| A max during": np.abs(A["z"][:, GROUP_A]).max(),
        "|z| A after rest": np.abs(B["final"].z).max(),
        "resource used": used, "resource used, eta = 0": base}


def exp_threshold(P):
    """Fixed threshold s N against each 10x10 pattern's largest lit area."""
    out = {"threshold (N = 100)": threshold(N, P)}
    for pattern in ("flash", "loom", "bar", "dot", "noise"):
        lit = stimuli.train(pattern, 10, DT).sum(axis=1).max()
        out[f"{pattern}: max lit px / fires at w = 1, R = 1"] = (lit, lit >= threshold(N, P))
    return out


def exp_patterns(P):
    """Each 10x10 pattern for 300 s (2 s every 10 s) at s = 0.1 and 0.03."""
    out = {}
    for s in (0.1, 0.03):
        Ps = Params.load(**{**P.to_dict(), "s": s})
        for pattern in ("flash", "loom", "bar", "dot", "noise"):
            (H,) = chain(Ps, stimuli.train(pattern, 300, DT))
            w = H["final"].w
            out[f"s={s} {pattern}: y frac / R min / w mean / w max"] = (
                H["y"].mean(), H["R"].min(), w.mean(), w.max())
    return out


def exp_timestep(P):
    """Steps h vs the RK45 reference: a flash train, then continuous input at the threshold."""
    def flashes(h):
        return stimuli.train("flash", 120, h)

    def steady(h):
        return stimuli.train("flash", 30, h, duration=30, period=1000)

    out = {}
    for name, make in (("flashes", flashes), ("steady", steady)):
        ref = reference(P, make(0.005), 0.005)
        out[f"{name}: reference runtime (s)"] = ref["seconds"]
        for h in (0.04, 0.02, 0.01, 0.005):
            H = run(P, make(h), h)
            out[f"{name} h={h}: error / runtime (s) / y on-time (s) / y switches"] = (
                distance(H["final"], ref["final"]), H["seconds"], H["y"].sum() * h,
                np.abs(np.diff(H["y"])).sum())
    return out


def exp_window(P):
    """Weight commits every 1-512 steps, bar train at s = 0.05: error vs window 1, runtime."""
    Ps = Params.load(**{**P.to_dict(), "s": 0.05})
    X = stimuli.train("bar", 120, DT)
    base = run(Ps, X, DT)
    out = {}
    for window in (1, 4, 16, 64, 512):
        H = run(Ps, X, DT, window=window)
        out[f"window={window:3d}: error / runtime (s) / steps where y differs"] = (
            distance(H["final"], base["final"]), H["seconds"], np.abs(H["y"] - base["y"]).sum())
    return out


def first(values):
    """First element of an array, or NaN when it is empty."""
    return values[0] if len(values) else np.nan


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
    """Run the named experiments (all by default) with default parameters."""
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("names", nargs="*", help=f"any of: {', '.join(EXPERIMENTS)}")
    args.add_argument("--save", metavar="NAME", help="write JSON records to results/NAME/")
    opts = args.parse_args()
    unknown = set(opts.names) - set(EXPERIMENTS)
    if unknown:
        args.error(f"unknown experiments: {', '.join(sorted(unknown))}")
    P = Params.load()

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
                "params": P.to_dict(), "settings": {"h": DT, "w0": 0.5, "window": 1},
                "runtime_s": round(seconds, 3), "metrics": metrics}
            (folder / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
