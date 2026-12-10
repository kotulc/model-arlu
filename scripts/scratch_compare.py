"""Run from the repository root with python scripts/scratch_compare.py."""
import json
import sys
from dataclasses import replace
from math import log
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arlu import model as v3, scratch_cell as cell

N, ACTIVE, H, HOLD = 12, 3, 0.01, 0.25
OUT = ROOT / "results" / "scratch-cell"


def inputs(seed, mode, seconds, alpha=0.1, h=H):
    rng = np.random.default_rng(seed)
    noise = rng.random((round(seconds / HOLD), N))
    signal = np.zeros_like(noise)
    if mode == "steady":
        signal[:, :ACTIVE] = 1
    elif mode == "mixed":
        # Random four-second blocks, including gaps and a second stimulus pattern.
        labels = np.repeat(rng.integers(3, size=int(np.ceil(seconds / 4))), round(4 / HOLD))
        for group in range(2):
            signal[labels[:len(signal)] == group, ACTIVE*group:ACTIVE*(group+1)] = 1
    elif mode != "background":
        raise ValueError(mode)
    return np.repeat(signal + alpha * noise, round(HOLD / h), axis=0)


def initial(seed):
    return np.random.default_rng(10000 + seed).uniform(0.1, 0.3, N)


def simulate(X, w, p, h=H, state=None):
    scratch = isinstance(p, cell.Params)
    s = state or (cell.State(w) if scratch else v3.State.rest(w))
    drive, firing, weights = np.empty(len(X)), np.empty(len(X), bool), []
    for k, u in enumerate(X):
        if k % round(1/h) == 0:
            weights.append(s.w)
        if scratch:
            s, drive[k] = cell.step(s, u, p, h)
            firing[k] = s.firing
        else:
            s, snap = v3.step(s, u, k*h, p, h)
            drive[k], firing[k] = snap["d"], snap["y"]
    weights = np.array(weights)
    assert np.isfinite(drive).all() and np.isfinite(weights).all() and np.isfinite(s.w).all()
    return drive, firing, weights, s


def summarize(run, h=H):
    d, y, weights, s = run
    d, y = d[len(d)//2:], y[len(y)//2:]
    starts = np.flatnonzero(y[1:] & ~y[:-1]) + 1
    ends = np.flatnonzero(~y[1:] & y[:-1]) + 1
    intervals = np.diff(starts)*h
    ends = ends[ends > starts[0]] if len(starts) else []
    durations = (ends - starts[:len(ends)])*h if len(ends) else []
    q = max(1, len(weights)//4)
    drift = weights[-q:].mean(axis=0) - weights[-2*q:-q].mean(axis=0)
    return dict(mae=float(np.mean(abs(d-1))), duty=float(y.mean()),
                episodes_per_min=len(starts)*60/(len(y)*h),
                interval_s=float(intervals.mean()) if len(intervals) else None,
                interval_cv=float(intervals.std()/intervals.mean()) if len(intervals)>1 else None,
                episode_s=float(np.mean(durations)) if len(durations) else None,
                late_weight_shift=float(np.max(abs(drift))),
                peak_abs_weight=float(max(abs(weights).max(), abs(s.w).max())),
                final_weights=s.w.tolist())


def checks():
    p = replace(cell.Params(), eta=0)
    # I=1.2: solve the two threshold crossings for the asymptotic cycle.
    I = 1.2
    on = p.hysteresis / (I*p.depletion)
    off = log((I-1+p.hysteresis)/(I-1))/p.recovery
    run = simulate(np.full((20000, 1), I), np.ones(1), p, h=0.005)
    m = summarize(run, 0.005)
    assert abs(m["episode_s"]-on) < 0.015 and abs(m["interval_s"]-on-off) < 0.09
    assert np.array_equal(run[-1].w, [1])
    for u, direction in [(0.2, 1), (1.1, -1)]:
        s = cell.State(np.ones(2))
        new, d = cell.step(s, np.array([u, 0.0]), cell.Params(), H)
        assert d == u and direction*(new.w[0]-1) > 0 and new.w[1] < 1
    # A weak positive synapse coactive during overshoot can cross zero.
    s, _ = cell.step(cell.State(np.array([2., 0.001])), np.ones(2), cell.Params(), H)
    assert s.w[1] < 0
    # Repeated activation saturates depletion at zero; silence recovers exponentially.
    s, _ = cell.step(cell.State(np.array([100.]), 0.02), np.ones(1), p, 1)
    assert s.R == 0
    s, _ = cell.step(s, np.zeros(1), p, 1)
    assert np.isclose(s.R, 1 - np.exp(-p.recovery))
    return dict(predicted_on_s=on, predicted_period_s=on+off,
                measured_on_s=m["episode_s"], measured_period_s=m["interval_s"])


def main():
    results = dict(checks=checks(), tuning=[], comparison=[], controls=[], long_run=[])
    base = cell.Params()
    for eta in (0.03, 0.1, 0.3):
        for lam in (0, 0.025, 0.15, 0.5):
            p = replace(base, eta=eta, competition=lam)
            for mode in ("steady", "mixed", "background"):
                X = inputs(0, mode, 600, h=0.05)
                m = summarize(simulate(X, initial(0), p, 0.05), 0.05)
                results["tuning"].append(dict(eta=eta, competition=lam, mode=mode, **m))
    for seed in range(1, 6):
        for mode in ("steady", "mixed", "background"):
            X = inputs(seed, mode, 1200)
            for name, p in (("scratch", base), ("v3", v3.Params.load())):
                run = simulate(X, initial(seed), p)
                results["comparison"].append(dict(seed=seed, mode=mode, model=name, **summarize(run)))
                if name == "scratch" and mode == "steady":
                    for alpha in (0, 0.1, 0.2):
                        for probe in ("steady", "background"):
                            replay = inputs(seed+100, probe, 120, alpha)
                            m = summarize(simulate(replay, run[-1].w, replace(base, eta=0)))
                            results["controls"].append(dict(seed=seed, alpha=alpha, mode=probe, **m))
    for mode in ("steady", "mixed", "background"):
        X = inputs(10, mode, 7200)
        run = simulate(X, initial(10), base)
        results["long_run"].append(dict(mode=mode, end_hours=2, **summarize(run)))
        X = inputs(12, mode, 7200)
        run = simulate(X, run[-1].w, base, state=run[-1])
        results["long_run"].append(dict(mode=mode, end_hours=4, **summarize(run)))
    for h in (0.05, H, H/2, H/4):
        X = inputs(11, "steady", 600, h=h)
        results.setdefault("timestep", []).append(dict(h=h, **summarize(simulate(X, initial(11), base, h), h)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


def plot_example():
    """Optional figure reproduction: python scripts/scratch_compare.py --plot (Matplotlib)."""
    import matplotlib.pyplot as plt

    X = inputs(1, "steady", 1200)
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), layout="constrained")
    for name, p, color in (("Scratch", cell.Params(), "#007777"), ("v3", v3.Params.load(), "#ad5025")):
        d, y, w, _ = simulate(X, initial(1), p)
        n = round(4 / H)
        t = np.arange(n)*H
        axes[0].plot(t, d[-n:], label=name, color=color)
        axes[1].step(t, y[-n:] + (1.5 if name == "Scratch" else 0), where="post", color=color)
        for cols, style, group in ((slice(0, ACTIVE), "-", "stimulated"),
                                   (slice(ACTIVE, None), "--", "background only")):
            axes[2].plot(np.arange(len(w))/60, w[:, cols].mean(axis=1), style,
                         color=color, label=f"{name}, {group}")
    axes[0].axhline(1, ls=":", color="gray")
    axes[0].set(ylabel="Drive", title="Steady stimulus plus positive noise  |  matched seed 1")
    axes[0].legend(ncols=2)
    axes[1].set(yticks=[0.5, 2], yticklabels=["v3", "Scratch"], ylabel="Firing episodes",
                xlabel="Time within final four seconds (s)")
    axes[2].set(ylabel="Mean weight", xlabel="Training time (min)")
    axes[2].legend(ncols=2)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "steady.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] == ["--plot"]:
        plot_example()
    else:
        main()
