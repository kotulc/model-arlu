"""Figures for the competitive-neuron study from results/competitive/*.json.

Usage: python scripts/compare_plots.py [RESULTS ASSETS]   Reads results/RESULTS/ (default
competitive) and writes docs/_assets/ASSETS/*.png (default competitive).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent
NAMES = sys.argv[1:3] if len(sys.argv) > 2 else ("competitive", "competitive")
DATA, OUT = ROOT / "results" / NAMES[0], ROOT / "docs" / "_assets" / NAMES[1]
COLORS = {"baseline": "#257de0", "scratch": "#f47230", "competitive": "#00b894",
    "fixed-R": "#f2a600", "no-competition": "#ee7fac", "no-decay": "#008a17",
    "signed": "#8a5cd6"}
MODELS = ("baseline", "scratch", "competitive")
INK, GRID = "#333333", "#e5e5e5"
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "font.size": 9, "lines.linewidth": 1.5})


def rows(part):
    """Rows of one results file."""
    return json.loads((DATA / f"{part}.json").read_text())["rows"]


def find(table, **keys):
    """The first row matching every key."""
    return next(r for r in table if all(r.get(k) == v for k, v in keys.items()))


def traces():
    """Last 20 s of drive and activation under persistent signal plus noise (n = 100)."""
    table = rows("regimes")
    fig, axes = plt.subplots(3, 1, figsize=(8, 5.5), sharex=True, layout="constrained")
    for ax, m in zip(axes, MODELS):
        tr = find(table, variant=m, protocol="persistent", n=100, seed=0)["trace"]
        t = np.arange(len(tr["d"])) * 0.01
        ax.plot(t, tr["d"], color=COLORS[m], lw=1)
        ax.fill_between(t, 0, np.array(tr["y"]) * 0.15, step="post", color=COLORS[m], alpha=0.3,
            lw=0)
        ax.axhline(1, color=INK, ls=":", lw=1)
        ax.set(ylabel="Drive", title=f"{m}: drive (line), firing (band)")
    axes[-1].set_xlabel("Time within the last 20 s (s)")
    fig.savefig(OUT / "traces.png", dpi=150)


def weights():
    """Mean signal and background weights over 4 h of mixed blocks, per variant."""
    table = [r for r in rows("regimes") if r["protocol"] == "extended"]
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.5), sharex=True, layout="constrained")
    for ax, r in zip(axes.flat, table):
        tr = r["trace"]
        t = np.arange(len(tr["w_signal"])) * 10 / 3600
        ax.plot(t, tr["w_signal"], color=COLORS[r["variant"]], label="signal (A, B)")
        ax.plot(t, tr["w_background"], color=COLORS[r["variant"]], ls="--", label="background")
        ax.set_title(r["variant"])
    axes.flat[-1].axis("off")
    axes[0, 0].legend(frameon=False)
    for ax in axes[1]:
        ax.set_xlabel("Hours")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean weight")
    fig.savefig(OUT / "weights.png", dpi=150)


def rasters():
    """Population firing (1 s bins) of 200 random cells per model, with noise."""
    data = np.load(DATA / "population.npz")
    meta = json.loads((DATA / "population.json").read_text())["meta"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True, layout="constrained")
    edges = np.cumsum([0] + [b["length"] for b in meta["blocks"]])
    for ax, m in zip(axes, MODELS):
        ax.imshow(data[f"{m}_random-noise"].T / 255, aspect="auto", cmap="Blues", vmin=0,
            vmax=1, interpolation="nearest")
        ax.grid(False)
        for e in edges[1:-1]:
            ax.axvline(e, color=INK, lw=0.8)
        ax.set_ylabel("Cell")
        ax.set_title(m, loc="left", pad=16 if m == MODELS[0] else 6)
    for b, a, z in zip(meta["blocks"], edges[:-1], edges[1:]):
        axes[0].text((a + z) / 2, -4, b["pattern"], ha="center", va="bottom", color=INK)
    axes[-1].set_xlabel("Time (s); firing share per 1 s, darker is more")
    fig.savefig(OUT / "population.png", dpi=150)


def sweep():
    """Regime of the competitive cell across eta and rho, persistent and intermittent signal."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    for ax, protocol in zip(axes, ("persistent", "intermittent")):
        sweep_panel(ax, [r for r in rows("sweep") if r["protocol"] == protocol], protocol)
    fig.savefig(OUT / "sweep.png", dpi=150)


def sweep_panel(ax, table, protocol):
    """One eta x rho grid: color is signal minus background weight; text is the regime."""
    etas, rhos = (0.001, 0.01, 0.1, 1.0), (0.0125, 0.05, 0.2)
    grid = np.zeros((len(rhos), len(etas)))
    for i, rho in enumerate(rhos):
        for j, eta in enumerate(etas):
            p = {} if (eta, rho) == (0.01, 0.05) else dict(eta=eta, rho=rho)
            r = find(table, params=p)
            grid[i, j] = r["differentiation"]
            ax.text(j, i, f"{r['regime']}\nΔw {r['differentiation']:+.2f}\nrate "
                f"{r['rate']:.2f}", ha="center", va="center", fontsize=7, color=INK)
    ax.imshow(grid, cmap="BrBG", vmin=-6, vmax=6, alpha=0.5)
    ax.grid(False)
    ax.set(xticks=range(len(etas)), xticklabels=etas, yticks=range(len(rhos)),
        yticklabels=rhos, xlabel="η (plasticity)", ylabel="ρ (recovery)",
        title=f"{protocol}: signal − background weight (color), regime")


def timestep():
    """Mean signal weight after 300 s against step size, per model."""
    table = [r for r in rows("timestep") if r.get("window") is None]
    fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
    for m in MODELS:
        rs = sorted((r for r in table if r["variant"] == m), key=lambda r: r["h"])
        ax.plot([r["h"] for r in rs], [r["w_signal"] for r in rs], "o-", ms=4,
            color=COLORS[m], label=m)
    ax.set(xscale="log", xlabel="Step h (s)", ylabel="Mean signal weight at 300 s")
    ax.legend(frameon=False)
    fig.savefig(OUT / "timestep.png", dpi=150)


def main():
    """Draw every figure whose data exists."""
    OUT.mkdir(parents=True, exist_ok=True)
    for fn, need in ((traces, "regimes"), (weights, "regimes"), (sweep, "sweep"),
            (timestep, "timestep"), (rasters, "population")):
        if (DATA / f"{need}.json").exists():
            fn()
            print("drew", fn.__name__)


if __name__ == "__main__":
    main()
