"""Property checks of model v2: invariants, limits, and spec claims, reported pass or fail.

Usage: python -m arlu.checks [--save NAME]
Exits non-zero if any check fails. --save writes results/NAME/checks.json.
"""
import argparse
import json
import sys
from dataclasses import replace

import numpy as np

from arlu.experiments import RESULTS, provenance
from arlu.model import (TARGET, Params, State, activation, bias, consolidate, preference,
    resource_rate, step)
from arlu.simulate import Unstable, initial, run


P = Params.load()
RNG = np.random.default_rng(0)


def window(z, R_bar, w=None):
    """A state at the end of a window with tags z and mean resource R_bar over 1 s of stimulus."""
    w = np.zeros(len(z)) if w is None else w
    return State(w=w, m=np.ones(len(z)), R=R_bar, z=np.asarray(z, float), R_sum=R_bar, T_stim=1.0)


def check_bounds():
    """Random parameters, weights, masks, inputs, sizes, and steps keep w in [-1, 1], R in [0, 1]."""
    trials = 0
    for n in (1, 10, 100, 2000):
        for h in (1e-3, 0.1, 1.0):
            for _ in range(10):
                Pr = Params(rho=RNG.uniform(1e-3, 10), c_a=RNG.uniform(0, 10),
                    f=RNG.uniform(1e-3, 5), phi=RNG.uniform(0, 2 * np.pi),
                    W=RNG.uniform(h, 20 * h), lam=RNG.uniform(0, 10)).validate()
                X = [RNG.uniform(0, 1, (200, n)), np.zeros((200, n)), np.ones((200, n))][trials % 3]
                try:
                    run(Pr, X, h, w0="random", density=RNG.uniform(0.1, 1), seed=trials)
                except Unstable as error:
                    return False, f"n={n} h={h}: {error}"
                trials += 1
    return True, f"{trials} runs of 200 steps, n up to 2000, h up to 1"


def check_quiescence():
    """No stimulus: tags stay zero, windows change nothing, R recovers to 1."""
    s = replace(initial(100, w0="random", seed=2), R=0.3)
    H = run(P, np.zeros((5000, 100)), 0.01, state=s)
    f = H["final"]
    ok = np.array_equal(f.w, s.w) and not f.z.any() and f.R > 0.9
    return ok, f"R 0.3 -> {f.R:.3f}, w unchanged, tags zero"


def check_preference():
    """b(0.5) = 0; p spans [-1, 1] at R = 0.5, is one-sided past R = 0.73 / 0.27, and +-1 at 1 / 0."""
    t = np.linspace(0, 1 / P.f, 2001)
    rng = {R: (min(preference(s, R, P) for s in t), max(preference(s, R, P) for s in t))
        for R in (0.0, 0.2, 0.5, 0.8, 1.0)}
    ok = bias(0.5) == 0 and np.allclose(rng[0.5], (-1, 1)) and rng[0.8][0] > 0 > rng[0.2][1] \
        and rng[1.0] == (1.0, 1.0) and rng[0.0] == (-1.0, -1.0)
    return ok, ", ".join(f"R={R}: [{lo:+.2f}, {hi:+.2f}]" for R, (lo, hi) in rng.items())


def check_stimulus_only():
    """Tags and the resource average accumulate only on steps with a stimulus."""
    s, x = initial(10), np.zeros(10)
    a, _ = step(s, x, 1.0, P, 0.01)
    x[0] = 1
    b, _ = step(s, x, 1.0, P, 0.01)
    ok = not a.z.any() and a.T_stim == 0 and b.z[0] != 0 and not b.z[1:].any() and b.T_stim > 0
    return ok, f"no stimulus: T_stim {a.T_stim}; stimulus: z0 {b.z[0]:+.4f}"


def check_equilibrium():
    """At mean R = 0.5 nothing changes, whatever the tags."""
    s = window(RNG.uniform(-1, 1, 100), TARGET, w=RNG.uniform(-1, 1, 100))
    new, info = consolidate(s)
    return np.array_equal(new.w, s.w) and info["E"] == 0, f"E {info['E']}"


def check_sign():
    """The tag sets the direction, the error only the size: over- and under-activity both move
    a positive tag's weight up and a negative tag's weight down."""
    moves = {}
    for R_bar in (0.2, 0.8):
        new, _ = consolidate(window([0.5, -0.5], R_bar))
        moves[R_bar] = new.w
    ok = all(w[0] > 0 > w[1] for w in moves.values())
    return ok, ", ".join(f"R-bar {R}: dw {w[0]:+.3f}, {w[1]:+.3f}" for R, w in moves.items())


def check_budget():
    """Total change stays below |E| <= 0.5, and the budget grows with the distance from 0.5."""
    totals = []
    for R_bar in (0.5, 0.6, 0.8, 1.0):
        new, info = consolidate(window(RNG.uniform(-5, 5, 100), R_bar))
        totals.append((np.abs(info["q"]).sum(), abs(info["E"])))
    ok = all(q < E or q == E == 0 for q, E in totals) and all(
        a[0] < b[0] for a, b in zip(totals, totals[1:]))
    return ok, "total |q|: " + ", ".join(f"{q:.3f} (|E| {E:.1f})" for q, E in totals)


def check_competition():
    """One tag's share falls as other tags grow."""
    shares = []
    for other in (0.0, 0.2, 0.5, 1.0):
        z = np.full(100, other)
        z[0] = 0.5
        shares.append(consolidate(window(z, 1.0))[1]["q"][0])
    ok = all(a > b for a, b in zip(shares, shares[1:]))
    return ok, "q of one tag: " + ", ".join(f"{q:.4f}" for q in shares)


def check_threshold():
    """One maximal synapse never fires; two fire only when R > 0.5."""
    w, x1, x2 = np.ones(100), np.zeros(100), np.zeros(100)
    x1[0], x2[:2] = 1, 1
    one, half, above = activation(w, x1, 1.0), activation(w, x2, 0.5), activation(w, x2, 0.51)
    ok = one == 0 and half == 0 and above == 1
    return ok, f"one at R=1: {one:.0f}; two at R=0.5: {half:.0f}, at 0.51: {above:.0f}"


def check_mask():
    """Unconnected synapses never drive activation or collect tags."""
    m = np.zeros(10)
    m[:5] = 1
    s = State.rest(np.ones(10), m)
    x = np.zeros(10)
    x[5:] = 1
    new, snap = step(s, x, 2.5, P, 0.01)
    return snap["y"] == 0 and not new.z.any(), f"y {snap['y']:.0f}, tags {np.abs(new.z).max()}"


def check_resources():
    """R steps exactly: with y fixed, R(t) = target + (R0 - target) exp(-rho t), target
    1 - c_a y / rho, until R reaches 0."""
    s, x = replace(initial(10), R=0.9), np.ones(10)
    errs = []
    for y in (0, 1):
        target = 1 - P.c_a * y / P.rho
        Ry = s.R
        for k in range(100):  # 1 s: firing keeps R above 1 / drive = 0.1
            Ry = step(replace(s, R=Ry, w=np.full(10, 1.0 if y else 0.0)), x, 0, P, 0.01)[0].R
        exact = max(0.0, target + (s.R - target) * np.exp(-P.rho * 1))
        errs.append(abs(Ry - exact))
    slope = resource_rate(0.4, 1, P) == P.rho * 0.6 - P.c_a
    return max(errs) < 1e-12 and slope, f"errors {errs[0]:.1e}, {errs[1]:.1e}"


CHECKS = {name[6:]: fn for name, fn in globals().items() if name.startswith("check_")}


def main():
    """Run every check, print a table, optionally save it; exit 1 on any failure."""
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--save", metavar="NAME", help="write results/NAME/checks.json")
    opts = args.parse_args()

    rows = []
    for name, fn in CHECKS.items():
        ok, detail = fn()
        rows.append({"check": name, "pass": bool(ok), "about": fn.__doc__.split("\n")[0],
            "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {name:14s} {detail}")

    if opts.save:
        folder = RESULTS / opts.save
        folder.mkdir(parents=True, exist_ok=True)
        record = {**provenance(), "params": P.to_dict(), "checks": rows}
        (folder / "checks.json").write_text(json.dumps(record, indent=2) + "\n")
    sys.exit(0 if all(r["pass"] for r in rows) else 1)


if __name__ == "__main__":
    main()
