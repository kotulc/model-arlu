"""Property checks of model v1: invariants, limits, and spec claims, reported pass or fail.

Usage: python -m arlu.checks [--save NAME]
Exits non-zero if any check fails. --save writes results/NAME/checks.json.
"""
import argparse
import json
import sys

import numpy as np

from arlu.experiments import RESULTS, provenance
from arlu.model import Params, State, allocation, preference, rates, step, threshold
from arlu.simulate import Unstable, distance, run


P = Params.load()
RNG = np.random.default_rng(0)


def tagged(n=100):
    """A reproducible state with random weights, tags, and resources."""
    return State(w=RNG.uniform(0, 1, n), z=RNG.uniform(-1, 1, n), R=float(RNG.uniform(0.1, 1)))


def advance(state, X, P, h=0.01, t0=0.0):
    """Step a state through inputs with plain calls to step."""
    for k, x in enumerate(X):
        state, _ = step(state, x, t0 + k * h, P, h)
    return state


def check_consistent():
    """Step matches the continuous right-hand side: (step - state) / h -> rates as h -> 0."""
    s, x = tagged(), RNG.uniform(0, 1, 100)
    d = rates(s, x, 1.3, P)
    errs = []
    for h in (1e-3, 1e-4, 1e-5):
        n, _ = step(s, x, 1.3, P, h)
        errs.append(max(np.abs((n.w - s.w) / h - d["w"]).max(),
            np.abs((n.z - s.z) / h - d["z"]).max(), abs((n.R - s.R) / h - d["R"])))
    return errs[-1] < errs[0] / 50, f"slope error {errs[0]:.1e} -> {errs[-1]:.1e}"


def check_bounds():
    """Random and extreme parameters, inputs, sizes, and steps never leave the state box."""
    trials = 0
    for n in (1, 10, 100, 2000):
        for h in (1e-3, 0.1, 1.0, 10.0):
            for _ in range(10):
                Pr = Params(eta=RNG.uniform(0, 100), rho=RNG.uniform(1e-3, 100),
                    c_a=RNG.uniform(0, 100), c_w=RNG.uniform(0, 100), f=RNG.uniform(1e-3, 10),
                    phi=RNG.uniform(0, 2 * np.pi), b=RNG.uniform(-1, 1),
                    s=RNG.uniform(1e-3, 1)).validate()
                kind = trials % 3
                X = [RNG.uniform(0, 1, (50, n)), np.zeros((50, n)), np.ones((50, n))][kind]
                try:
                    run(Pr, X, h, state=tagged(n))
                except Unstable as error:
                    return False, f"n={n} h={h}: {error}"
                trials += 1
    return True, f"{trials} runs of 50 steps, n up to 2000, h up to 10"


def check_zero_eta():
    """With eta = 0, tags and weights never change and nothing is spent on consolidation."""
    P0 = Params.load(eta=0.0)
    s = tagged()
    H = run(P0, RNG.uniform(0, 1, (500, 100)), 0.01, state=s)
    same = np.array_equal(H["final"].w, s.w) and np.array_equal(H["final"].z, s.z)
    return same and H["Q"].max() == 0, f"Q max {H['Q'].max()}"


def check_quiescence():
    """Without input, tags decay to zero, resources recover, and weights settle."""
    a = advance(tagged(), np.zeros((50000, 100)), P, h=0.05)
    b = advance(a, np.zeros((2000, 100)), P, h=0.05)
    ok = np.abs(a.z).max() < 1e-6 and a.R > 0.999 and distance(a, b) < 1e-6
    return ok, f"|z| {np.abs(a.z).max():.1e}, R {a.R:.6f}, later drift {distance(a, b):.1e}"


def check_no_drift():
    """Zero tags and no input: weights and tags are exactly unchanged."""
    s = State(w=RNG.uniform(0, 1, 100), z=np.zeros(100), R=0.4)
    a = advance(s, np.zeros((1000, 100)), P)
    return np.array_equal(a.w, s.w) and np.array_equal(a.z, s.z), f"R 0.4 -> {a.R:.3f}"


def check_saturation():
    """Saturated weights hold, while their tags are still consumed and charged for."""
    n = 10
    up = advance(State(w=np.ones(n), z=np.full(n, 0.8), R=1.0), np.zeros((500, n)), P)
    down = advance(State(w=np.zeros(n), z=np.full(n, -0.8), R=1.0), np.zeros((500, n)), P)
    ok = (up.w == 1).all() and (down.w == 0).all() and up.z.max() < 0.8 \
        and down.z.min() > -0.8 and up.R < 1 and down.R < 1
    return ok, f"z 0.8 -> {up.z.max():.3f}, -0.8 -> {down.z.min():.3f}, R -> {up.R:.3f}"


def check_competition():
    """Total allocation stays below eta R; one tag's share falls as other tags grow."""
    bound = all(np.abs(allocation(s.z, s.R, P)[1]).sum() <= P.eta * s.R
        for s in (tagged() for _ in range(200)))
    shares = []
    for other in (0.0, 0.2, 0.5, 1.0):
        z = np.full(100, other)
        z[0] = 0.5
        shares.append(allocation(z, 1.0, P)[1][0])
    falling = all(a > b for a, b in zip(shares, shares[1:]))
    return bound and falling, "q of one tag: " + ", ".join(f"{q:.4f}" for q in shares)


def check_phase():
    """Pulses at the positive and negative peaks move weights in opposite directions;
    an intermediate phase moves them less, and b = +-1 makes the preference one-sided."""
    def dw(center):
        X = np.zeros((2000, 10))  # two periods, so both pulses have time to consolidate
        on = int((center - 0.25) / 0.01)
        X[on:on + 50] = 1
        return advance(State.rest(10), X, P).w.mean() - 0.5

    period = 1 / P.f
    plus, minus, middle = dw(period / 4), dw(3 * period / 4), dw(period / 12)
    t = np.linspace(0, 2 * period, 1000)
    sided = (preference(t, Params.load(b=1.0)) >= 0).all() \
        and (preference(t, Params.load(b=-1.0)) <= 0).all()
    ok = plus > 0 > minus and 0 < middle < plus and sided
    return ok, f"dw at +peak {plus:+.3f}, -peak {minus:+.3f}, 30 deg {middle:+.3f}"


def check_threshold():
    """theta = s N; the same input fires at full resources but not at half."""
    w, x = np.full(100, 0.6), np.zeros(100)
    x[:20] = 1  # drive sum(w x) = 12 against theta = 10
    y_full = step(State(w=w, z=np.zeros(100), R=1.0), x, 0, P, 0.01)[1]["y"]
    y_half = step(State(w=w, z=np.zeros(100), R=0.5), x, 0, P, 0.01)[1]["y"]
    ok = threshold(100, P) == 10 and y_full == 1 and y_half == 0
    return ok, f"theta {threshold(100, P)}, y at R=1: {y_full:.0f}, at R=0.5: {y_half:.0f}"


def check_resources():
    """dR = rho(1 - R) - c_a R y - c_w sum|q|, and sum|q| = eta R L."""
    s, x = tagged(), np.ones(100)
    d = rates(s, x, 0.0, P)
    k, q, L = allocation(s.z, s.R, P)
    manual = P.rho * (1 - s.R) - P.c_a * s.R * d["y"] - P.c_w * np.abs(q).sum()
    ok = np.isclose(d["R"], manual) and np.isclose(np.abs(q).sum(), P.eta * s.R * L)
    return ok, f"dR {d['R']:.6f} vs {manual:.6f}"


def check_window_one():
    """A one-step commit window equals plain stepping exactly."""
    X, s = RNG.uniform(0, 1, (500, 100)), tagged()
    H = run(P, X, 0.01, state=s, window=1)
    a = advance(s, X, P)
    return distance(H["final"], a) == 0, f"difference {distance(H['final'], a)}"


def check_order():
    """Errors against a fine step fall about in half as h halves (first order), away from
    the activation threshold (s = 1, never fires); see exp_timestep for threshold effects."""
    s, Ps = tagged(), Params.load(s=1.0)
    X = np.zeros((64 * 200, 100))
    X[: 64 * 100, :30] = 1
    finals = {}
    for m in (1, 2, 4, 64):  # h = 0.04 / m
        finals[m] = run(Ps, X[:: 64 // m] if m < 64 else X, 0.04 / m, state=s)["final"]
    ref = finals[64]
    errs = [distance(finals[m], ref) for m in (1, 2, 4)]
    ratios = [a / b for a, b in zip(errs, errs[1:])]
    return all(1.6 < r < 2.6 for r in ratios), "ratios " + ", ".join(f"{r:.2f}" for r in ratios)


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
        print(f"{'PASS' if ok else 'FAIL'}  {name:12s} {detail}")

    if opts.save:
        folder = RESULTS / opts.save
        folder.mkdir(parents=True, exist_ok=True)
        record = {**provenance(), "params": P.to_dict(), "checks": rows}
        (folder / "checks.json").write_text(json.dumps(record, indent=2) + "\n")
    sys.exit(0 if all(r["pass"] for r in rows) else 1)


if __name__ == "__main__":
    main()
