"""Single-cell comparison of the baseline (v3), the scratch cell, and the competitive neuron.

Usage: python scripts/compare_cells.py PART [WORKERS]   (PART: regimes, traits, capacity, sweep,
timestep, or all; WORKERS defaults to half the cores). Writes results/competitive/PART.json.
See docs/archive/studies/competitive.md.
"""
import json
import os
import sys
from copy import deepcopy
from itertools import product
from multiprocessing import Pool
from pathlib import Path

# One math-library thread per worker: parallelism comes from the pool
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arlu import cells, competitive, stimuli  # noqa: E402
from capacity import auc, lower_priority, patterns, unseen  # noqa: E402


H = 0.01                 # timestep (s)
HOLD, ALPHA = 0.25, 0.1  # background noise: redrawn every HOLD s, uniform in [0, ALPHA]
SNAP = 10.0              # weight snapshot interval (s)
BURST_GAP = 1.0          # firing episodes closer than this (s) form one burst
SIZES, SEEDS = (10, 100, 1000), (0, 1, 2)
OUT = ROOT / "results" / "competitive"

# Name: (kind, parameter overrides)
VARIANTS = {"baseline": ("baseline", {}), "scratch": ("scratch", {}),
    "competitive": ("competitive", {}), "no-hysteresis": ("competitive", dict(hyst=0.0))}
MODELS = ("baseline", "scratch", "competitive")


# Stimuli

def noise(rng, n, T, h, alpha=ALPHA):
    """Background noise for T s: uniform in [0, alpha] per input, redrawn every HOLD s."""
    frames = alpha * rng.random((int(np.ceil(T / HOLD)) + 1, n))
    return np.repeat(frames, round(HOLD / h), axis=0)[:round(T / h)]


def segment(n, T, inputs=None, amp=1.0, duration=None, period=10.0):
    """Signal frames (one per HOLD s) for T s on the `inputs` (a slice; None for no signal),
    continuous or `duration` s every `period` s; returns the frames and those with signal on."""
    t = np.arange(round(T / HOLD)) * HOLD
    on = np.zeros(len(t), bool) if inputs is None else (
        t % period < duration if duration else np.ones(len(t), bool))
    X = np.zeros((len(t), n))
    if inputs is not None:
        X[:, inputs] = amp
    return X * on[:, None], on


def protocol(name, n, rng, alpha=ALPHA, density=1.0, amp=1.0, floor=0.0):
    """Noisy signal protocols of the specification on groups A and B (a quarter of the inputs
    each, at amplitude amp); background is a tonic floor plus noise uniform in [0, alpha] on a
    share `density` of the inputs per frame. Returns frames (one per HOLD s, signal plus noise), signal-on frames, and block
    lengths (s)."""
    k = max(1, n // 4)
    A, B = slice(0, k), slice(k, 2 * k)
    blocks = {"background": [(1200, None)], "persistent": [(1200, A, amp)],
        "intermittent": [(1200, A, amp, 2.0)], "changing": [(600, A, amp), (600, B, amp),
        (300, A, amp)], "strong": [(1200, A, 4.0)], "short": [(300, A, amp)],
        "mixed": [(4, [A, B, None][g], amp) for g in rng.integers(3, size=600)],
        "extended": [(4, [A, B, None][g], amp) for g in rng.integers(3, size=3600)]}[name]
    F, on = (np.concatenate(p) for p in zip(*(segment(n, *b) for b in blocks)))
    noise = floor + alpha * rng.random(F.shape) * (rng.random(F.shape) < density)
    return F + noise, on, [b[0] for b in blocks]


def start(n, k, rng, drive=2.0):
    """Starting weights uniform in [0, 2 drive / k]: k active inputs give about `drive`."""
    return rng.uniform(0, 2 * drive / k, (1, n))


# Recording and metrics

def record(c, F, h, snap=SNAP):
    """Step one cell through frames F, each held HOLD s; full-resolution drive, activation,
    resource, and weight snapshots every `snap` s (and at the end). Stops early, marked, if the
    state diverges."""
    reps, every = round(HOLD / h), round(snap / h)
    T = len(F) * reps
    d, y, R, W = np.full(T, np.nan), np.zeros(T), np.full(T, np.nan), []
    for k in range(T):
        x = F[k // reps]
        if k % every == 0:
            W.append(c.w[0].copy())
        R[k] = c.resource[0]
        dk, yk = c.step(x, h)
        d[k], y[k] = dk[0], yk[0]
        if not np.isfinite(c.w).all() or np.abs(c.w).max() > 1e6:
            return dict(d=d, y=y, R=R, W=np.array(W), diverged=k * h)
    W.append(c.w[0].copy())
    return dict(d=d, y=y, R=R, W=np.array(W), diverged=None)


def timing(y, h):
    """Firing share, episode onsets per minute, inter-onset intervals, and bursts (episodes
    closer than BURST_GAP)."""
    dy = np.diff(np.r_[0, y, 0])
    on, off = np.flatnonzero(dy > 0), np.flatnonzero(dy < 0)
    minutes, gaps = len(y) * h / 60, np.diff(on) * h
    out = dict(rate=y.mean(), onsets_per_min=len(on) / minutes,
        iai_mean=gaps.mean() if len(gaps) else None,
        iai_cv=gaps.std() / gaps.mean() if len(gaps) > 1 else None)
    if len(on):
        first = np.r_[0, np.flatnonzero((on[1:] - off[:-1]) * h >= BURST_GAP) + 1]
        last = np.r_[first[1:], len(on)] - 1
        out.update(bursts_per_min=len(first) / minutes,
            burst_s=float(np.mean((off[last] - on[first]) * h)),
            burst_size=float(np.mean(last - first + 1)))
    return out


def summary(rec, h, sig, on):
    """The specification's metrics over the second half of a run; weights at the end."""
    half = slice(len(rec["d"]) // 2, None)
    d, y, on = rec["d"][half], rec["y"][half], on[half]
    e, W = 1 - d, rec["W"]
    w, q = W[-1], max(1, (len(W) - 1) // 4)
    return dict(d_mean=np.nanmean(d), d_var=np.nanvar(d), mae=np.nanmean(abs(e)),
        mse=np.nanmean(e ** 2), **timing(y, h), resource=np.nanmean(rec["R"][half]),
        w_norm=np.linalg.norm(w), w_max=np.abs(w).max(), inhibitory=(w < 0).mean(),
        w_signal=w[sig].mean(), w_background=w[~sig].mean(),
        differentiation=w[sig].mean() - w[~sig].mean(),
        p_signal=y[on].mean() if on.any() else None,
        p_background=y[~on].mean() if (~on).any() else None,
        drift_per_h=np.abs(W[-1] - W[-1 - q]).max() / (q * SNAP) * 3600 if len(W) > 1 else None,
        diverged=rec["diverged"])


def adaptation(y, h, length, tol=0.05, bin_s=10.0):
    """Seconds until the firing share in bin_s bins stays within tol of the block's last 100 s."""
    bins = y[:round(length / h)].reshape(-1, round(bin_s / h)).mean(1)
    final = bins[-round(100 / bin_s):].mean()
    off = np.flatnonzero(np.abs(bins - final) > tol)
    return (off[-1] + 1) * bin_s if len(off) else 0.0


def trace(rec, h, sig, seconds=20.0):
    """The last `seconds` of drive, activation, and resource at full resolution, and the mean
    signal and background weights per snapshot, for figures."""
    tail = slice(-round(seconds / h), None)
    return dict(d=rec["d"][tail], y=rec["y"][tail], R=rec["R"][tail],
        w_signal=rec["W"][:, sig].mean(1), w_background=rec["W"][:, ~sig].mean(1))


# Parts

def regimes(spec):
    """One noisy protocol of the specification for one variant: metrics (and a trace)."""
    rng = np.random.default_rng(spec["seed"])
    n, name = spec["n"], spec["protocol"]
    kind, over = VARIANTS[spec["variant"]]
    F, on, lengths = protocol(name, n, rng, **spec.get("stim", {}))
    k = max(1, n // 4)
    sig = np.arange(n) < (2 * k if name in ("changing", "mixed", "extended") else k)
    rec = record(cells.make(kind, start(n, k, rng), **{**over, **spec.get("params", {})}), F, H)
    out = summary(rec, H, sig, np.repeat(on, round(HOLD / H)))
    if name == "changing":
        cut = np.cumsum([0] + lengths)
        out["adaptation_s"] = [adaptation(rec["y"][round(a / H):], H, b - a)
            for a, b in zip(cut[:-1], cut[1:])]
        W, j = rec["W"], (cut[1:] / SNAP).astype(int)
        out["w_A"], out["w_B"] = W[j, :k].mean(1).tolist(), W[j, k:2 * k].mean(1).tolist()
    if spec.get("trace"):
        out["trace"] = trace(rec, H, sig)
    return out


def shown(y, X):
    """Firing share over the steps with any input on."""
    on = X.max(1) > 0
    return float(y[on].mean()) if on.any() else None


def flashes(pattern, T, amp=1.0, duration=2.0, period=10.0):
    """Repeated 10x10 stimulus pattern (2 s every 10 s by default)."""
    return stimuli.train(pattern, T, H, duration=duration, period=period, amplitude=amp)


def steady(pattern, T, amp=1.0):
    """A 10x10 pattern shown continuously."""
    return stimuli.train(pattern, T, H, duration=T, period=T, amplitude=amp)


def traits(spec):
    """The v3 trait protocols on 10x10 stimuli for one model and seed (noise optional)."""
    rng = np.random.default_rng(spec["seed"])
    n, kind = stimuli.SIDE ** 2, spec["variant"]
    w0 = rng.uniform(0, 0.08, (1, n))  # a half field gives drive about 2
    s, out = round(10 / H), {}
    top, bottom = steady("top", 1)[0] > 0, steady("bottom", 1)[0] > 0

    def go(X):
        """Run a fresh cell on X plus background noise (if the spec asks); activation, cell."""
        c = cells.make(kind, w0, **spec.get("params", {}))
        Xn = X + (noise(rng, n, len(X) * H, H) if spec["noise"] else 0)
        return np.array([c.step(x, H)[1][0] for x in Xn]), c

    # Novelty, habituation, rhythm: top half for 300 s
    y, c = go(steady("top", 300))
    out.update(novelty=y[:s].mean(), habituated=y[-6 * s:].mean(),
        **{f"rhythm_{k}": v for k, v in timing(y[-12 * s:], H).items()})

    # Familiarity: top, bottom, top, 600 s rest, top; first 10 s of each top/bottom block
    blocks = [steady("top", 120), steady("bottom", 120), steady("top", 120),
        np.zeros((60000, n)), steady("top", 60)]
    y, c = go(np.concatenate(blocks))
    starts = np.cumsum([0] + [len(b) for b in blocks])
    first = [y[a:a + s].mean() for a in starts[:-1]]
    out.update(novel_top=first[0], novel_bottom=first[1], return_top=first[2],
        rested_top=first[4])

    # Recovery: flashes 300 s, rest 120 s, flashes 60 s
    X1, X2 = flashes("flash", 300), flashes("flash", 60)
    y, c = go(np.concatenate([X1, np.zeros((12000, n)), X2]))
    out.update(flash_first=shown(y[:1000], X1[:1000]), flash_late=shown(y[24000:30000],
        X1[-6000:]), flash_rested=shown(y[42000:43000], X2[:1000]))

    # Oddball: one 2 s presentation every 10 s, bottom 10% of the time
    rare = rng.random(60) < 0.1
    X = np.concatenate([flashes("bottom" if r else "top", 10) for r in rare])
    y, c = go(X)
    slot = round(10 / H)
    resp = np.array([shown(y[i * slot:(i + 1) * slot], X[i * slot:(i + 1) * slot])
        for i in range(60)])
    late = np.arange(60) >= 30
    out.update(odd_rare=resp[rare & late].mean() if (rare & late).any() else None,
        odd_frequent=resp[~rare & late].mean())

    # Intensity: sustained top half at four amplitudes
    for amp in (0.25, 0.5, 1.0, 2.0):
        y, c = go(steady("top", 300, amp))
        out[f"intensity_{amp:g}"] = y[-6 * s:].mean()

    # Spontaneous: no stimulus (plus noise, if any)
    y, c = go(np.zeros((30000, n)))
    out["spontaneous"] = y.mean()

    # Sparse moving dot and random-pixel noise patterns, 2 s every 10 s for 600 s
    for pattern in ("dot", "noise", "cycle"):
        X = flashes(pattern, 600)
        y, c = go(X)
        out[f"{pattern}_first"], out[f"{pattern}_last"] = shown(y[:6000], X[:6000]), shown(
            y[-6000:], X[-6000:])
        out[f"{pattern}_w_spread"] = c.w[0].std()

    # Learned inhibition: A alone and A + C alternate, 2 s every 5 s, for 600 s
    A, C = np.arange(n) < 20, (np.arange(n) >= 20) & (np.arange(n) < 40)
    one = np.zeros((500, n))
    one[:200] = A
    two = one.copy()
    two[:200, C] = 1
    y, c = go(np.tile(np.concatenate([one, two]), (60, 1)))
    out.update(inhibit_w_A=c.w[0][A].mean(), inhibit_w_C=c.w[0][C].mean(),
        inhibit_drive_C=c.w[0][C].sum(), w_max=np.abs(c.w).max())
    return out


def probe(c, x, seconds=2.0):
    """Response of a copy of c to x: firing share, ties broken by latency."""
    c = deepcopy(c)
    y = np.array([c.step(x, H)[1][0] for _ in range(round(seconds / H))])
    first = np.argmax(y) if y.any() else len(y)
    return y.mean() + 1e-3 * (1 - first / len(y))


def present(c, X, rng, gap=8.0):
    """Show each pattern 2 s, then `gap` s of silence, in random order."""
    blank = np.zeros(X.shape[1])
    for i in rng.permutation(len(X)):
        for x in [X[i]] * 200 + [blank] * round(gap / H):
            c.step(x, H)


def capacity(spec):
    """Familiarity: AUC that new patterns draw more firing than K learned ones after 3
    exposures; optionally after an hour of silence or 50 interfering patterns."""
    rng = np.random.default_rng(spec["seed"])
    n, K = spec["n"], spec["K"]
    k = max(1, round(0.1 * n)) if n > 10 else 3
    X = patterns(rng, K, n, k)
    new = unseen(rng, 50, n, k, X)
    c = cells.make(spec["variant"], np.full((1, n), 2.0 / k))
    for _ in range(3):
        present(c, X, rng)
    if spec.get("after") == "silence":
        for _ in range(360000):
            c.step(np.zeros(n), H)
    elif spec.get("after") == "interference":
        other = unseen(rng, 50, n, k, np.concatenate([X, new]))
        for _ in range(3):
            present(c, other, rng)
    old = [probe(c, x) for x in X[:50]]
    fresh = [probe(c, x) for x in new]
    return dict(k=k, auc=auc(fresh, old), learned=np.mean(old), new=np.mean(fresh),
        w_max=float(np.abs(c.w).max()))


def regime(m):
    """Operating regime of a run from its metrics."""
    if m["diverged"] is not None or m["w_max"] > 100:
        return "divergent"
    if m["rate"] < 0.01:
        return "inhibited" if m["inhibitory"] > 0.5 else "silent"
    if m["rate"] > 0.95:
        return "tonic"
    return "drifting" if m["drift_per_h"] > 0.2 * max(m["w_max"], 1e-9) else "stable"


def sweep(spec):
    """Competitive cell with changed parameters on one protocol: metrics and regime."""
    out = regimes(dict(spec, variant="competitive"))
    return dict(out, regime=regime(out))


def timestep(spec):
    """One step size (or window) on 300 s of persistent signal; final weights for comparison."""
    rng = np.random.default_rng(spec["seed"])
    n, h, k = 100, spec["h"], 25
    F, on, _ = protocol("short", n, rng)
    w = start(n, k, rng)
    sig = np.arange(n) < k
    if spec.get("window"):
        p, s, ys = cells.params("competitive", 1), competitive.State.rest(w), []
        X, K = np.repeat(F, round(HOLD / h), axis=0), spec["window"]
        for j in range(0, len(X), K):
            s, _, a = competitive.window(s, X[j:j + K], h, p)
            ys.append(a[:, 0])
        y, w = np.concatenate(ys), s.w
        return dict(rate=y[len(y) // 2:].mean(), w_signal=w[0, sig].mean(),
            w_background=w[0, ~sig].mean(), w=w[0].tolist())
    c = cells.make(spec["variant"], w)
    rec = record(c, F, h, snap=300.0)
    m = summary(rec, h, sig, np.repeat(on, round(HOLD / h)))
    return dict(rate=m["rate"], onsets_per_min=m["onsets_per_min"], resource=m["resource"],
        w_signal=m["w_signal"], w_background=m["w_background"], w=c.w[0].tolist())


# Cases

def grid(part):
    """Case specs of one part."""
    if part == "regimes":
        names = ("background", "persistent", "intermittent", "changing", "strong")
        cases = [dict(variant=v, protocol=p, n=n, seed=s, trace=(n == 100 and s == 0))
            for v, p, n, s in product(VARIANTS, names, SIZES, SEEDS)]
        return cases + [dict(variant=v, protocol="extended", n=100, seed=0, trace=True)
            for v in VARIANTS]
    if part == "traits":
        return [dict(variant=v, seed=s, noise=z) for v, s, z in product(MODELS, SEEDS,
            (False, True))]
    if part == "capacity":
        Ks = {10: (5, 20, 50), 100: (5, 20, 50, 100), 1000: (5, 20, 50, 100)}
        cases = [dict(variant=v, n=n, K=K, seed=s) for v, n, s in product(MODELS, SIZES, SEEDS)
            for K in Ks[n]]
        return cases + [dict(variant=v, n=100, K=20, seed=s, after=a) for v, s, a in
            product(MODELS, SEEDS, ("silence", "interference"))]
    if part == "sweep":
        base = competitive.Params()
        one = {"eta": (0.001, 0.003, 0.03, 0.1, 0.3, 1.0), "hyst": (0.0, 0.02, 0.2, 0.5),
            "eps": (1e-4, 1e-3, 0.1, 1.0),
            "gamma": (0.025, 0.05, 0.2, 0.5), "rho": (0.0125, 0.025, 0.1, 0.2)}
        sets = [{}] + [{k: v} for k, vs in one.items() for v in vs]
        sets += [dict(eta=e, rho=r) for e, r in product((0.001, 0.01, 0.1, 1.0),
            (0.0125, 0.05, 0.2)) if (e, r) != (base.eta, base.rho)]
        return [dict(params=p, protocol=pr, n=100, seed=0) for p in sets
            for pr in ("background", "persistent", "intermittent", "changing")]
    if part == "timestep":
        hs = (0.125, 0.05, 0.025, 0.01, 0.005, 0.0025, 0.001, 0.0005)  # each divides HOLD
        return [dict(variant=v, h=h, seed=0) for v, h in product(MODELS, hs)] + [
            dict(variant="competitive", h=0.01, window=K, seed=0) for K in (10, 100, 1000)]
    raise ValueError(part)


PARTS = dict(regimes=regimes, traits=traits, capacity=capacity, sweep=sweep, timestep=timestep)


def clean(v):
    """Numpy values to plain JSON (NaN as None)."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(x) for x in v]
    if v is None or isinstance(v, (bool, str)):
        return v
    v = float(v)
    return None if not np.isfinite(v) else round(v, 6)


def case(spec):
    """Run one case; returns the spec with its metrics."""
    torch.set_num_threads(1)
    return clean(dict(spec, **PARTS[spec["part"]](spec)))


def cost(spec):
    """Rough relative run time, to start the slowest cases first."""
    base = 30 if spec.get("variant", "competitive") == "baseline" else 1
    return base * (12 if spec.get("protocol") == "extended" else 1) * spec.get("K", 1)


def main():
    """Run one part (or all) in parallel and save the rows."""
    parts = list(PARTS) if sys.argv[1] == "all" else [sys.argv[1]]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, os.cpu_count() // 2)
    OUT.mkdir(parents=True, exist_ok=True)
    for part in parts:
        specs = sorted((dict(s, part=part) for s in grid(part)), key=lambda s: -cost(s))
        with Pool(workers, initializer=lower_priority) as pool:
            rows = pool.map(case, specs, chunksize=1)
        meta = dict(h=H, hold=HOLD, alpha=ALPHA, snap=SNAP, burst_gap=BURST_GAP,
            params={k: str(cells.params(k, 1)) for k in MODELS})
        (OUT / f"{part}.json").write_text(json.dumps(dict(meta=meta, rows=rows)) + "\n")
        print(f"{part}: {len(rows)} cases")


if __name__ == "__main__":
    main()
