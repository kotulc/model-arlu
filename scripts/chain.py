"""Cells along time: how a series of cells best predicts a signal up to K steps ahead.

Cell j (1..K) predicts the frame j steps ahead; on the ball, one such cell per pixel.
Along the series, S_0 is the frame now, S_-1 the frame before (or a keeper's trace of the past), and
S_j cell j's prediction.
- target: `truth` (the frame j steps later, once it arrives) or `td` (cell j-1's prediction one
  step later; for cell 1 the next frame): temporal-difference learning along the series.
- reads, any of: `x` the frame now, `x1` S_-1, `z1` S_(j-1), `z2` S_(j-2) (with z1: two frames of
  the series to predict the third), `last` what cell 1 expected of the present, one step ago.
- scope: `global` (every pixel) or `local` (pixels i-1, i, i+1; 0 beyond the edge, a wall).
- share: one weight set for every horizon (`horizons`), every pixel (`pixels`), or both: one
  local rule applied again and again. `first`: only cell 1 learns, from real frames.
- keep: S_-1 is a leaky trace of the frames before, k <- keep k + (1 - keep) x: 0 is the frame
  before; "drawn" draws a rate per pixel from 0 to 0.9. `bank` adds traces at more rates, read
  together (`bank` read): time cells with a spread of time scales.
- pool: how pixels sharing one rule combine their steps: `mean`, `sum`, or `surprise` (each
  weighted by its error over its usual error, so a rare ball is not averaged away; cell.md).
- differ: how the bank's keepers get their rates: `fixed` (as given), `drawn` (time constants log-uniform, rates up to 0.95), `select`
  (the least used keeper draws anew every SELECT steps), `adapt` (drawn, then moved by its readers'
  error x their weight on it x its trace's sensitivity to its rate: a local three-factor rule),
  `same` (all 0.5 plus a little noise, then adapt), `strata` (keeper m drawn within the m-th of
  equal log bands of time constants), `critical` (as `same`, but only for the first CRITICAL
  steps): one prototype cell, differentiated.
- hidden: cells per rule that the output reads too; they hear its error with the sign of its weight
  on them (the circuits' rule), so one rule can be nonlinear.
A cell is one bounded weighted sum, normalized LMS without the slope (docs/models/cell.md).
Scored on the stream's unseen tail with learning off: R² per horizon, at several points in training.

Worlds: `waves` (two sine waves, one input), `ball` (a ball on W pixels that bounces and turns at
random in TURN of steps). Inputs carry noise SIGMA; scores are against the clean frames.

Usage: python scripts/chain.py [STUDY] -> results/estimator/chain-<STUDY>.json
- direct: truth or td, with or without x1 and z1 (global), both worlds.
- local: does motion pass along the series between neighbours?
- trajectory: can the cells supply the frame before themselves, from their expectation?
- shared: the local rollout with one rule for every horizon and pixel.
- keeper: the rollout with a leaky trace of the past instead of the frame before.
- drive: one TD cell values a sparse event (the ball at the right wall), reading frames or rollouts.
- bank: the rollout with a bank of traces at several rates.
- deep: one rule for every horizon and pixel, with hidden cells.
- value: the shared rollout feeding the value cell; eligibility traces TD(lambda) for the value.
- pool: one rule for every horizon and pixel, its pixels' steps pooled three ways.
- prototype: keepers of one kind whose rates are drawn, selected by use, or adapted by local signals.
"""
import json
import sys
from copy import deepcopy
from itertools import product

import numpy as np

from runs import ROOT, SIGMA


K, STEPS, TEST, SEEDS = 6, 16000, 2000, 20  # horizons, training steps, test steps, seeds
ETA, R, W, TURN = 0.1, 1.1, 12, 0.05  # learning rate, bound, pixels, chance of a random turn
GAMMA = 0.9  # discount of the sparse drive
CHECKS = (1000, 4000, 16000)  # training steps at which the cells are scored
BORED = 0.01  # rate at which an error becomes usual
TUNE, SELECT, TOP = 0.01, 500, 0.95  # rate at which keepers adapt; steps between selections; top rate
CRITICAL = 2000  # steps during which `critical` keepers adapt, then keep their rates
ROLL = dict(reads=("z1", "z2"), scope="local")  # the local rollout
STUDIES = {
    "direct": [dict(world=w, target=t, reads=r) for w, t, r in product(("waves", "ball"),
        ("truth", "td"), (("x",), ("x", "z1"), ("x", "x1"), ("x", "x1", "z1")))],
    "local": [dict(world="ball", target=t, reads=r, scope=s) for t, (r, s) in product(("truth", "td"),
        ((("x", "x1"), "global"), (("x", "x1"), "local"), (("x", "x1", "z1"), "local"),
        (("z1", "z2"), "local")))],
    "trajectory": [dict(world=w, target=t, reads=r, scope=s) for w, t, (r, s) in product(
        ("waves", "ball"), ("truth", "td"), ((("x",), "global"), (("x", "last"), "global"),
        (("x", "last"), "local"), (("x", "x1"), "global")))],
    "shared": [dict(world="ball", target="truth", share=s, first=f, **ROLL) for s, f in (
        ((), False), (("horizons",), False), (("horizons",), True), (("pixels",), False),
        (("horizons", "pixels"), True))],
    "keeper": [dict(world=w, target="truth", keep=k, reads=("z1", "z2"),
        scope="local" if w == "ball" else "global") for w, k in product(("waves", "ball"),
        (0.0, 0.5, 0.8, "drawn"))],
    "drive": [dict(world="ball", value=v) for v in (("x", "x1"), ("x", "x1", "roll"), ("x", "roll"))],
    "bank": [dict(world=w, target="truth", keep=k, bank=b, reads=r, scope="local" if w == "ball"
        else "global") for w, (k, b, r) in product(("waves", "ball"), ((0.0, (), ("z1", "z2")),
        (0.5, (), ("z1", "z2")), (0.0, (0.5, 0.8, 0.95), ("z1", "z2", "bank"))))],
    "deep": [dict(world="ball", target="truth", share=s, first=True, hidden=h, **ROLL) for s, h in (
        (("horizons",), 0), (("horizons",), 2), (("horizons", "pixels"), 0),
        (("horizons", "pixels"), 2), (("horizons", "pixels"), 4))],
    "pool": [dict(world="ball", target="truth", share=("horizons", "pixels"), first=True, hidden=h,
        pool=p, **ROLL) for h, p in product((0, 2), ("mean", "sum", "surprise"))],
    "prototype": [dict(world=w, target="truth", bank=(0.5, 0.8, 0.95), differ=d, reads=("z1", "z2", "bank"),
        scope="local" if w == "ball" else "global") for w, d in product(("waves", "ball"),
        ("fixed", "drawn", "select", "adapt", "same", "strata", "critical"))],
    "value": [dict(world="ball", value=("x", "roll"), roll=r, lam=l) for r, l in product(
        ("own", "shared"), (0.0, 0.5, 0.8))]}


def waves(rng, steps):
    """Clean frames (steps, seeds, 1): two sine waves with random rates and phases per seed."""
    rate, phase = rng.uniform(0.1, 0.6, (2, SEEDS)), rng.uniform(0, 2 * np.pi, (2, SEEDS))
    t = np.arange(steps)[:, None]
    return (0.5 * np.sin(rate[0] * t + phase[0]) + 0.4 * np.sin(rate[1] * t + phase[1]))[..., None]


def ball(rng, steps):
    """Clean frames (steps, seeds, W): -1 everywhere, +1 where the ball is."""
    p, v, out = rng.integers(0, W, SEEDS), rng.choice([-1, 1], SEEDS), -np.ones((steps, SEEDS, W))
    for t in range(steps):
        out[t, np.arange(SEEDS), p] = 1.0
        v = np.where(rng.random(SEEDS) < TURN, -v, v)
        p = p + v
        v = np.where(p < 0, 1, np.where(p > W - 1, -1, v))
        p = np.clip(p, 0, W - 1)
    return out


def near(v):
    """Each pixel's neighbourhood (seeds, pixels, 3) of maps v (seeds, pixels); 0 beyond the edge."""
    pad = np.pad(v, ((0, 0), (1, 1)))
    return np.stack([pad[:, :-2], pad[:, 1:-1], pad[:, 2:]], 2)


class Chain:
    """K cells, one per horizon and output, each one bounded weighted sum, for all seeds at once."""

    def __init__(self, n, reads, scope, rng, share=(), first=False, keep=0.0, bank=(), hidden=0,
            pool="mean", differ="fixed"):
        self.reads, self.local, self.O, self.first, self.pool = reads, scope == "local", n, first, pool
        self.H, self.differ, self.rng = hidden, differ, rng
        self.rates = np.broadcast_to(np.array(bank, float)[:, None, None], (len(bank), SEEDS, n)).copy()
        if differ in ("drawn", "select", "adapt"):
            self.rates = self.draw(self.rates.shape)
        elif differ == "strata":  # keeper m: a time constant drawn within the m-th log band
            m = np.arange(len(bank))[:, None, None]
            self.rates = 1 - (1 - TOP) ** ((m + rng.random(self.rates.shape)) / len(bank))
        elif differ in ("same", "critical"):
            self.rates = 0.5 + 0.01 * rng.standard_normal(self.rates.shape)
        self.at = sum(1 for k in reads[:reads.index("bank")]) if "bank" in reads else 0  # maps before
        self.D = sum(len(bank) if k == "bank" else 1 for k in reads) * (3 if self.local else n)
        shape = (1 if "horizons" in share else K, SEEDS, 1 if "pixels" in share else n)
        self.w = rng.standard_normal(shape + (self.D + hidden,)) * 0.1 / np.sqrt(self.D)
        self.b = np.zeros(shape)
        self.wh = rng.standard_normal(shape + (hidden, self.D)) * 0.5 / np.sqrt(self.D)
        self.bh = np.zeros(shape + (hidden,))
        self.usual = np.ones((shape[0], SEEDS, n))  # usual squared error of every cell
        self.keep = rng.uniform(0, 0.9, (SEEDS, n)) if keep == "drawn" else keep
        self.rest()

    def rest(self):
        """An empty memory: no trace of the past, no expectation from a step before."""
        self.expected, self.trace = np.zeros((SEEDS, self.O)), np.zeros((SEEDS, self.O))
        self.banked = np.zeros((len(self.rates), SEEDS, self.O))
        self.sense, self.sensed = np.zeros_like(self.banked), [np.zeros_like(self.banked)] * (K + 1)
        self.errors = {}

    def gather(self, maps):
        """Reads (seeds, outputs, D) from maps (seeds, outputs), whole or by neighbourhood."""
        if self.local:
            return np.concatenate([near(m) for m in maps], 2)
        whole = np.concatenate(maps, 1)
        return np.broadcast_to(whole[:, None], (SEEDS, self.O, len(whole[0])))

    def forward(self, x):
        """Reads (K, seeds, outputs, D) and predictions (K, seeds, outputs) for frame x."""
        r, z = np.zeros((K, SEEDS, self.O, self.D + self.H)), np.zeros((K, SEEDS, self.O))
        series = {0: x, -1: self.trace}
        for j in range(K):
            pick = dict(x=[x], x1=[self.trace], z1=[series[j]], z2=[series[j - 1]],
                last=[self.expected], bank=list(self.banked))
            r[j, ..., :self.D] = self.gather([m for k in self.reads for m in pick[k]])
            k = j if len(self.w) == K else 0
            if self.H:  # hidden cells of the rule, read by its output
                v = self.bh[k] + (self.wh[k] * r[j, ..., None, :self.D]).sum(-1)
                r[j, ..., self.D:] = R * np.tanh(v / R)
            z[j] = R * np.tanh((self.b[k] + (self.w[k] * r[j]).sum(-1)) / R)
            series[j + 1] = z[j]
        self.expected = z[0]
        self.trace = self.keep * self.trace + (1 - self.keep) * x
        self.sensed = [self.sense] + self.sensed[:K]  # how the traces just read move with their rates
        self.sense = self.banked - x + self.rates * self.sense
        self.banked = self.rates * self.banked + (1 - self.rates) * x
        return r, z

    def feedback(self, j, e):
        """What cell j's readers, with errors e (seeds, pixels), ask of each keeper: error x weight,
        summed over the readers that see it: (keepers, seeds, pixels)."""
        out = np.zeros_like(self.banked)
        for m in range(len(self.rates)):
            if not self.local:
                cols = slice((self.at + m) * self.O, (self.at + m + 1) * self.O)
                out[m] = (e[..., None] * self.w[j][..., cols]).sum(1)  # reader q, keeper p
                continue
            for o in range(3):  # reader q sees keeper q + o - 1
                ask = e * self.w[j][..., (self.at + m) * 3 + o]
                out[m] += np.roll(ask, o - 1, axis=1) * (np.arange(self.O) - (o - 1) >= 0) \
                    * (np.arange(self.O) - (o - 1) < self.O)
        return out

    def draw(self, shape):
        """Rates of new keepers: time constants 1 / (1 - rate) log-uniform from 1 to 1 / (1 - TOP)."""
        return 1 - (1 - TOP) ** self.rng.random(shape)

    def tune(self, t):
        """Keepers change their rates by local signals, or by use (`select`)."""
        if self.differ in ("adapt", "same") or (self.differ == "critical" and t <= CRITICAL):
            # error x weight x sensitivity, from every reader
            ask = sum(self.feedback(j, e) * self.sensed[j + 1] for j, e in self.errors.items())
            self.rates = np.clip(self.rates + TUNE * ask, 0, TOP)
        elif self.differ == "select" and t % SELECT == 0:
            use = sum(np.abs(self.feedback(j, np.ones((SEEDS, self.O)))) for j in range(len(self.w)))
            least = use.argmin(0)
            weak = use.min(0) < 0.5 * use.mean(0)
            fresh = self.draw(least.shape)
            for m in range(len(self.rates)):
                self.rates[m] = np.where(weak & (least == m), fresh, self.rates[m])

    def learn(self, j, r, z, target):
        """Cell j moves its prediction z, made from reads r, toward the target (normalized LMS); a
        weight set shared by pixels moves by their mean step."""
        if self.first and j:
            return
        k, e = j if len(self.w) == K else 0, target - z
        self.errors[j] = e
        step = ETA * e / (1 + (r * r).sum(2))
        updates = [(self.w, step[..., None] * r), (self.b, step)]
        if self.H:  # hidden cells: the output's error, with the sign of its weight on each
            read, h = r[..., :self.D], r[..., self.D:]
            eh = e[..., None] * np.sign(self.w[k][..., self.D:]) * (1 - (h / R) ** 2)
            step_h = ETA * eh / (1 + (read * read).sum(2))[..., None]
            updates += [(self.wh, step_h[..., None] * read[..., None, :]), (self.bh, step_h)]
        if self.w.shape[2] == 1:  # one rule for every pixel: pool their steps
            g = np.ones_like(e) if self.pool != "surprise" else e * e / (self.usual[k] + 1e-6)
            self.usual[k] += BORED * (e * e - self.usual[k])
            mass = dict(mean=self.O, sum=1.0).get(self.pool, np.maximum(g.sum(1), 1.0))
            mass = np.broadcast_to(mass, (SEEDS,))
            updates = [(wt, (np.expand_dims(g, tuple(range(2, d.ndim))) * d).sum(1, keepdims=True)
                / np.expand_dims(mass, tuple(range(1, d.ndim)))) for wt, d in updates]
        for weights, d in updates:
            weights[k] += d


def score(chain, X, clean):
    """R² per horizon and seed on frames X with learning off, against the clean frames."""
    chain = deepcopy(chain)
    chain.rest()
    Z = np.stack([chain.forward(X[t])[1] for t in range(len(X) - K)])[K:]
    out = []
    for j in range(K):
        truth = clean[K + 1 + j:len(X) - K + 1 + j]
        err, spread = ((Z[:, j] - truth) ** 2).mean((0, 2)), truth.var(0).mean(1)
        out.append((1 - err / spread).tolist())  # per seed
    return out


def stream(world, rng):
    """Clean frames and noisy inputs of one world, long enough for training and testing."""
    clean = dict(waves=waves, ball=ball)[world](rng, STEPS + TEST + K)
    return clean, clean + SIGMA * rng.standard_normal(clean.shape)


def teach(chain, past, X, t, target):
    """Every cell learns, at step t, from the truth or from the cell before (td)."""
    for j in range(K):
        if target == "td" and len(past) > 1:  # said one step ago, toward what the cell before says now
            chain.learn(j, past[1][0][j], past[1][1][j], X[t] if j == 0 else past[0][1][j - 1])
        elif target == "truth" and len(past) > j + 1:  # said j + 1 steps ago, toward the frame now
            chain.learn(j, past[j + 1][0][j], past[j + 1][1][j], X[t])


def run(world, target="truth", reads=("x",), scope="global", share=(), first=False, keep=0.0,
        bank=(), hidden=0, pool="mean", differ="fixed", seed=0):
    """Train one variant on one world for all seeds; R² per horizon at every check."""
    rng = np.random.default_rng(seed)
    clean, X = stream(world, rng)
    chain, past, out = Chain(X.shape[2], reads, scope, rng, share, first, keep, bank, hidden,
        pool, differ), [], {}
    for t in range(STEPS):
        past = [chain.forward(X[t])] + past[:K]  # reads and predictions, newest first
        teach(chain, past, X, t, target)
        if len(past) > 1:
            chain.tune(t + 1)
        if t + 1 in CHECKS:
            out[t + 1] = score(chain, X[STEPS:], clean[STEPS:])
    if len(chain.rates):  # the keepers' rates, sorted per place, averaged
        out["rates"] = np.sort(chain.rates, 0).mean((1, 2)).round(2).tolist()
    return out


def drive(world, value, roll="own", lam=0.0, seed=0):
    """One TD cell values the ball reaching the right wall, discounted by GAMMA (scaled to 0..1),
    reading the frames (`x`, `x1`) and the local rollout's predictions (`roll`); the rollout learns
    alongside from the truth, with its own weights per horizon or one rule for all (`shared`). With
    `lam`, eligibility traces: TD(lambda). R² against the true discounted future on the unseen tail."""
    rng = np.random.default_rng(seed)
    clean, X = stream(world, rng)
    event = (1 - GAMMA) * (clean[..., -1] > 0)  # (steps, seeds)
    shared = dict(share=("horizons",), first=True) if roll == "shared" else {}
    roll, past, out = Chain(X.shape[2], rng=rng, **ROLL, **shared), [], {}
    D = W * sum(K if k == "roll" else 1 for k in value)
    v_w, v_b = np.zeros((SEEDS, D)), np.zeros(SEEDS)

    def reads(x, before, z):
        parts = dict(x=[x], x1=[before], roll=list(z))
        return np.concatenate([p for k in value for p in parts[k]], 1)

    def say(r):
        return R * np.tanh((v_b + (v_w * r).sum(1)) / R)

    def test():
        twin, V, before = deepcopy(roll), [], np.zeros((SEEDS, W))
        twin.rest()
        for t in range(STEPS, len(X)):
            V.append(say(reads(X[t], before, twin.forward(X[t])[1])))
            before = X[t]
        G, true = np.zeros(SEEDS), []
        for t in range(len(X) - 1, STEPS - 1, -1):  # the true discounted future, from the end back
            true.append(G.copy())
            G = event[t] + GAMMA * G
        V, true = np.array(V)[K:-50], np.array(true[::-1])[K:-50]
        return (1 - ((V - true) ** 2).mean(0) / true.var(0)).tolist()  # per seed

    r_last, v_last, trace, trace_b = None, None, np.zeros((SEEDS, D)), np.zeros(SEEDS)
    for t in range(STEPS):
        before_now = roll.trace.copy()
        past = [roll.forward(X[t])] + past[:K]
        teach(roll, past, X, t, "truth")
        r = reads(X[t], before_now, past[0][1])
        v = say(r)
        if r_last is not None:  # what was said one step ago, toward the event now plus what follows
            trace = GAMMA * lam * trace + r_last  # which reads led here, fading
            trace_b = GAMMA * lam * trace_b + 1
            step = ETA * (event[t] + GAMMA * v - v_last) / (1 + (r_last * r_last).sum(1))
            v_w += step[:, None] * trace
            v_b += step * trace_b
        r_last, v_last = r, say(r)
        if t + 1 in CHECKS:
            out[t + 1] = test()
    return out


def main():
    """Every variant of a study; R² at horizons 1, 3, 6 (or of the value) at each check."""
    study = sys.argv[1] if len(sys.argv) > 1 else "direct"
    rows = []
    for case in STUDIES[study]:
        out = drive(**case) if study in ("drive", "value") else run(**case)
        rows.append(case | dict(r2=out))
        name = " ".join(f"{k}={'+'.join(map(str, v)) if isinstance(v, tuple) else v}" for k, v in case.items())
        print(f"{name:58} |", " | ".join(f"{t:5}: " + " ".join(f"{np.mean(v):5.2f}" for v in
            ([r] if study in ("drive", "value") else (r[0], r[2], r[5]))) for t, r in out.items()
            if t != "rates"), "| rates", out.get("rates", ""), flush=True)
    (ROOT / "results" / "estimator" / f"chain-{study}.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main()
