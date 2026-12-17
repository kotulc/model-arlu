"""Integration: do rollouts, keepers, and values assemble from a group of template cells with drawn traits?

At every pixel, M template cells read their neighbourhood (pixels i-1, i, i+1) of the frame and of all
cells' outputs one step ago. Each cell: u = bounded(w . reads), z <- rate z + (1 - rate) u, with drawn
traits: a time constant (log-uniform from 1 to 1 / (1 - TOP) steps) and a role: `next` (learns to
predict the frame at its pixel one step ahead), `td` (learns to predict a random other cell's output
one step ahead), or `keeper` (no learning). With drawn discounts (`far`), a learning cell predicts the
discounted future of its signal instead, by TD: horizons 1 / (1 - discount) log-uniform from 1 to 20. Nothing else is laid out.

Measured by probes that read only the frame now and the group's outputs: one cell per horizon 1..K
per pixel, taught by the delayed truth; and on the ball one TD cell valuing the ball at the right
wall (as scripts/chain.py `drive`). Scored on the unseen tail with all learning off.

Settling: cells read their neighbours' newest outputs PASSES times per step (1: only the step
before), so news can travel further than one pixel per step.

Groups: `none` (probes read the frame only), `reservoir` (cells drawn, none learn), `group` (roles
drawn a third each), `learners` (no keepers), `far` and `far group` (the same with drawn discounts).
Dynamics: `gain` scales cell-to-cell weights; `adapt`: a slow variable following each cell's output
is subtracted from its input (fast excitation, slow adaptation); `inhibit`: the mean activity
around is subtracted (competition).

Sweeps (`sweep`): after each frame the group steps ahead sweep - 1 more times inside the frame, the
mean of its `next` cells standing in for the frame; readers see every sweep (as theta sequences).
Long-range links (`links`): each pixel also reads the frame and cells at that many random far pixels.
Delays (`delays`): each cell also reads the exact frame around its pixel d steps ago, d drawn from
1..delays (as conduction delays); in a sweep, the guesses before stand in.

Feedback (`feedback`: no own targets; `learners+fb`, `far+fb`): every cell also hears its readers'
errors (the probes' and the value's), each with the sign of that reader's weight on it (the
circuits' sign of use), for the step it was read; the probes' mean over horizons.

Usage: python scripts/group.py [PASSES ...] -> results/estimator/group.json
"""
import json
import sys
from copy import deepcopy

import numpy as np

from chain import GAMMA, K, R, SEEDS, STEPS, TOP, near, stream
from runs import ROOT


M, ETA, CHECKS = 8, 0.1, (4000, 16000)  # cells per pixel, learning rate, training steps scored
SLOW = 0.1  # rate of each cell's adaptation
ROLES = {"none": (None, False, False), "reservoir": ((0, 0, 1), False, False),
    "group": ((1, 1, 1), False, False), "learners": ((1, 1, 0), False, False),
    "far": ((1, 1, 0), True, False), "far group": ((1, 1, 1), True, False),
    "feedback": ((0, 0, 1), False, True), "learners+fb": ((1, 1, 0), False, True),
    "far+fb": ((1, 1, 0), True, True)}
# odds of the roles next, td, keeper; whether discounts are drawn; whether cells hear their readers
KINDS = list(ROLES)  # run by main


class Group:
    """M template cells at every pixel, for all seeds at once."""

    def __init__(self, n, odds, rng, passes=1, far=False, gain=1.0, adapt=0.0, inhibit=0.0, sweep=1,
            links=0, delays=0):
        self.O, self.M = n, (M if odds else 0)
        D = (3 + links) * (1 + self.M) + 3 * delays
        self.passes, self.adapt, self.inhibit, self.sweep, self.links = passes, adapt, inhibit, sweep, links
        self.delays = delays
        self.reach = (np.arange(n)[:, None] + rng.integers(2, n - 1, (SEEDS, n, links))) % n  # far pixels
        self.w = rng.standard_normal((SEEDS, n, self.M, D)) * 0.5 / np.sqrt(D)
        self.w[..., 3:] *= gain  # cell to cell
        self.b = np.zeros((SEEDS, n, self.M))
        self.rate = 1 - (1 - TOP) ** rng.random((SEEDS, n, self.M))
        p = np.array(odds or (0, 0, 1), float)
        self.role = rng.choice(3, (SEEDS, n, self.M), p=p / p.sum())  # 0 next, 1 td, 2 keeper
        self.gamma = 1 - (1 - TOP) ** rng.random(self.rate.shape) if far else np.zeros(self.rate.shape)
        lag = rng.integers(0, max(delays, 1), (SEEDS, n, self.M))  # each cell's drawn delay - 1
        cols = (np.arange(D) - (D - 3 * delays)) // 3  # delay - 1 of each column, below 0 if none
        self.keep = ((cols < 0) | (cols == lag[..., None])).astype(float)  # reads of its delay only
        self.w *= self.keep
        self.aim = (np.arange(self.M) + rng.integers(1, max(self.M, 2), (SEEDS, n, self.M))) % max(self.M, 1)
        self.rest()

    def rest(self):
        """No activity yet."""
        self.z, self.last = np.zeros((SEEDS, self.O, self.M)), None
        self.a = np.zeros_like(self.z)  # slow adaptation of every cell
        self.out = np.zeros((SEEDS, self.O, self.M * self.sweep))  # what readers see
        self.hist = [np.zeros((SEEDS, self.O))] * self.delays  # exact frames before, newest first

    def reads(self, x, z, hist):
        """Reads (seeds, pixels, D): frame x and outputs z around each pixel, then at its far pixels,
        then the frames before, hist, around it."""
        r = [near(x)] + [near(z[..., m]) for m in range(self.M)]
        if self.links:
            idx = self.reach.reshape(SEEDS, -1)
            r.append(np.take_along_axis(x, idx, 1).reshape(SEEDS, self.O, self.links))
            r.append(np.take_along_axis(z, idx[..., None], 1).reshape(SEEDS, self.O, -1))
        r += [near(h) for h in hist]
        return np.concatenate(r, 2)

    def update(self, r, z, z0):
        """Outputs from reads r, activity z around, and outputs z0 before."""
        v = self.b + np.einsum("sopd,sod->sop", self.w, r) - self.adapt * self.a
        v -= self.inhibit * near(z.mean(2)).mean(2)[..., None]  # activity around, all cells
        return self.rate * z0 + (1 - self.rate) * R * np.tanh(v / R)

    def step(self, x):
        """Outputs (seeds, pixels, M) after frame x; learning for the step before, if `learn`."""
        z = self.z
        for _ in range(self.passes):  # settle: read the newest outputs around
            r = self.reads(x, z, self.hist)
            z = self.update(r, z, self.z)
        self.a += SLOW * (z - self.a)
        before, self.last, self.z = self.last, (r, z), z
        hist, self.hist = self.hist, ([x] + self.hist)[:self.delays]
        outs, s, hist = [z], z, self.hist
        for _ in range(1, self.sweep):  # sweep ahead: own next-frame guesses stand in for the frame
            nexts = self.role == 0
            guess = (s * nexts).sum(2) / np.maximum(nexts.sum(2), 1)
            s, hist = self.update(self.reads(guess, s, hist), s, s), ([guess] + hist)[:self.delays]
            outs.append(s)
        self.out = np.concatenate(outs, 2)
        return before

    def hear(self, state, fb):
        """Cells correct their outputs at an earlier step, (reads, outputs) `state`, by their readers'
        errors fb (seeds, pixels, M)."""
        r, _ = state
        step = ETA * (1 - self.rate) * fb / (1 + (r * r).sum(2))[..., None]
        self.w += step[..., None] * r[:, :, None, :] * self.keep
        self.b += step

    def learn(self, x, before):
        """Cells that learn correct their outputs of the step before toward the frame now (`next`) or
        another cell's output now (`td`)."""
        if before is None or not self.M:
            return
        r, z = before
        aim = np.take_along_axis(self.z, self.aim, 2)
        target = np.where(self.role == 0, x[..., None], aim)
        target = (1 - self.gamma) * target + self.gamma * self.z  # a discounted future of it
        step = ETA * (1 - self.rate) * (target - z) * (self.role < 2) / (1 + (r * r).sum(2))[..., None]
        self.w += step[..., None] * r[:, :, None, :] * self.keep
        self.b += step


class Probes:
    """One readout cell per horizon and pixel, reading the frame and the group's outputs locally."""

    def __init__(self, n, cells):
        self.D = 3 * (1 + cells)
        self.w, self.b = np.zeros((K, SEEDS, n, self.D)), np.zeros((K, SEEDS, n))

    def reads(self, x, z):
        """Reads (seeds, pixels, D)."""
        return np.concatenate([near(x)] + [near(z[..., m]) for m in range(z.shape[2])], 2)

    def say(self, q):
        """Predictions (K, seeds, pixels)."""
        return R * np.tanh((self.b + (self.w * q).sum(-1)) / R)

    def learn(self, j, q, y, target):
        """Horizon j's cells correct what they said from reads q toward the truth; their errors."""
        e = target - y
        step = ETA * e / (1 + (q * q).sum(2))
        self.w[j] += step[..., None] * q
        self.b[j] += step
        return e

    def feedback(self, j, e, M):
        """Errors e of horizon j's cells, passed to the group cells they read with the sign of
        their weight on each: (seeds, pixels, M)."""
        out, O = np.zeros(e.shape + (M,)), e.shape[1]
        for m in range(M):
            for o in range(3):  # reader q sees the cell at pixel q + o - 1
                ask = np.roll(e * np.sign(self.w[j][..., 3 * (1 + m) + o]), o - 1, axis=1)
                inside = (np.arange(O) - (o - 1) >= 0) & (np.arange(O) - (o - 1) < O)
                out[..., m] += ask * inside
        return out


def run(world, kind, passes=1, seed=0, probe=None, **dynamics):
    """Train a group and its probes on one world; R² per horizon (and of the value on the ball)."""
    rng = np.random.default_rng(seed)
    clean, X = stream(world, rng)
    n = X.shape[2]
    odds, far, hear = ROLES[kind]
    states = []  # the group's (reads, outputs), newest first
    group, past, out = Group(n, odds, rng, passes, far, **dynamics), [], {}
    probes, C = Probes(n, group.out.shape[2]), group.out.shape[2]  # readers see every sweep
    event = (1 - GAMMA) * (clean[..., -1] > 0)
    v = dict(w=np.zeros((SEEDS, n * (1 + C))), b=np.zeros(SEEDS), last=None)

    def value(x, z, test=False):
        r = np.concatenate([x] + [z[..., m] for m in range(C)], 1)
        return r, R * np.tanh((v["b"] + (v["w"] * r).sum(1)) / R)

    def score():
        g, Y, V = deepcopy(group), [], []
        g.rest()
        for t in range(STEPS, len(X)):
            g.step(X[t])
            q = probes.reads(X[t], g.out)
            Y.append(probes.say(q))
            V.append(value(X[t], g.out)[1])
        Y, out_t = np.array(Y), []
        for j in range(K):
            pred, truth = Y[K:len(Y) - K, j], clean[STEPS + K + 1 + j:len(X) - K + 1 + j]
            out_t.append((1 - ((pred - truth) ** 2).mean((0, 2)) / truth.var(0).mean(1)).tolist())
        G, true = np.zeros(SEEDS), []
        for t in range(len(X) - 1, STEPS - 1, -1):
            true.append(G.copy())
            G = event[t] + GAMMA * G
        V, true = np.array(V)[K:-50], np.array(true[::-1])[K:-50]
        return out_t, (1 - ((V - true) ** 2).mean(0) / true.var(0)).tolist()  # per seed

    for t in range(STEPS):
        group.learn(X[t], group.step(X[t]))
        states = [group.last] + states[:K]
        q = probes.reads(X[t], group.out)
        past = [(q, probes.say(q))] + past[:K]
        for j in range(K):  # said j + 1 steps ago, toward the frame now
            if len(past) > j + 1:
                e = probes.learn(j, past[j + 1][0], past[j + 1][1][j], X[t])
                if hear:
                    group.hear(states[j + 1], probes.feedback(j, e, group.M) / K)
        r, now = value(X[t], group.out)
        if v["last"] is not None:  # TD: the value a step ago toward the event now plus what follows
            r0, v0 = v["last"]
            delta = event[t] + GAMMA * now - v0
            if hear:  # the value's error, with the sign of its weight on each cell
                signs = np.sign(v["w"][:, n:].reshape(SEEDS, group.M, n)).transpose(0, 2, 1)
                group.hear(states[1], delta[:, None, None] * signs)
            step = ETA * delta / (1 + (r0 * r0).sum(1))
            v["w"] += step[:, None] * r0
            v["b"] += step
        v["last"] = (r, now)
        if t + 1 in CHECKS:
            out[t + 1] = score()
    if probe:  # measures of the trained group's dynamics
        out["probe"] = probe(group, X[STEPS:], clean[STEPS:])
    return out


def main():
    """Every kind of group on both worlds."""
    rows = []
    for world, passes, kind in [(w, p, k) for p in map(int, sys.argv[1:] or [1])
            for w in ("waves", "ball") for k in KINDS]:
        out = run(world, kind, passes)
        if True:
            rows.append(dict(world=world, kind=kind, passes=passes, r2={t: o[0] for t, o in out.items()},
                value={t: o[1] for t, o in out.items()}))
            print(f"{world:6} {kind:9} passes {passes} |", " | ".join(f"{t:5}: " + " ".join(f"{np.mean(v):5.2f}" for v in
                (o[0][0], o[0][2], o[0][5])) + (f"  value {np.mean(o[1]):5.2f}" if world == "ball" else "")
                for t, o in out.items()), flush=True)
    (ROOT / "results" / "estimator" / "group.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main()
