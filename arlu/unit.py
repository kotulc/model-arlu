"""One base unit for every scale: a fixed budget of units that wire themselves into a network.

- Estimate: a unit is a bounded weighted sum of what it reads: the world's inputs and all units'
  outputs as they are now (after settling), and as they were `delay` steps ago.
- Target from readers: a unit the world reads (an answer) learns from the truth; every unit asks its
  sources for the change it needs, shared by weight: error x weight / (sum of its weights² on
  units). Were every wish met, the error would be gone. A target never lies beyond what a unit can
  say. A wish reaches a source one step later, for the step at which it was read.
- Tolerance: an answer's error below an eighth of its truth's typical jump (its change in a step)
  counts as none, so a unit that is right stops learning.
- Recruit when stuck: every RENEW steps, the wrong unit with the largest error that no longer falls
  takes the least used unit as a new input; that unit is drawn anew.
- Budget: the number of units is fixed; nothing else decides the network's shape.
"""
import numpy as np


FAR, PASSES, R = 6, 4, 1.1  # longest delay, settling passes, bound of the outputs
ETA, READ, SCALE = 0.5, 0.5, 0.5  # learning rate, chance to read a source, spread of first weights
QUICK, SLOW, USE = 0.01, 0.002, 0.005  # rates: recent error, longer error, use
RENEW, YOUNG, STUCK, GOOD = 250, 1000, 0.8, 0.0625  # steps; recent / longer error; solved error
H = 32  # steps of history kept for late wishes
TOL, JUMP = 0.125, 0.001  # share of the truth's typical jump that counts as no error; its rate


class Units:
    """`size` units, the first `answers` of them read by the world, on `n` inputs."""

    def __init__(self, n, answers, size, seed):
        self.rng = np.random.default_rng(seed)
        self.n, self.Q, self.N, self.M = n, answers, size, n + size  # M: sources at one moment
        self.w, self.mask = np.zeros((size, 2 * self.M)), np.zeros((size, 2 * self.M), bool)
        self.b, self.delay, self.born = np.zeros(size), np.ones(size, int), np.full(size, YOUNG)
        self.quick, self.slow, self.use = np.zeros(size), np.zeros(size), np.zeros(size)
        self.truth, self.jump = None, np.full(answers, 2.0)  # the last truths; their typical jump
        self.rest()
        for j in range(size):
            self.draw(j)

    def rest(self):
        """An empty memory: no history, no wishes on the way."""
        self.t, self.due = 0, {}
        self.X, self.Z = np.zeros((H, self.n)), np.zeros((H, self.N))

    def draw(self, j):
        """Unit j starts anew: random reads, weights, and delay (1 with chance 1/2, 2 with 1/4, ...)."""
        self.mask[j] = self.rng.random(2 * self.M) < READ
        self.mask[j, self.n + j] = False  # not itself now
        k = max(self.mask[j].sum(), 1)
        self.w[j] = self.rng.standard_normal(2 * self.M) * SCALE / np.sqrt(k) * self.mask[j]
        self.b[j], self.born[j], self.use[j], self.quick[j], self.slow[j] = 0.0, 0, 0.0, 0.0, 0.0
        self.delay[j] = min(self.rng.geometric(0.5), FAR)

    def reads(self, tau):
        """What every unit read at step tau: (units, 2 M)."""
        h, past = tau % H, (tau - self.delay) % H
        now = np.broadcast_to(np.concatenate([self.X[h], self.Z[h]]), (self.N, self.M))
        return np.concatenate([now, self.X[past], self.Z[past]], 1)

    def step(self, x):
        """Answers to input x after settling."""
        self.t += 1
        h, past = self.t % H, (self.t - self.delay) % H
        self.X[h], self.Z[h] = x, 0.0
        fixed = self.b + (self.w[:, self.M:] * np.concatenate([self.X[past], self.Z[past]], 1)).sum(1)
        for _ in range(PASSES):
            v = fixed + self.w[:, :self.M] @ np.concatenate([x, self.Z[h]])
            self.Z[h] = R * np.tanh(v / R)
        return self.Z[h, :self.Q]

    def correct(self, truth):
        """The answers learn from the truth now, every unit from the wishes sent to it last step."""
        self.follow(truth)
        e = truth - self.Z[self.t % H, :self.Q]
        due, self.due = self.due, {}
        due.setdefault(self.t, np.zeros(self.N))[:self.Q] += e * (np.abs(e) >= TOL * self.jump)
        error = np.zeros(self.N)
        for tau, g in due.items():
            if self.t - tau < H - FAR and tau > 0:
                self.learn(tau, g)
                error += g * g
        self.quick += QUICK * (error - self.quick)
        self.slow += SLOW * (error - self.slow)
        reliance = np.abs(self.w[:, self.n:self.M]).sum(0) + np.abs(self.w[:, self.M + self.n:]).sum(0)
        self.use += USE * (reliance * np.abs(self.Z[self.t % H]) - self.use)
        self.born += 1
        if self.t % RENEW == 0:
            self.recruit()

    def follow(self, truth):
        """Follow the typical jump of each truth: its change in a step, where it changes."""
        if self.truth is not None:
            jump = np.abs(truth - self.truth)
            self.jump += JUMP * (jump > 0) * (jump - self.jump)
        self.truth = np.array(truth, float)

    def learn(self, tau, g):
        """Units correct what they did at step tau by errors g, and wish their sources changed."""
        full, z = self.reads(tau), self.Z[tau % H]
        g = np.clip(z + g, -R, R) - z  # no target beyond what a unit can say
        pre = g * (1 - (z / R) ** 2)
        units = np.r_[self.n:self.M, self.M + self.n:2 * self.M]
        wish = self.w / (1e-3 + (self.w[:, units] ** 2).sum(1, keepdims=True))  # before correcting
        size = 1 + (full * full * self.mask).sum(1)
        self.w += ETA * (pre / size)[:, None] * full * self.mask
        self.b += ETA * pre / size
        self.send(tau, pre @ wish[:, self.n:self.M])  # to sources read now
        later = pre[:, None] * wish[:, self.M + self.n:]  # to sources read `delay` steps before
        for d in np.unique(self.delay):
            self.send(tau - d, later[self.delay == d].sum(0))

    def send(self, tau, g):
        """Wishes g for what units did at step tau, learned next step."""
        if tau in self.due:
            self.due[tau] += g
        else:
            self.due[tau] = g

    def recruit(self):
        """The wrong unit whose error no longer falls takes the least used old unit as an input."""
        stuck = (self.quick > GOOD) & (self.quick > STUCK * self.slow)
        if not stuck.any():
            return
        j = np.argmax(np.where(stuck, self.quick, -1.0))
        free = self.born >= YOUNG
        free[:self.Q], free[j] = False, False
        if not free.any():
            return
        i = np.flatnonzero(free)[np.argmin(self.use[free])]
        for at in (self.n + i, self.M + self.n + i):  # nobody reads the old unit any more
            self.w[:, at], self.mask[:, at] = 0.0, False
        self.draw(i)
        k = self.mask[j].sum() + 2
        for at in (self.n + i, self.M + self.n + i):  # j reads the new one, now and late
            self.mask[j, at] = True
            self.w[j, at] = self.rng.standard_normal() * SCALE / np.sqrt(k)
