"""The model: one life that learns to act, whatever it lives in. An adapter tells it which of its D inputs are on; it knows nothing else.
For each action it forecasts which share of the most it ever met will follow: good, bad, news (surprise beyond the usual), or nothing. It
does what promises most. It keeps all that ever happened to it, and after every step goes through some of it again: what each step should
have said is worked out backward from what followed. One layer of weights, one local error, no other machinery."""
import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def shares(W, idx, out):
    """What each action is said to lead to, out (A, 4): nothing, good, bad, news. Shares of all (softmax)."""
    A, say = len(out), np.zeros(W.shape[1], np.float32)
    for i in idx:
        for j in range(len(say)):
            say[j] += W[i, j]
    for a in range(A):
        out[a] = say[4 * a:4 * a + 4]
        out[a] = np.exp(out[a] - out[a].max())
        out[a] /= out[a].sum()


@njit(cache=True)
def surprise(U, idx, act, miss, bored):
    """How much more was wrong than usual here; what is usual (U) is learned."""
    usual = 0.0
    for i in idx:
        usual += U[i, act]
    for i in idx:
        U[i, act] += bored * (miss - usual) / (1 + len(idx))
    return max(miss - usual, 0)


@njit(cache=True)
def blend(mean, W, part):
    """The averaged weights, for tests: the newest ones flicker."""
    mean += part * (W - mean)


@njit(cache=True, fastmath=True)
def practice(W, use, kept, ends, acts, rs, news, over, at, long, most, rate, gamma, curious):
    """Go through the steps from `at` once more, the last one first. What it should have said is what is best there by what is known now;
    from there backward, each step should have said the reward after it plus what the next one should have, a little less (gamma).
    Each step learns a little; inputs that are rarely on move further."""
    P, true, out = np.zeros((W.shape[1] // 4, 4)), np.zeros(4), np.zeros(4)
    end = at + long
    shares(W, kept[ends[end]:ends[end + 1]], P)
    then = P[(P[:, 1] - P[:, 2] + curious * P[:, 3]).argmax()].copy()
    for t in range(end - 1, at - 1, -1):
        then *= 0.0 if over[t + 1] else gamma
        then[1] += max(rs[t + 1], 0) / most
        then[2] += max(-rs[t + 1], 0) / most
        then[3] += news[t + 1] * (1 - gamma)
        true[:] = then / max(then[1:].sum(), 1)
        true[0] = 1 - true[1:].sum()
        idx, first, size = kept[ends[t]:ends[t + 1]], 4 * acts[t], 0.0
        out[:] = 0
        for d in idx:
            size += 1 / (use[d] + 1)
            for k in range(4):
                out[k] += W[d, first + k]
        out = np.exp(out - out.max())
        step = rate / size * (true - out / out.sum())
        for d in idx:
            for k in range(4):
                W[d, first + k] += step[k] / (use[d] + 1)


class Life:
    """One life. It keeps all that ever happened to it, and after every step goes through some of it again."""

    def __init__(self, args, D, A, seed):
        self.a, self.A, self.rng, T = args, A, np.random.default_rng(seed), args.steps + 2
        self.W, self.U, self.use = np.zeros((D, 4 * A), np.float32), np.zeros((D, A), np.float32), np.zeros(D)
        self.mean, self.p, self.t, self.whim, self.told = self.W.copy(), np.zeros((A, 4)), 0, False, None
        self.sums, self.most = np.zeros(2), 1e-6  # recent good and bad, fading like what is to come; the most there was at once
        # memory: what was on at each step (up to ends), what was done, and what came before: reward, news, a lost life
        self.kept, self.ends, self.acts = np.zeros(1 << 20, np.int32), np.zeros(T, np.int64), np.zeros(T, np.int64)
        self.rs, self.news, self.over = np.zeros(T), np.zeros(T), np.zeros(T, bool)

    def read(self, idx, W):
        shares(W, idx, self.p)
        return self.p[:, 1] - self.p[:, 2] + 1e-5 * self.rng.random(self.A)

    def test(self, idx):
        """The best move by the averaged weights, without curiosity; nothing is learned or kept."""
        return int(self.read(idx, self.mean).argmax())

    def recall(self, t):
        """Where in the past to practice: as often from the last 100 steps as from the 1,000 before, or the 10,000 before those."""
        return t - int((t + 1) ** self.rng.random())

    def step(self, idx, r=0.0, over=False):
        """Keep what the last move led to, make one with the inputs idx (int32) on, and practice. over: a life was lost."""
        a, t = self.a, self.t
        worth = self.read(idx, self.W)
        best = int((worth + a.curious * self.p[:, 3]).argmax())
        end = self.ends[t] + len(idx)
        if end > len(self.kept):
            self.kept = np.concatenate([self.kept, np.zeros_like(self.kept)])
        self.kept[self.ends[t]:end], self.ends[t + 1], self.rs[t], self.over[t] = idx, end, r, over
        good = np.array([max(r, 0), max(-r, 0)])
        self.sums = a.gamma * self.sums + good
        self.most = max(self.most * (1 - 1e-4), self.sums.max())
        if t:
            miss = np.abs(good / self.most + a.gamma * self.p[best, 1:3] - self.told).sum()
            self.news[t] = surprise(self.U, self.kept[self.ends[t - 1]:self.ends[t]], self.acts[t - 1], miss, a.bored)
        if not self.whim and self.rng.random() < a.whim * (1 - a.hold):
            self.whim, self.move = True, int(self.rng.integers(self.A))
        act = self.move if self.whim else best
        self.whim = self.whim and self.rng.random() < a.hold
        self.use[idx] += 1
        self.told, self.acts[t] = self.p[act, 1:3].copy(), act
        self.t += 1
        for _ in range(a.again * (t > a.long)):
            practice(self.W, self.use, self.kept, self.ends, self.acts, self.rs, self.news, self.over, self.recall(t - a.long),
                a.long, self.most, a.rate, a.gamma, a.curious)
        if t % 100 == 0:
            blend(self.mean, self.W, 100 / (100 + min(t, a.slow)))
        return act
