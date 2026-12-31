"""The model: one life that learns to act, whatever it lives in. An adapter tells it which of its D inputs are on; it knows nothing else.
For each action it forecasts what will follow: good, bad, news (surprise beyond the usual, and what is new), or nothing, as shares of the most it ever met.
It does so at several horizons: the first says what comes at once, each further one what looking further adds. It does what promises most.
It keeps all that ever happened to it, and after every step goes through some of it again: what each step should have said is worked out
backward from what followed. Where two inputs keep being wrong together, it grows a new one that is on when both are; new ones can be
combined again. One local error teaches the weights and says where to grow."""
import numpy as np
import numba
from numba import njit


@njit(cache=True, fastmath=True)
def shares(W, idx, out):
    """What each action is said to lead to, out (A, H, 4), at each of H horizons: nothing, good, bad, news. Shares of all (softmax)."""
    (A, H, _), all = out.shape, np.zeros(W.shape[1], np.float32)
    for i in idx:
        for j in range(len(all)):
            all[j] += W[i, j]
    for a in range(A):
        for h in range(H):
            j = 4 * (a * H + h)
            out[a, h] = all[j:j + 4]
            out[a, h] = np.exp(out[a, h] - out[a, h].max())
            out[a, h] /= out[a, h].sum()


@njit(cache=True)
def worth(P, most, curious, out):
    """What each action promises, over all horizons."""
    for a in range(len(P)):
        out[a] = 0
        for h in range(len(most)):
            out[a] += most[h] * (P[a, h, 1] - P[a, h, 2] + curious * P[a, h, 3])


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
def blend(mean, W, n, part):
    """The averaged weights, for tests: the newest ones flicker."""
    for i in range(n):
        for j in range(W.shape[1]):
            mean[i, j] += part * (W[i, j] - mean[i, j])


@njit(cache=True)
def joined(idx, i, tree, on, out, n):
    """The inputs of one cell, from place i of idx up to a -1, and the grown ones that follow from them: a grown one is on when both it was
    grown from are. Written to out from place n on; returns where the next cell starts and where out ends."""
    first, after, child, other = tree
    on[-1] += 1  # the last place counts the calls
    j = n
    while i < len(idx) and idx[i] >= 0:
        out[n] = idx[i]
        n, i = n + 1, i + 1
    while j < n:
        d = out[j]
        on[d], e, j = on[-1], first[d], j + 1
        while e >= 0:
            if on[other[e]] == on[-1]:
                out[n] = child[e]
                n += 1
            e = after[e]
    return i + 1, n


@njit(cache=True)
def expand(idx, tree, on, said, out):
    """All inputs that are on in some cell, each once."""
    i, n = 0, 0
    said[-1] += 1
    while i < len(idx):
        i, m = joined(idx, i, tree, on, out, n)
        for j in range(n, m):
            if said[out[j]] != said[-1]:
                said[out[j]], out[n] = said[-1], out[j]
                n += 1
    return out[:n]


@njit(cache=True)
def suspect(idx, act, miss, keys, sums, now):
    """Adds up what was wrong for every two inputs that are on: if it keeps pointing the same way, they miss an input of their own."""
    n = len(miss)
    for i in range(len(idx)):
        for j in range(i):
            if not idx[i] or not idx[j]:
                continue  # row 0 is always on
            a, b = max(idx[i], idx[j]), min(idx[i], idx[j])
            key = (np.int64(a) << 32) + (np.int64(b) << 8) + act
            h = ((key * 0x9E3779B97F4A7C1) >> 20) & (len(keys) - 1)
            if keys[h] != key:
                if keys[h] >= 0 and sums[h, 2 * n] > 1:
                    sums[h, 2 * n] -= 1  # taken: the more often seen stays
                    continue
                keys[h], sums[h] = key, 0
            if sums[h, 2 * n + 1] == now:
                continue  # another cell saw the same at this step
            sums[h, 2 * n + 1] = now
            for k in range(n):
                sums[h, k] += miss[k]
                sums[h, n + k] += miss[k] ** 2
            sums[h, 2 * n] += 1


@njit(cache=True)
def loudest(W, idx, first, wide, few):
    """The few inputs of those on that say most about a move."""
    if len(idx) <= few:
        return idx
    loud = np.zeros(len(idx))
    for i in range(len(idx)):
        for k in range(first, first + wide):
            loud[i] += abs(W[idx[i], k])
    return idx[np.argsort(-loud)[:few]]


@njit(cache=True)
def clearest(keys, sums, clear, known):
    """The two inputs that explain most of what was wrong, if it is no accident; -1 if there are none."""
    most, out, n = 0.0, -1, (sums.shape[1] - 2) // 2
    for h in range(len(keys)):
        if keys[h] >= 0 and sums[h, 2 * n] > 9 and (keys[h] >> 8) not in known:
            gain = 0.0
            for k in range(n):
                if sums[h, k] ** 2 > clear ** 2 * sums[h, n + k]:
                    gain += sums[h, k] ** 2 / sums[h, 2 * n]
            if gain > most:
                most, out = gain, h
    return out, most


@njit(cache=True, fastmath=True)
def practice(W, use, kept, ends, acts, rs, news, over, at, long, most, rate, gammas, curious, A, tree, on, said, room, keys, sums, watch, few, wrong):
    """Go through the steps from `at` once more, the last one first. What it should have said is what is best there by what is known now;
    from there backward, each step should have said the reward after it plus what the next one should have, a little less (gamma).
    The first horizon says what comes soon, each further one what looking further adds, in shares of the most it ever added.
    Each step learns a little; inputs that are rarely on move further."""
    H = len(gammas)
    cell = np.zeros(4096, np.int32)
    P, all, come, miss = np.zeros((A, H, 4)), np.zeros(A), np.zeros((H, 3)), np.zeros(4 * H)
    far = 1 / (1 - gammas)  # the most news there can be
    end = at + long
    shares(W, expand(kept[ends[end]:ends[end + 1]], tree, on, said, room), P)
    worth(P, most, curious, all)
    best = all.argmax()
    for h in range(H):
        come[h, :2] = most[h] * P[best, h, 1:3]
        come[h, 2] = (far[h] - (far[h - 1] if h else 0)) * P[best, h, 3]
        if h:
            come[h] += come[h - 1]
    for t in range(end - 1, at - 1, -1):
        idx, first, size = expand(kept[ends[t]:ends[t + 1]], tree, on, said, room), 4 * H * acts[t], 0.0
        miss[:] = 0
        for d in idx:
            size += 1 / (use[d] + 1)
            for k in range(4 * H):
                miss[k] += W[d, first + k]
        for h in range(H):
            come[h] *= 0.0 if over[t + 1] else gammas[h]
            come[h, 0] += max(rs[t + 1], 0)
            come[h, 1] += max(-rs[t + 1], 0)
            come[h, 2] += news[t + 1]
            say, true = miss[4 * h:4 * h + 4], np.zeros(4)
            for k in range(3):
                more = come[h, k] - (come[h - 1, k] if h else 0)
                true[1 + k] = max(more, 0) / (most[h] if k < 2 else far[h] - (far[h - 1] if h else 0))
            true /= max(true.sum(), 1)
            true[0] = 1 - true.sum()
            say[:] = np.exp(say - say.max())
            say[:] = true - say / say.sum()
        if t % long < watch:
            i, raw = 0, kept[ends[t]:ends[t + 1]]
            on[-1] += 1
            now = on[-1] % 10 ** 7
            while i < len(raw):  # cell by cell
                i, n = joined(raw, i, tree, on, cell, 0)
                suspect(loudest(W, cell[:n], first, 4 * H, few), acts[t], miss, keys, sums, now)
            wrong += (miss ** 2).sum()
        for d in idx:
            step = rate / size / (use[d] + 1)
            for k in range(4 * H):
                W[d, first + k] += step * miss[k]
    return wrong


class Mind:
    """One life. It keeps all that ever happened to it, and after every step goes through some of it again."""

    def __init__(self, args, D, A, seed):
        self.a, self.A, self.rng, T = args, A, np.random.default_rng(seed), args.steps + 2
        self.row, self.n = np.full(D, -1, np.int32), 0  # an input gets a row of weights when it is first on; so do grown ones
        self.grown, self.made = [], {}  # which two each was grown from, and which given ones it stands for
        D, G = D + args.grow, args.grow
        self.tree = np.full(D, -1), np.zeros(2 * G, np.int64), np.zeros(2 * G, np.int64), np.zeros(2 * G, np.int64)
        self.on, self.said, self.room = np.zeros(D + 1, np.int64), np.zeros(D + 1, np.int64), np.zeros(1 << 16, np.int32)
        self.keys, self.proof = np.full(1 << 16 if G else 1, -1), np.zeros((1 << 16 if G else 1, 8 * len(args.gammas) + 2), np.float32)
        self.known, self.wrong = numba.typed.Dict.empty(numba.int64, numba.int64), 0.0
        self.gammas = np.array(args.gammas)
        H = len(self.gammas)
        self.W, self.U, self.use = np.zeros((D, 4 * A * H), np.float32), np.zeros((D, A), np.float32), np.zeros(D)
        self.mean, self.p, self.t, self.whim, self.told = np.zeros_like(self.W), np.zeros((A, H, 4)), 0, 0, None
        self.all = np.zeros(A)
        # recent good and bad, fading like what is to come; the most there was at once, at each horizon and in all
        self.sums, self.most, self.top = np.zeros((H, 2)), np.full(H, 1e-6), 1e-6
        # memory: what was on at each step (up to ends), what was done, and what came before: reward, news, a lost life
        self.kept, self.ends, self.acts = np.zeros(1 << 20, np.int32), np.zeros(T, np.int64), np.zeros(T, np.int64)
        self.rs, self.news, self.over = np.zeros(T), np.zeros(T), np.zeros(T, bool)

    def stands(self, d):
        return self.made.get(d, frozenset([d]))

    def grow(self, a, b):
        """One more input, on when a and b both are. Not twice the same, however it came about."""
        both = self.stands(a) | self.stands(b)
        n = len(self.grown)
        if a == b or n == self.a.grow or len(both) > self.a.depth or both in self.made.values():
            return False
        self.made[self.n] = both
        self.grown.append((self.t, a, b))
        for e, x, y in ((2 * n, a, b), (2 * n + 1, b, a)):
            first, after, child, other = self.tree
            after[e], first[x], child[e], other[e] = first[x], e, self.n, y
        self.n += 1
        return True

    def read(self, idx, W, curious=0):
        """The most promising action."""
        shares(W, idx, self.p)
        worth(self.p, self.most, curious, self.all)
        return int((self.all + 1e-5 * self.top * self.rng.random(self.A)).argmax())

    def says(self, act):
        """The good and bad to come after an action, over all horizons."""
        return self.most @ self.p[act, :, 1:3]

    def test(self, idx):
        """The best move by the averaged weights, without curiosity; nothing is learned or kept."""
        rows = self.row[idx]
        return self.read(expand(np.where(idx < 0, -1, rows)[(rows >= 0) | (idx < 0)], self.tree, self.on, self.said, self.room), self.mean)

    def recall(self, t):
        """Where in the past to practice: as often from the last 100 steps as from the 1,000 before, or the 10,000 before those."""
        return t - int((t + 1) ** self.rng.random())

    def step(self, idx, r=0.0, over=False):
        """Keep what the last move led to, make one with the inputs idx (int32) on, and practice. over: a life was lost."""
        a, t = self.a, self.t
        if not a.grow and (idx < 0).any():  # which cell it came from only matters for growing
            idx = np.unique(idx[idx >= 0])
        new = np.unique(idx[idx >= 0]) if (idx < 0).any() else idx
        new = new[self.row[new] < 0]
        self.row[new] = np.arange(self.n, self.n + len(new))
        self.n += len(new)
        base = np.where(idx < 0, -1, self.row[idx]).astype(np.int32)
        idx = expand(base, self.tree, self.on, self.said, self.room).copy()
        best = self.read(idx, self.W, a.curious)
        end = self.ends[t] + len(base)
        if end > len(self.kept):
            self.kept = np.concatenate([self.kept, np.zeros_like(self.kept)])
        self.kept[self.ends[t]:end], self.ends[t + 1], self.rs[t], self.over[t] = base, end, r, over
        good = np.array([max(r, 0), max(-r, 0)])
        self.sums = self.gammas[:, None] * self.sums + good
        self.most = np.maximum(self.most * (1 - 1e-4), np.diff(self.sums, axis=0, prepend=0).max(1))
        self.top = max(self.top * (1 - 1e-4), self.sums[-1].max())
        if t:
            miss = np.abs(good + self.gammas[-1] * self.says(best) - self.told).sum() / self.top
            self.news[t] = surprise(self.U, self.was, self.acts[t - 1], miss, a.bored)
            self.news[t] += a.new * (1 / np.sqrt(self.use[idx] + 1)).mean()  # what was rarely on is news too, reward or not
        if not self.whim and self.rng.random() < a.whim * np.log(a.stretch) / (a.stretch - 1):
            # any move, kept up for a while: as often for 1 to 10 steps as for 10 to 100
            self.whim, self.move = int(a.stretch ** self.rng.random()), int(self.rng.integers(self.A))
        act = self.move if self.whim else best
        self.whim = max(self.whim - 1, 0)
        self.use[idx] += 1
        self.told, self.acts[t] = self.says(act), act
        self.t += 1
        self.was = idx
        for _ in range(a.again * (t > a.long)):
            self.wrong = practice(self.W, self.use, self.kept, self.ends, self.acts, self.rs, self.news, self.over, self.recall(t - a.long),
                a.long, self.most, a.rate, self.gammas, a.curious, self.A,
                self.tree, self.on, self.said, self.room, self.keys, self.proof, a.watch if a.grow else 0, a.few, self.wrong)
        if a.grow and t % a.every == a.every - 1 and len(self.grown) < a.grow:
            h, gain = clearest(self.keys, self.proof, a.clear, self.known)
            if h >= 0 and gain > a.worth * self.wrong:
                two = self.keys[h] >> 8
                self.known[two] = 1
                if self.grow(int(two >> 24), int(two & 0xFFFFFF)):
                    self.keys[:], self.wrong = -1, 0.0
            elif self.rng.random() < a.guess:  # nothing clear, but still wrong: guess
                place = {d: k for k, d in enumerate(base.tolist())}  # what the adapter tells first counts as nearest; a grown one is as far as its farthest part
                near = sorted((int(d) for d in idx if d), key=lambda d: max(place.get(q, 0) for q in self.stands(d)))
                for _ in range(20):
                    i, j = (near[int(len(near) ** self.rng.random()) - 1] for _ in range(2))
                    if i and j and self.grow(i, j):
                        break
        if t % 100 == 0:
            blend(self.mean, self.W, self.n, 100 / (100 + min(t, a.slow)))
        return act
