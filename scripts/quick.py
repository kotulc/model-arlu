"""The rule of core.py for frames that are nearly empty, as in games: only what is on is read, remembered and taught, so a step takes
microseconds. Inputs: what is where, and what is where relative to what, now and a step ago. No hidden layer.
Practice: after every step, a few stretches of the past are lived through again, valued as things are seen now (--again).
Usage: python quick.py [--in Pong catch ...] [--seeds LIVES] [--steps N] [--<trait> v]   small letters: games.py, a capital: Atari"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from numba import njit

FEW = 1 << 16  # room for what is on


@njit(cache=True)
def look(f, last, mark, t, idx, slot, W):
    """The inputs that are on for the frame f (K, N, N), as a list in idx; mark (D,) holds the time each was last on, slot which of the
    W distances an offset counts as."""
    K, N, _ = f.shape
    n, D1, half = 1, 1 + K * N * N, K * (K + 1) // 2
    idx[0] = 0
    now, then = np.argwhere(f), np.argwhere(last)
    for c, y, x in now:
        idx[n] = 1 + (c * N + y) * N + x
        n += 1
    for i in range(len(now)):
        a, y, x = now[i]
        for j in range(len(now)):
            b, v, u = now[j]
            if b < a or (b == a and j <= i):
                continue
            k = D1 + ((a * K - a * (a - 1) // 2 + b - a) * W + slot[v - y + N - 1]) * W + slot[u - x + N - 1]
            if mark[k] != t:
                mark[k], idx[n] = t, k
                n += 1
        for j in range(len(then)):
            b, v, u = then[j]
            k = D1 + ((half + a * K + b) * W + slot[v - y + N - 1]) * W + slot[u - x + N - 1]
            if mark[k] != t:
                mark[k], idx[n] = t, k
                n += 1
    return n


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
def practice(W, use, kept, ends, acts, rs, news, over, at, long, most, rate, gamma, lam, curious):
    """Go through the steps from `at` once more. What each should have said is worked out backward from the last one, by what is known
    now: the reward, then partly what the next step should have said (lam), partly the best forecast there. Each step then learns a
    little; inputs that are rarely on move further."""
    A = W.shape[1] // 4
    P, true, then = np.zeros((long + 1, A, 4)), np.zeros(4), np.zeros(4)
    for i in range(long + 1):
        shares(W, kept[ends[at + i]:ends[at + i + 1]], P[i])
    for i in range(long, -1, -1):
        t, act = at + i, acts[at + i]
        best = (P[i, :, 1] - P[i, :, 2] + curious * P[i, :, 3]).argmax()
        if i < long:
            true[:] = then
            true /= max(true[1:].sum(), 1)
            true[0] = 1 - true[1:].sum()
            idx, size = kept[ends[t]:ends[t + 1]], 0.0
            for d in idx:
                size += 1 / (use[d] + 1)
            for d in idx:
                for k in range(4):
                    W[d, 4 * act + k] += rate / size / (use[d] + 1) * (true[k] - P[i, act, k])
        part = lam if i < long else 0.0
        for k in range(1, 4):
            then[k] = 0.0 if over[t] else gamma * (part * true[k] + (1 - part) * P[i, best, k])
        then[1] += max(rs[t], 0) / most
        then[2] += max(-rs[t], 0) / most
        then[3] += news[t] * (1 - gamma)


def slots(N, near):
    """Which offsets (-N to N) count as the same distance: up to `near` every one is its own, further away more and more share one."""
    out, k, d = np.zeros(N, np.int64), 0, 0
    while d < N:
        wide = max(1, int(d / near)) if near else 1
        out[d:d + wide] = k
        k, d = k + 1, d + wide
    return np.concatenate([k - 1 - out[:0:-1], k - 1 + out]), 2 * k - 1


class Quick:
    """One life. It keeps all that ever happened to it, and after every step goes through some of it again."""

    def __init__(self, args, K, N, A, seed):
        self.a, self.A, self.rng = args, A, np.random.default_rng(seed)
        self.slot, self.wide = slots(N, args.near)
        D, T = 1 + K * N * N + (K * (K + 1) // 2 + K * K) * self.wide ** 2, args.steps + 2
        self.W, self.U, self.use = np.zeros((D, 4 * A), np.float32), np.zeros((D, A), np.float32), np.zeros(D)
        self.mean, self.mark, self.idx, self.p = self.W.copy(), np.full(D, -1), np.zeros(FEW, np.int64), np.zeros((A, 4))
        self.t, self.tests, self.last, self.whim, self.told = 0, -2, np.zeros((K, N, N), bool), False, None
        self.sums, self.most = np.zeros(2), 1e-6  # recent good and bad, fading like what is to come; the most there was at once
        # memory: what was on at each step (up to ends), what was done, and what came before: reward, news, a lost life
        self.kept, self.ends, self.acts = np.zeros(1 << 20, np.int32), np.zeros(T, np.int64), np.zeros(T, np.int64)
        self.rs, self.news, self.over = np.zeros(T), np.zeros(T), np.zeros(T, bool)

    def read(self, f, W, time):
        n = look(f, self.last, self.mark, time, self.idx, self.slot, self.wide)
        self.last, idx = f, self.idx[:n].astype(np.int32)
        shares(W, idx, self.p)
        return idx, self.p[:, 1] - self.p[:, 2] + 1e-5 * self.rng.random(self.A)

    def test(self, f):
        """The best move by the averaged weights, without curiosity; nothing is learned or kept."""
        self.tests -= 1
        return int(self.read(f, self.mean, self.tests)[1].argmax())

    def step(self, f, r=0.0, over=False):
        """Keep what the last move led to, make one on the frame f, and practice. over: a life was lost."""
        a, t = self.a, self.t
        idx, worth = self.read(f, self.W, t)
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
            practice(self.W, self.use, self.kept, self.ends, self.acts, self.rs, self.news, self.over, int(self.rng.integers(t - a.long)),
                a.long, self.most, a.rate, a.gamma, a.lam, a.curious)
        if t % 100 == 0:
            blend(self.mean, self.W, 100 / (100 + min(t, a.slow)))
        return act


def run(job):
    args, name, seed = job
    torch.set_num_threads(1)
    from games import GAMES
    gen, start, small = torch.Generator().manual_seed(seed), time.time(), name in GAMES
    if small:
        world = GAMES[name](1, gen)
    else:
        from atari import Atari
        world = Atari(re.sub("(?<=.)([A-Z])", r"_\1", name).lower(), 1, gen, args.cells, args.colors, args.sticky)
    f = world.see()[0].numpy() > 0
    life, r, over, got = Quick(args, *f.shape[:2], world.actions, seed), 0.0, False, np.zeros(args.steps, np.float32)

    def go(act):
        new, q = world.step(torch.tensor([act]))
        return new[0].numpy() > 0, float(q[0]), bool(args.over and not small and world.lost[0])

    for t in range(args.steps):
        f, r, over = go(life.step(f, r, over))
        got[t] = r
    row = dict(world=name, seed=seed, rate=[round(float(q.mean()) * 1000, 1) for q in np.array_split(got, 8)], learned=round(time.time() - start, 1))
    if not small:  # the test: whole games, no learning, 1 move in 1000 at random
        row["games"], world.points[:] = [int(v) for v in world.games[0]], 0
        world.restart()
        for t in range(args.test):
            act = life.test(f)
            f, _, _ = go(act if life.rng.random() > 0.001 else int(life.rng.integers(world.actions)))
            if len(world.games[0]) >= args.rounds:
                break
        row["test"] = [int(v) for v in world.games[0]] or [int(world.points[0])]
    return dict(row, seconds=round(time.time() - start, 1))


def parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name, v in dict(seeds=2, steps=20000, seed=0, jobs=6, cells=21, colors=4, near=4, over=0, again=1, long=20, test=20000, rounds=10).items():
        p.add_argument("--" + name, type=int, default=v)
    for name, v in dict(rate=0.1, lam=0.9, gamma=0.98, whim=0.05, hold=0.7, curious=1, bored=0.1, sticky=0, slow=10000).items():
        p.add_argument("--" + name, type=float, default=v)
    p.add_argument("--in", dest="names", nargs="*", default=["Pong", "Breakout", "Freeway"])
    p.add_argument("--save", default="")
    return p


def main():
    from atari import GAMES
    args, marks, der = parser().parse_args(), [], []
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(run, [(args, w, args.seed + s) for w in args.names for s in range(args.seeds)]))
    for name in args.names:
        mine = [r for r in rows if r["world"] == name]
        print(f"{name:13} per 1000 steps", np.mean([r["rate"] for r in mine], 0).round(1).tolist()[1::2], end="")
        if name in GAMES:
            low, high, other, _ = GAMES[name]
            test = [float(np.mean(r["test"])) for r in mine]
            marks.append((np.mean(test) - low) / (high - low))
            der.append((other - low) / (high - low))
            print("  test", [round(v, 1) for v in test], f" = {marks[-1]:.2f}, DER {der[-1]:.2f}", end="")
        print(f"  {max(r['seconds'] for r in mine)}s", flush=True)
    if marks:
        print(f"random 0, a person 1:  mean {np.mean(marks):.3f}  median {np.median(marks):.3f}   DER: mean {np.mean(der):.3f}  median {np.median(der):.3f}   better than DER in {sum(a > b for a, b in zip(marks, der))} of {len(der)}", flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(command=" ".join(sys.argv), rows=rows), f)


if __name__ == "__main__":
    main()
