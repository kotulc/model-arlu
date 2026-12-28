"""The rule of core.py for frames that are nearly empty, as in games: only what is on is read, remembered and taught, so a step takes
microseconds. No hidden layer and no fading memory: what is where, and what is where relative to what, now and a step ago.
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

FEW = 1 << 16  # room for what is on, and for traces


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


@njit(cache=True)
def shares(W, parts, idx, n, out):
    """What each action is said to lead to: rest, good, bad, news (softmax); the sum of what its parts (A, parts) say."""
    say = np.zeros((W.shape[0], 4))
    for q in range(W.shape[0]):
        for i in range(n):
            for k in range(4):
                say[q, k] += W[q, idx[i], k]
    out[:] = 0
    for a in range(len(parts)):
        for q in parts[a]:
            out[a] += say[q]
        out[a] = np.exp(out[a] - out[a].max())
        out[a] /= out[a].sum()


@njit(cache=True)
def teach(W, U, E, on, m, use, seen, idx, n, act, told, then, r, s, rate, gamma, curious, bored, forget, even):
    """One reward r and the best forecast after it, against what was told: to all inputs in the traces E (their places in on[:m])."""
    s[0] = max(s[0] * (1 - forget), abs(r) / (1 - gamma) ** 0.5)
    good, bad, news = max(r, 0) / s[0], max(-r, 0) / s[0], 0.0
    if curious > 0:
        miss = abs(good + gamma * then[1] - told[1]) + abs(bad + gamma * then[2] - told[2])
        usual = 0.0
        for i in range(n):
            usual += U[act, idx[i]]
        more = miss - usual
        for i in range(n):
            U[act, idx[i]] += bored * more / (1 + n)
        news = max(more, 0) * (1 - gamma)
    true = np.array([0.0, good, bad, news])
    true[1:] += gamma * then[1:]
    true /= max(true.sum(), 1)
    true[0] = 1 - true[1:].sum()
    D, size = W.shape[1], 1e-6
    for i in range(m):
        a, d = divmod(on[i], D)
        size += E[a, d] ** 2 / ((use[d] + 1) / seen) ** even
    for i in range(m):
        a, d = divmod(on[i], D)
        step = rate / size * E[a, d] / ((use[d] + 1) / seen) ** even
        for k in range(4):
            W[a, d, k] += step * (true[k] - told[k])


@njit(cache=True)
def trace(E, on, m, keep, idx, n, parts, use, live):
    """Traces fade by keep, the small ones are dropped, and what is on now for the parts of this action is added."""
    D, left = E.shape[1], 0
    for i in range(m):
        a, d = divmod(on[i], D)
        E[a, d] *= keep
        if E[a, d] < 0.02:
            E[a, d] = 0
        else:
            on[left] = on[i]
            left += 1
    for q in parts:
        for i in range(n):
            if E[q, idx[i]] == 0:
                on[left] = q * D + idx[i]
                left += 1
            E[q, idx[i]] += 1
    if live:
        for i in range(n):
            use[idx[i]] += 1
    return left


def slots(N, near):
    """Which offsets (-N to N) count as the same distance: up to `near` every one is its own, further away more and more share one."""
    out, k, d = np.zeros(N, np.int64), 0, 0
    while d < N:
        wide = max(1, int(d / near)) if near else 1
        out[d:d + wide] = k
        k, d = k + 1, d + wide
    return np.concatenate([k - 1 - out[:0:-1], k - 1 + out]), 2 * k - 1


class Quick:
    """One life."""

    def __init__(self, args, K, N, A, seed, sticks=None):
        self.a, self.A, self.rng = args, A, np.random.default_rng(seed)
        # an action is a sum of parts: itself, what all have in common, and how it moves the stick and the button
        every = [np.arange(A), np.full(A, A)][:1 + (args.parts > 0)] + (list(np.asarray(sticks).T + A + 1) if args.parts > 1 and sticks is not None else [])
        self.parts = np.stack(every, 1)
        R = int(self.parts.max()) + 1
        self.slot, self.W2 = slots(N, args.near)
        D = 1 + K * N * N + (K * (K + 1) // 2 + K * K) * self.W2 ** 2
        self.W, self.U, self.E = np.zeros((R, D, 4), np.float32), np.zeros((A, D), np.float32), np.zeros((R, D), np.float32)
        self.use, self.mark, self.idx, self.on = np.zeros(D), np.full(D, -1), np.zeros(FEW, np.int64), np.zeros(R * FEW, np.int64)
        self.p, self.told, self.s = np.zeros((A, 4)), None, np.array([1e-6])
        self.n, self.clock, self.after = 0, 0, np.array([1.0, 0, 0, 0])
        self.t, self.m, self.last, self.whim, self.act = 0, 0, np.zeros((K, N, N), bool), False, 0

    def step(self, f, r=0.0, live=True):
        """Learn from the reward r of the last action, then act on the frame. live: not in the head."""
        a, n0 = self.a, self.n
        old = self.idx[:n0].copy()
        self.n = n = look(f, self.last, self.mark, self.clock, self.idx, self.slot, self.W2)
        shares(self.W, self.parts, self.idx, n, self.p)
        worth = self.p[:, 1] - self.p[:, 2] + a.curious * self.p[:, 3]
        best = int((worth + 1e-5 * self.rng.random(self.A)).argmax())
        if not self.whim and self.rng.random() < a.whim * (1 - a.hold):
            self.whim, self.move = True, int(self.rng.integers(self.A))
        act = self.move if self.whim else best
        self.whim = self.whim and self.rng.random() < a.hold
        goes = act if a.own else best  # the move that the forecast is about: the one made, or the best one
        if self.told is not None:
            then = self.p[goes]
            if r and live:
                self.after += 0.05 * (then - self.after)
            elif r:
                then = self.after  # a run in the head ends at a reward: what comes after is worth what it is on average
            teach(self.W, self.U, self.E, self.on, self.m, self.use, self.t, old, n0, self.act, self.told, then, r, self.s,
                a.rate / (1 + self.t / a.calm) if a.calm else a.rate, a.gamma, a.curious, a.bored, a.forget, a.even)
        self.m = trace(self.E, self.on, self.m, a.gamma * a.lam * (act == goes), self.idx, n, self.parts[act], self.use, live)
        self.told, self.act, self.last = self.p[act].copy(), act, f
        self.t, self.clock = self.t + live, self.clock + 1
        return act

    def practice(self, f, go, steps):
        """Go on in the head from the frame f for a few steps, or up to a reward, and learn from them; go(act) tells what follows."""
        kept = {k: getattr(self, k) for k in ("last", "whim", "act", "told", "n", "m")}
        idx, on = self.idx[:self.n].copy(), self.on[:self.m].copy()
        E = self.E.reshape(-1)
        faded, E[on] = E[on], 0
        self.told, self.m, r = None, 0, 0.0
        for i in range(steps + 1):
            act = self.step(f, r, False)
            if r or i == steps:
                break
            f, r = go(act)
        E[self.on[:self.m]] = 0
        vars(self).update(kept)
        self.idx[:self.n], self.on[:self.m], E[on] = idx, on, faded


def run(job):
    args, name, seed = job
    torch.set_num_threads(1)
    from games import GAMES
    gen, start = torch.Generator().manual_seed(seed), time.time()
    if name in GAMES:
        world = GAMES[name](1, gen)
    else:
        from atari import Atari
        world = Atari(re.sub('(?<=.)([A-Z])', r'_\1', name).lower(), 1, gen, args.cells, args.colors, args.things)
    f = world.see()[0].numpy() > 0
    life, r, got = Quick(args, *f.shape[:2], world.actions, seed, getattr(world, 'sticks', None)), 0.0, np.zeros(args.steps, np.float32)
    said = np.zeros(args.steps)
    act = torch.zeros(1, dtype=torch.long)

    def go(a):
        new, q = world.step(torch.tensor([a]))
        return new[0].numpy() > 0, float(q[0])

    for t in range(args.steps):
        act[0] = life.step(f, r)
        said[t] = (life.told[1] - life.told[2]) * life.s[0]
        new, q = world.step(act)
        f, r = new[0].numpy() > 0, float(q[0])
        got[t] = r
        if args.dream:
            world.keep()
            life.practice(f, go, args.dream)
            world.back_to()
        if args.life and name not in GAMES and world.lost[0]:
            r = -1.0
    after, true = 0.0, np.zeros(args.steps)  # the return that did follow, and how the forecast goes with it
    for t in range(args.steps - 1, -1, -1):
        true[t] = after = got[t] + args.gamma * after
    fits = [round(float(np.corrcoef(*q)[0, 1]), 2) for q in np.array_split(np.stack([said, true]), 4, 1)]
    return dict(world=name, seed=seed, fits=fits, rate=[round(float(q.mean()) * 1000, 1) for q in np.array_split(got, 8)],
        games=[int(v) for v in world.games[0]] if name not in GAMES else [], seconds=round(time.time() - start, 1))


def parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name, v in dict(seeds=2, steps=20000, seed=0, jobs=8, cells=21, colors=4, near=4, life=0, things=0, parts=0, own=0, dream=0).items():
        p.add_argument("--" + name, type=int, default=v)
    for name, v in dict(rate=2.0, lam=0.9, gamma=0.98, whim=0.05, hold=0.7, curious=1, bored=0.1, even=1, forget=1e-4, calm=50000).items():
        p.add_argument("--" + name, type=float, default=v)
    p.add_argument("--in", dest="names", nargs="*", default=["Pong", "Breakout", "Freeway"])
    p.add_argument("--save", default="")
    return p


def main():
    from atari import PEOPLE
    args = parser().parse_args()
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(run, [(args, w, args.seed + s) for w in args.names for s in range(args.seeds)]))
    marks = []
    for name in args.names:
        mine = [r for r in rows if r["world"] == name]
        last = [np.mean(r["games"][-max(len(r["games"]) // 4, 1):]) for r in mine if r["games"]]
        if last and name in PEOPLE:
            low, high = PEOPLE[name]
            marks.append((np.mean(last) - low) / (high - low))
        print(f"{name:9} fits", np.mean([r["fits"] for r in mine], 0).round(2).tolist(), "reward per 1000 steps by eighth", np.mean([r["rate"] for r in mine], 0).round(1).tolist(),
            "  points a game, last quarter:", [round(float(v), 1) for v in last], f" {max(r['seconds'] for r in mine)}s", flush=True)
    if marks:
        print(f"random 0, a person 1:  mean {np.mean(marks):.3f}  median {np.median(marks):.3f}", [round(float(v), 2) for v in marks], flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(command=" ".join(sys.argv), rows=rows), f)


if __name__ == "__main__":
    main()
