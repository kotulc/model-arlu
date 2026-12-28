"""The unit's learning rule on its own, as an agent: one node, one hidden layer, one local error, learning from every step once.
It answers, for each action, which share of the most it ever met follows: good, bad, news, or nothing (softmax; the error of what each
answer hears is truth - forecast). That error is linear in the truth, so credit can go back in time without any error doing so: every
input keeps a trace of when it was on (--lam), and what is learned now goes to all that were on lately.
Memory: slowly fading copies of the frame (--fades). G lives side by side, each with weights and traits of its own.
Usage: python core.py [--in walk ...] [--seeds LIVES] [--steps N] [--<trait> v]"""
import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch

from games import GAMES, SCORES
from worlds import ACTIONS, WORLDS, World


class Pairs:
    """What is where, and what is where relative to what: is anything in channel a and anything in channel b (dx, dy) further, on this
    frame or b on the one before? The same wherever it happens. Frames (G, K, N, N) of zeros and ones."""

    def __init__(self, K, N, args):
        self.N, self.wide, self.last = N, 2 * N, None
        self.now = torch.tensor([(a, b) for a in range(K) for b in range(a, K)]).T
        self.then = torch.tensor([(a, b) for a in range(K) for b in range(K)]).T if args.pairs > 1 else None

    def __call__(self, f):
        spec = torch.fft.rfft2(f, s=(self.wide, self.wide))
        last = spec if self.last is None else self.last
        out = [f.flatten(1)]
        for (a, b), other in [(self.now, spec)] + ([(self.then, last)] if self.then is not None else []):
            both = torch.fft.irfft2(spec[:, a].conj() * other[:, b], s=(self.wide, self.wide)) > 0.5
            out.append(both.float().flatten(1))
        self.last = spec
        return torch.cat(out, 1)


class Scene:
    """A world model: what will be at each place next. A place looks at what is around it, now and a step ago, and at what was done, in
    several ways: only at its own kind of thing (channel), at that and one other, or at all, nearer or further. For each look it
    keeps how often something followed when it saw just this. Every look learns, and the one that was most reliable here answers.
    One table for all places of a life, one entry for each thing met, of use from the first example on.
    Frames (G, K, N, N) of zeros and ones."""

    def __init__(self, G, K, N, A, gen, doubt=2.0, size=2 ** 17):
        self.G, self.K, self.N, self.size = G, K, N, size
        far = torch.tensor([[max(abs(y), abs(x)) for x in range(-2, 3)] for y in range(-2, 3)]).view(-1)
        kind = torch.cat([torch.arange(K), torch.tensor([-1]), torch.arange(K)])  # what each input shows: now, the border, a step ago
        then = torch.arange(2 * K + 1) > K
        looks = [(1, 0, 0), (1, 1, 0), (2, 1, 0)] + [(reach, past, j) for j in range(1, K) for reach, past in ((1, 0), (1, 1))] + [(2, 1, j) for j in range(1, K)] + [(1, 1, K)] * (K > 2)
        self.L, self.key = len(looks), torch.zeros(len(looks), K, 2 * K + 1, 25)
        for i, (reach, past, other) in enumerate(looks):
            for c in range(K):
                sees = (kind == c) | (kind < 0) | (kind == (c + other) % K) | (other == K)
                self.key[i, c] = (sees & (~then | bool(past)))[:, None] * (far <= reach)
        self.key = self.key.flatten(2).double() * torch.randint(1, 2 ** 30, (self.L, K, (2 * K + 1) * 25), generator=gen)
        self.act = torch.randint(1, 2 ** 30, (A, self.L, K), generator=gen).double()
        # of every entry: how often it was met, was followed by something here, by good, by bad; and how much good and bad
        self.seen, self.on, self.good, self.bad, self.much = (torch.zeros(G * self.L * size) for _ in range(5))
        self.base = (torch.arange(G)[:, None] * self.L + torch.arange(self.L))[:, :, None, None] * size
        self.doubt = doubt
        self.rim = torch.ones(G, 1, N + 4, N + 4)
        self.rim[:, :, 2:-2, 2:-2] = 0

    def find(self, f, last, a):
        """The entry of every look, channel and place (G, L, K, places)."""
        pad = lambda v: torch.nn.functional.pad(v, (2, 2, 2, 2))
        around = torch.nn.functional.unfold(torch.cat([pad(f), self.rim, pad(last)], 1), 5).double()
        found = torch.einsum("lkc,gcp->glkp", self.key, around) + self.act[a][..., None]
        return self.base + (found % 2147483629 % self.size).long()

    def next(self, at):
        """How likely something is there next (G, K, N, N), by the entries `at` of find."""
        n, on = self.seen[at], self.on[at]
        wrong = (torch.minimum(on, n - on) + 0.05) / (n + 0.1)
        best = wrong.argmin(1, keepdim=True)
        return ((on + 0.05 * (n == 0)) / n.clamp(min=1)).gather(1, best)[:, 0].view(self.G, self.K, self.N, self.N)

    def pay(self, at):
        """The reward to expect (G,), by the entry that announces good or bad most reliably, and that entry. Once may be chance."""
        at = at.flatten(1)
        sure = torch.stack([self.good[at], self.bad[at]], 1) / (self.seen[at] + self.doubt)[:, None]
        sure, best = sure.flatten(1).max(1)
        who = at.gather(1, (best % at.shape[1])[:, None])[:, 0]
        sign = 1.0 - 2 * (best >= at.shape[1])
        return sign * (sure > 0.5) * self.much[who] / (self.good[who] + self.bad[who]).clamp(min=1), who

    def learn(self, at, new, r):
        """What was forecast right is credited to the entry that did; only what comes as a surprise to all that were there."""
        said, who = self.pay(at)
        what = new.flatten(2)[:, None].expand(-1, self.L, -1, -1)
        self.seen.index_put_((at,), torch.ones(()), accumulate=True)
        self.on.index_put_((at,), what, accumulate=True)
        for life in r.nonzero()[:, 0].tolist():
            mine = who[life:life + 1] if said[life] * r[life] > 0 else at[life].flatten().unique()
            (self.good if r[life] > 0 else self.bad)[mine] += 1
            self.much[mine] += r[life].abs()


class Core:
    """G lives that see inputs from 0 to 1, a frame (G, C) and what was made of it (G, more), and choose among A actions."""

    def __init__(self, args, G, C, more, A, gen):
        self.a, self.G, self.A, self.gen = args, G, A, gen
        self.fades = torch.tensor([float(v) for v in args.fades.split(",") if v])
        self.C = 1 + C * (1 + len(self.fades))
        self.raw, self.D = C, self.C + more + args.features
        self.F = torch.randn(G, args.features, self.C, generator=gen) / self.C ** 0.5
        self.W = torch.zeros(G, A, 4, self.D)
        self.use, self.seen = torch.zeros(G, self.D), 0  # how much each input was on so far
        self.U, self.told = torch.zeros(G, A, self.D), None  # the usual surprise after each action
        self.eW, self.eF = torch.zeros(G, A, self.D), torch.zeros(G, 4, args.features, self.C)
        self.past, self.most, self.old = torch.zeros(G, len(self.fades), C), torch.full((G,), 1e-6), None
        self.whim, self.move, self.I = torch.zeros(G, dtype=torch.bool), torch.zeros(G, dtype=torch.long), torch.arange(G)
        # traits, one per life: with --spread they are drawn at random, from a third of the given value to three times it
        draw = lambda v: v * 3 ** (args.spread * (2 * torch.rand(G, generator=gen) - 1))
        self.rate, self.explore, self.curious = draw(args.rate), draw(args.whim).clamp(max=0.5), draw(args.curious)
        self.lam, self.gamma = 1 - draw(1 - args.lam).clamp(max=1), 1 - draw(1 - args.gamma).clamp(max=0.5)
        self.after = torch.tensor([1.0, 0, 0, 0]).repeat(G, 1)  # the forecast right after a reward, on average
        self.fit = torch.zeros(G)  # recent reward per step

    def read(self, F, W, x, more):
        """Inputs to the answers, and the shares said for every action (G, A, 3)."""
        h = torch.relu(torch.einsum("ghc,gc->gh", F, x))
        phi = torch.cat([x, more, h], 1)
        return phi, h, torch.einsum("gakd,gd->gak", W, phi).softmax(2)

    def step(self, frame, r=None, live=None):
        """Learn from the reward r (G,) of the last action, then act on the frame. live (G,), in the head only: which lives are still
        worth learning from. An imagined life ends at a reward: what comes after is valued as after the real ones."""
        a, G, I = self.a, self.G, self.I
        frame, more = frame[:, :self.raw], frame[:, self.raw:]
        self.past = self.fades[None, :, None] * self.past + (1 - self.fades[None, :, None]) * frame[:, None]
        x = torch.cat([torch.ones(G, 1), frame, self.past.flatten(1)], 1)
        phi, h, p = self.read(self.F, self.W, x, more)
        worth = p[..., 1] - p[..., 2] + self.curious[:, None] * p[..., 3]
        best = (worth + 1e-5 * torch.rand(worth.shape, generator=self.gen)).argmax(1)
        begin = ~self.whim & (torch.rand(G, generator=self.gen) < self.explore * (1 - a.hold))
        self.move = torch.where(begin, torch.randint(0, self.A, (G,), generator=self.gen), self.move)
        random = self.whim | begin
        act = torch.where(random, self.move, best)
        self.whim = random & (torch.rand(G, generator=self.gen) < a.hold)
        if self.old is not None:
            then = p[I, best]
            if live is None:
                now = (r != 0).float()[:, None]
                self.after = self.after + 0.05 * now * (then - self.after)
            else:
                then = torch.where((r != 0)[:, None], self.after, then)
            self.learn(r, then, live)
        # traces: what was on for this action, and what it would have taken for the features to answer otherwise
        # (a random move says nothing about what the best moves before it were worth: they fade at once)
        keep = (self.gamma * self.lam * (act == best))[:, None, None]
        self.eW *= keep
        self.eW[I, act] += phi
        if a.features:
            back = (self.W[I, act][:, :, -a.features:] * (h > 0)[:, None])  # (G, 3, H)
            back = back - (p[I, act][:, :, None] * back).sum(1, keepdim=True)
            self.eF = self.eF * keep[..., None] + back[..., None] * x[:, None, None]
        self.old, self.told = p[I, act], (phi, act)
        if live is None:
            self.seen += 1
            self.use += (phi.abs() - self.use) / self.seen
        return act

    def select(self, share=0.25):
        """The lives with the least reward of late go on as copies of the best, weights and traits, with traits a little changed."""
        n = int(self.G * share)
        order = self.fit.argsort()
        worst, best = order[:n], order[-n:][torch.randperm(n, generator=self.gen)]
        for k, v in vars(self).items():
            if torch.is_tensor(v) and v.dim() and len(v) == self.G and k not in ("past", "whim", "move", "I", "old"):
                v[worst] = v[best]
        change = lambda v: v * torch.exp(0.3 * torch.randn(n, generator=self.gen))
        for k, most in (("rate", 30), ("explore", 0.5), ("curious", 30)):
            v = getattr(self, k)
            v[worst] = change(v[worst]).clamp(max=most)
        self.lam[worst] = 1 - change(1 - self.lam[worst]).clamp(max=1)
        self.gamma[worst] = 1 - change(1 - self.gamma[worst]).clamp(0.003, 0.5)

    def learn(self, r, then, live=None):
        a = self.a
        good = torch.stack([r.clamp(min=0), (-r).clamp(min=0)], 1)
        self.most = torch.maximum(self.most * (1 - a.forget), good.sum(1) / (1 - self.gamma) ** 0.5)
        now = good / self.most[:, None]
        news = torch.zeros(self.G, 1)
        if a.curious:  # surprise about good and bad, beyond the usual one here
            phi, act = self.told
            miss = (now + self.gamma[:, None] * then[:, 1:3] - self.old[:, 1:3]).abs().sum(1)
            more = miss - (self.U[self.I, act] * phi).sum(1)
            self.U[self.I, act] += a.bored * (more / (1 + phi.pow(2).sum(1)))[:, None] * phi
            news = more.clamp(min=0)[:, None] * (1 - self.gamma[:, None])
        true = torch.cat([now, news], 1) + self.gamma[:, None] * then[:, 1:]
        true = true / true.sum(1, keepdim=True).clamp(min=1)
        d = torch.cat([1 - true.sum(1, keepdim=True), true], 1) - self.old  # (G, 3)
        # the step: inputs that are rarely on say more, so they move further; the step as a whole has the size of the error
        e = self.eW / (self.use + 1 / max(self.seen, 1))[:, None] ** a.even
        step = self.rate / (1e-6 + (e * self.eW).sum((1, 2)))
        step = step if live is None else step * live
        self.W += torch.einsum("g,gk,gad->gakd", step, d, e)
        if a.features:
            self.F += torch.einsum("g,gk,gkhc->ghc", step, d, self.eF)


OWN = ("past", "old", "told", "eW", "eF", "whim", "move", "use", "seen")  # what belongs to a stream of frames, not to what was learned


def practice(args, core, world, scene, see, x, f, last):
    """Go on in the head for a few steps from here, learning from them as if they were real. --true 1: in a copy of the real world."""
    kept, eyes, twin = {k: v.clone() if torch.is_tensor(v) else v for k, v in vars(core).items() if k in OWN}, copy.copy(see), copy.copy(world)
    if not scene:
        for k, v in vars(world).items():  # steps make new tensors, except in what a game draws on
            if torch.is_tensor(v):
                setattr(twin, k, v.clone())
    core.eW.zero_(), core.eF.zero_()
    core.old, q, live = None, None, torch.ones(core.G)
    for _ in range(args.dream):
        a = core.step(x, q, live)
        if q is not None:
            live = live * (q == 0)
        if scene:
            at = scene.find(f, last, a)
            p, q = scene.next(at), scene.pay(at)[0]
            new = (p > 0.5).float()
            f, last = new, f
        else:
            new, q = twin.step(a)
        x = eyes(new)
    core.step(x, q, live)
    vars(core).update(kept)


def run(job):
    args, name = job
    torch.set_num_threads(1)
    gen, start, G = torch.Generator().manual_seed(args.seed), time.time(), args.seeds
    pixels, got, r = name in GAMES, torch.zeros(4, G), None
    world = GAMES[name](G, gen) if pixels else World(name, G, gen)
    low, best = SCORES[name] if pixels else (0.0, world.best)
    see = (Pairs(world.channels, world.blank().shape[-1], args) if args.pairs else lambda f: f.flatten(1)) if pixels else lambda f: ((f + 1) / 2).clamp(0, 1)
    x = see(world.see())
    raw = world.see().flatten(1).shape[1]
    core = Core(args, G, raw, x.shape[1] - raw, world.actions if pixels else ACTIONS, gen)
    scene = Scene(G, world.channels, world.blank().shape[-1], core.A, gen, args.doubt) if args.dream and pixels and not args.true else None
    f, paid, wrong = world.see(), [], []
    last = f
    for t in range(args.steps):
        a = core.step(x, r)
        new, r = world.step(a)
        if scene:
            at = scene.find(f, last, a)
            wrong.append((((scene.next(at) > 0.5) != (new > 0)).flatten(1).any(1)).float().mean())
            paid.append(torch.stack([r, scene.pay(at)[0]]))
            scene.learn(at, new, r)
        x, f, last = see(new), new, f
        got[4 * t // args.steps] += r
        core.fit.lerp_(r, 0.002)
        if args.dream:
            practice(args, core, world, scene, see, x, f, last)
        if args.evolve and t % args.evolve == args.evolve - 1:
            core.select()
    if scene:
        (real, say), quarter = torch.stack(paid)[-args.steps // 4:].transpose(0, 1).flatten(1), lambda v: [round(q.mean().item(), 2) for q in torch.stack(v).chunk(4)]
        print(f"{name:8} wrong frames {quarter(wrong)}  expected", {v: round(say[real == v].mean().item(), 2) for v in (-1, 0, 1) if (real == v).any()}, "false alarms", round((say[real == 0].abs() > 0.3).float().mean().item(), 4))
    traits = {k: round(getattr(core, k).median().item(), 3) for k in ("rate", "explore", "curious", "lam", "gamma")}
    return dict(world=name, traits=traits, seconds=round(time.time() - start, 1), score=((got / (args.steps // 4) - low) / (best - low)).tolist())


def parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name, v in dict(seeds=24, steps=10000, seed=0, features=48, pairs=2, dream=0, true=0, evolve=0, jobs=8).items():
        p.add_argument("--" + name, type=int, default=v)
    for name, v in dict(rate=2.0, lam=0.8, gamma=0.9, whim=0.05, hold=0.7, curious=1, bored=0.1, even=1, doubt=1, spread=0,
            forget=1e-4).items():
        p.add_argument("--" + name, type=float, default=v)
    p.add_argument("--fades", default="0.5,0.8")
    p.add_argument("--in", dest="names", nargs="*", default=list(WORLDS))
    p.add_argument("--save", default="")
    return p


def main():
    args = parser().parse_args()
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(run, [(args, w) for w in args.names]))
    mean = lambda q: sum(q) / len(q)
    for i in (0, 1, 3):
        print(f"quarter {i + 1} ", " ".join(f"{r['world'][:6]:>6} {mean(r['score'][i]):4.2f}" for r in rows), f"  mean {mean([mean(r['score'][i]) for r in rows]):.3f}")
    print("worst     ", " ".join(f"{'':6} {min(r['score'][3]):4.2f}" for r in rows), f"  longest {max(r['seconds'] for r in rows)}s", flush=True)
    if args.evolve:
        for r in rows:
            print(r["world"], r["traits"])
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(command=" ".join(sys.argv), rows=rows), f)


if __name__ == "__main__":
    main()
