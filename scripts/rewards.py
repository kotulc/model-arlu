"""Reward as a forecast: how much good and how much bad follows each action, while a fixed policy acts in a tiny world (worlds.py).
Three nodes, one per action, each shown the frame and which action it stands for. A node starts with neutral ink and answers in three
colors, good, bad and the rest, as shares of the largest amount met so far. Shares, not the leading color: the unit's error is
lowest where the forecast is the mean of the truths.
Truth, for the action that was done: the reward, plus GAMMA times what the next action's node says now, by the averaged maps.
Every life is a model of its own, learning from one stream. Score: the share of the exact values' variation that is explained, on
later frames of the same life with learning off; the exact values come from the rules of the world.
--table 1: a table of place and action instead, told the exact place; the best to hope for.
Usage: python rewards.py [--in walk trap casino] [--seeds LIVES] [--steps N], and every option of unit.py."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch

import unit
from worlds import ACTIONS, INPUTS, World

GAMMA = 0.9
POLICY = torch.tensor([0.25, 0.5, 0.25])  # left, right, stay
STEP = ("tape", "notes", "last", "moved", "above")  # what a level keeps of its last step


def exact(name):
    """Mean good and bad after each action at each place (L, ACTIONS, 2), if POLICY goes on, by the rules of the world."""
    w = World(name, 1, torch.Generator())
    L = w.L
    right, left = torch.zeros(L, 2), torch.zeros(L, 2)
    pay = dict(walk=([0, 0], [1, 0]), trap=([0, 1], [1, 0]), casino=([0.5, 0.5], [0.5, 0]))[name]
    left[0], right[-1] = torch.tensor(pay[0], dtype=torch.float), torch.tensor(pay[1], dtype=torch.float)
    to = (torch.arange(L)[:, None] + torch.tensor([-1, 1, 0])).clamp(0, L - 1)
    ends = (to == L - 1) | (to == 0) & (name != "walk")
    Q = torch.zeros(L, ACTIONS, 2)
    for _ in range(500):
        V = (Q * POLICY[None, :, None]).sum(1)
        Q = (left + right)[to] + GAMMA * V[torch.where(ends, w.start, to)]
    return Q


class Lives:
    """G units, each with its own life."""

    def __init__(self, args):
        self.args, self.G = args, args.seeds
        self.net = unit.Unit(args, unit.Links(torch.zeros(1, ACTIONS, ACTIONS)), INPUTS + ACTIONS, 3)
        self.cap, self.age = args.slow, 0
        self.most, self.mem, self.kept = torch.full((self.G,), 1e-6), None, None
        self.ink = torch.tensor([1.0, 0, 0])[None, :, None].expand(self.G, 3, ACTIONS)
        self.mark = torch.eye(ACTIONS).expand(self.G, -1, -1)

    def steady(self, x):
        """What the averaged maps say to the same frame; leaves no trace."""
        top, mem = self.net.top, self.mem
        kept, self.mem = dict(vars(top)), self.before
        top.maps = top.slow
        with torch.no_grad():
            out = self.say(x, None)
        vars(top).update(kept)
        self.mem = mem
        return out

    def say(self, x, pos):
        """Good and bad after each action (G, ACTIONS, 2), for frames x (G, INPUTS)."""
        x = ((x + 1) / 2).clamp(0, 1)[:, :, None].expand(-1, -1, ACTIONS)
        x = torch.cat([x, self.mark], 1)
        self.mem = self.net.start(0 * x, self.ink) if self.mem is None else self.mem
        self.before = self.mem
        self.mem = self.net.see(self.mem, x, self.ink)
        out, self.mem, _ = self.net.step(self.mem[:-1] + (self.ink,))
        return out.detach()[:, 1:].transpose(1, 2) * self.most[:, None, None]

    def hold(self):
        """Keep the last step, to be taught once the next one is known."""
        self.kept = {k: vars(self.net.top)[k] for k in STEP}

    def learn(self, a, y):
        """The kept step should have said y (G, 2) for action a (G,)."""
        top = self.net.top
        now = {k: vars(top)[k] for k in STEP}
        self.most = torch.maximum(self.most * (1 - self.args.forget), y.sum(1))
        share, true = y / self.most[:, None], torch.full((self.G, 3, ACTIONS), torch.nan)
        true[torch.arange(self.G), :, a] = torch.cat([1 - share.sum(1, keepdim=True), share], 1)
        vars(top).update(self.kept)
        self.age += 1
        self.args.slow = min(self.cap, self.age / (self.age + self.args.ripe))
        self.net.learn(top.tape, None, true)
        vars(top).update(now)


class Table:
    """The same lessons for a table that is told the place."""

    def __init__(self, args):
        self.G = args.seeds
        self.Q, self.n = torch.zeros(self.G, 12, ACTIONS, 2), torch.zeros(self.G, 12, ACTIONS)

    def steady(self, x):
        return self.Q[torch.arange(self.G), self.pos].clone()

    def say(self, x, pos):
        self.pos = pos.clone()
        return self.Q[torch.arange(self.G), pos].clone()

    def hold(self):
        self.old = self.pos

    def learn(self, a, y):
        at = torch.arange(self.G), self.old, a
        self.n[at] += 1
        self.Q[at] += (y - self.Q[at]) / self.n[at][:, None] ** 0.6


def run(job):
    """All lives in one world: learn, and at each quarter a test."""
    args, name = job
    torch.set_num_threads(1)
    gen, start, lives = torch.Generator().manual_seed(args.seed), time.time(), torch.arange(args.seeds)
    world, model, Q, rows = World(name, args.seeds, gen), (Table if args.table else Lives)(args), exact(name), []
    draw = lambda: torch.multinomial(POLICY, args.seeds, True, generator=gen)
    x = world.see()
    for quarter in range(4):
        with torch.enable_grad():
            says, a = model.say(x, world.pos), draw()
            for _ in range(args.steps // 4):
                model.hold()
                x, r = world.step(a)
                says, b = model.say(x, world.pos), draw()
                if args.steady:
                    says = model.steady(x)
                model.learn(a, torch.stack([r.clamp(min=0), (-r).clamp(min=0)], 1) + GAMMA * says[lives, b])
                a = b
        said, true = [], []
        with torch.no_grad():
            for _ in range(args.test):
                now = model.say(x, world.pos)
                said.append(torch.stack([now, model.steady(x)]))
                true.append(Q[world.pos])
                x, _ = world.step(draw())
            model.say(x, world.pos)
        said, true = torch.stack(said, 1)[args.steady], torch.stack(true)  # (T, G, ACTIONS, 2)
        score = lambda s, t: 1 - ((s - t) ** 2 * POLICY).sum((0, 2)) / ((t - (t * POLICY).sum(2).mean(0)[None, :, None]) ** 2 * POLICY).sum((0, 2))
        value = lambda v: v[..., 0] - v[..., 1]
        row = dict(value=score(value(said), value(true)), good=score(said[..., 0], true[..., 0]))
        if name != "walk":
            row["bad"] = score(said[..., 1], true[..., 1])
        right = (value(said).argmax(2) == value(true).argmax(2)).float().mean(0)  # is the best action the best?
        if not args.table:
            row["rate"] = model.net.pace.rate
        rows.append({k: [round(u, 3) for u in v.tolist()] for k, v in dict(row, best=right).items()})
    return dict(world=name, seconds=round(time.time() - start), quarters=rows)


def parser():
    p = unit.parser()
    p.set_defaults(seeds=24, steps=10000, device="cpu", grow=0, copies=0, tally=0,
        rounds=1, slots=1, pace=0, floor=1e-4, slow=0.9995)
    p.add_argument("--ripe", type=int, default=10, help="the averaged maps look back over 1 / RIPE of the life so far, up to --slow")
    p.add_argument("--forget", type=float, default=1e-4, help="how fast the largest amount met fades; when it moves, so do all forecasts")
    p.add_argument("--steady", type=int, default=1, help="1: the averaged maps answer, and say what comes next in the truths; 0: the newest ones")
    p.add_argument("--table", type=int, default=0, help="1: a table told the place, instead of the unit")
    p.add_argument("--save", default="")
    return p


def main():
    p = parser()
    p.set_defaults(test=300)
    p.add_argument("--in", dest="names", nargs="*", default=["walk", "trap", "casino"])
    args, rows = p.parse_args(), []
    with ProcessPoolExecutor(3) as ex:
        for row in ex.map(run, [(args, w) for w in args.names]):
            rows.append(row)
            for i, q in enumerate(row["quarters"]):
                print(f"{row['world']:7} {(i + 1) * args.steps // 4:6} ", "  ".join(f"{k} {sum(v) / len(v):.3f} (worst {min(v):.2f})" for k, v in q.items()), f"  {row['seconds']}s" * (i == 3), flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(command=" ".join(sys.argv), rows=rows), f)


if __name__ == "__main__":
    main()
