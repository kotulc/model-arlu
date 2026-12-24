"""How well can any method do on majority on a ring, with only neighbors to ask and a few rounds?
Bounds without learning:
 seen     the best guess from the nodes within r links, all counted exactly
 average  each round a node's value becomes a weighted mean of its own and its neighbors', the best weight chosen
Learned: a large network of its own for every round (or one shared by all), so that size is not the limit. A node reads its
own and its neighbors' inputs and last answers, and answers with one number, its share for "most are on".
 --learn local  every round is taught the truth, no error passes between rounds; bp: errors pass back through the rounds
 --older 1      a node also remembers what it answered the round before the last, enough to subtract what both neighbors
                counted twice
Usage: python ceiling.py [--rounds 8] [--seeds N]"""
import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from math import comb

import torch

from survey import majority


def score(guess, y):
    """Share right, balanced over the two answers."""
    return torch.stack([(guess == c)[y == c].float().mean() for c in (0, 1)]).mean().item()


def seen(N, r, grid=2000):
    """The balanced score of the best guess from 2r + 1 nodes: the more likely answer, each weighed by how rare it is."""
    n, share = min(2 * r + 1, N), 0.3 + 0.4 * (torch.arange(grid, dtype=torch.float64) + 0.5) / grid
    pmf = lambda m: torch.stack([comb(m, k) * share ** k * (1 - share) ** (m - k) for k in range(m + 1)])
    both = (pmf(n)[:, None] * pmf(N - n)[None]).mean(2)  # (on among the seen, on among the rest)
    most = torch.arange(n + 1)[:, None] + torch.arange(N - n + 1)[None] > N / 2
    yes, no = (both * most).sum(1), (both * ~most).sum(1)
    return (torch.maximum(yes / yes.sum(), no / no.sum()).sum() / 2).item()


def average(b, y, rounds):
    """The best score of plain averaging, over the weight a node gives itself."""
    best = 0
    for own in torch.linspace(0, 1, 41):
        v = b
        for _ in range(rounds):
            v = own * v + (1 - own) * (v.roll(1, 1) + v.roll(-1, 1)) / 2
        best = max(best, score((v > 0.5).long(), y))
    return best


class Net(torch.nn.Module):
    """One network per round, or one for all."""

    def __init__(self, args, shared, older):
        super().__init__()
        self.rounds, self.older = args.rounds, older
        make = lambda: torch.nn.Sequential(torch.nn.Linear(6 + older, args.width), torch.nn.ReLU(),
            torch.nn.Linear(args.width, args.width), torch.nn.ReLU(), torch.nn.Linear(args.width, 1))
        nets = [make() for _ in range(1 if shared else args.rounds)]
        self.nets = torch.nn.ModuleList(nets)

    def forward(self, b, learn):
        """The answers after every round, as log odds (rounds, R, N)."""
        near = lambda v: [v, v.roll(1, 1), v.roll(-1, 1)]
        said, before, out = torch.zeros_like(b), torch.zeros_like(b), []
        for r in range(self.rounds):
            parts = near(b) + near(said) + [before] * self.older
            out.append(self.nets[r % len(self.nets)](torch.stack(parts, 2))[..., 0])
            before, said = said, torch.tanh((out[-1].detach() if learn == "local" else out[-1]) / 4)
        return torch.stack(out)


def draw(args, runs, g):
    _, X, Y = majority(args, runs, g)
    return X[0, :, :, 1], Y[0]


def run(job):
    args, learn, shared, older, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = Net(args, shared, older)
    opt = torch.optim.Adam(net.parameters(), args.lr)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    for _ in range(args.steps):
        b, y = draw(args, args.runs, g)
        out = net(b, learn)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y.float().expand_as(out))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
    with torch.no_grad():
        b, y = draw(args, 4000, g)
        return [round(score((v > 0).long(), y), 3) for v in net(b, learn)]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--side", type=int, default=5, help="the ring has 3 times as many nodes")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--runs", type=int, default=64)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--save", default="")
    args = p.parse_args()
    b, y = draw(args, 20000, torch.Generator().manual_seed(1))
    rows = dict(seen=[round(seen(3 * args.side, r), 3) for r in range(1, args.rounds + 1)],
        average=[round(average(b, y, r), 3) for r in range(1, args.rounds + 1)])
    for k, v in rows.items():
        print(f"{k:28}", *(f"{x:.2f}" for x in v), flush=True)
    kinds = list(itertools.product(("local", "bp"), (1, 0), (0, 1)))
    jobs = [(args, *k, s) for k in kinds for s in range(args.seeds)]
    with ProcessPoolExecutor(args.jobs) as ex:
        done = list(ex.map(run, jobs))
    for i, (learn, shared, older) in enumerate(kinds):
        mine = done[i * args.seeds:(i + 1) * args.seeds]
        name = f"{learn} {'shared' if shared else 'per round'}{', older' if older else ''}"
        rows[name] = mine
        print(f"{name:28}", *(f"{sum(c) / len(c):.2f}" for c in zip(*mine)), "  last:", *(f"{m[-1]:.2f}" for m in mine), flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(options=vars(args), rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
