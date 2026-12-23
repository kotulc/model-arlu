"""When to stop: can a node tell by itself that it has thought long enough?
Ten nodes hold a key and either a value (three of them, the ends) or the key of a next node; links never loop. A last node
names a key and is asked for the value at the end of that chain; nobody says how long it is. The shared match of depth.py
runs round after round, and the last node answers when its rule says stop, or after round --most.
Rules: told (the chain's length is given), most (always --most rounds), settled (the answer moved by less than --still
since the last round), sure (the leading answer has a share of --lead or more).
 knows: every node can also say "don't know", and starts with it. Stop once that no longer leads. When the world shows
 the answer, the last round is taught it, and each round before too if its best guess was right, else to say "don't
 know"; the last round counts as much as all others together. No threshold.
Teaching (--teach; not for knows): own (the answer given at the stop), all (the answer after every round), last (after round --most).
--crisp 1: nodes pass on only their leading answer, not its share, so doubt neither fades nor grows from round to round.
Learned on short chains (a next is any node nearer an end), also scored on long ones (a next is the one just before), and on long
ones whose ends hold nothing: how often is an answer given anyway ("made up")? --flip: share of wrong truths in learning.
Usage: python stop.py [--rules ...] [--teach ...] [--seeds N] [--save FILE]"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import torch
from torch.nn.functional import one_hot

from depth import N, VALUES


ENDS, RULES = 3, ("told", "most", "settled", "sure", "knows")


def draw(R, long, g):
    """What the nodes hold (R, N + 1, 2 * N + VALUES), the truth (R,) and the chain's length (R,), 1 for an end."""
    i, key = torch.arange(R), torch.rand(R, N, generator=g).argsort(1)
    x, val = torch.zeros(R, N + 1, 2 * N + VALUES), torch.randint(0, VALUES, (R, N), generator=g)
    size = torch.ones(R, N, dtype=torch.long)
    x[:, :N, :N] = one_hot(key, N).float()
    for n in range(N):  # ends first; every later node looks at an earlier one
        if n < ENDS:
            x[i, n, 2 * N + val[:, n]] = 1
            continue
        to = torch.full((R,), n - 1) if long else torch.randint(0, n, (R,), generator=g)
        x[i, n, N + key[i, to]] = 1
        val[:, n], size[:, n] = val[i, to], size[i, to] + 1
    q = torch.randint(0, N, (R,), generator=g)
    x[i, N, N + key[i, q]] = 1
    return x, val[i, q], size[i, q]


def answers(look, take, x, rounds, crisp):
    """The last node's answer after each round (rounds, R, take's width); no error passes from one round to the last."""
    Z = take.shape[1]
    said, out = x.new_zeros(*x.shape[:2], Z), []
    said[..., VALUES:] = 1  # "don't know", where a node can say it
    share = (x @ look @ x.transpose(1, 2)).softmax(2)
    for _ in range(rounds):
        p = share @ (torch.cat([x, said], 2) @ take).softmax(2)
        out.append(p[:, N])
        said = one_hot(p.argmax(2), Z).float() if crisp else p.detach()
    return torch.stack(out)


def halt(args, rule, P, size):
    """The round (R,), from 0, whose answer is given; P (rounds, R, VALUES): the last node's answers."""
    if rule in ("told", "most"):
        return size - 1 if rule == "told" else torch.full_like(size, args.most - 1)
    done = P.argmax(2) < VALUES if rule == "knows" else P.amax(2) >= args.lead
    if rule == "settled":
        done = torch.cat([torch.zeros_like(done[:1]), (P[1:] - P[:-1]).abs().amax(2) < args.still])
    done[-1] = True
    return done.long().argmax(0)


def run(job):
    """Learn on short chains; returns, for short and long ones, the share right, rounds used, and share right by length."""
    args, rule, teach, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g, C, Z = torch.Generator().manual_seed(seed), 2 * N + VALUES, VALUES + (rule == "knows")
    look = torch.nn.Parameter(0.01 * torch.randn(C, C))
    take = torch.nn.Parameter(0.01 * torch.randn(C + Z, Z))
    for _ in range(args.steps):
        x, y, size = draw(args.runs, False, g)
        y = torch.where(torch.rand(args.runs, generator=g) < args.flip, torch.randint(0, VALUES, (args.runs,), generator=g), y)
        P, goal = answers(look, take, x, args.most, args.crisp), y.expand(args.most, -1)
        if rule == "knows":
            goal = torch.where(P[..., :VALUES].argmax(2) == y, goal, VALUES)
            goal[-1] = y
        cost = -torch.log(P.gather(2, goal[..., None])[..., 0] + 1e-6)
        at = halt(args, rule, P.detach(), size)
        cost = dict(knows=lambda: (cost[-1].mean() + cost[:-1].mean()) / 2, all=lambda: cost.mean(), last=lambda: cost[-1].mean(), own=lambda: cost.gather(0, at[None]).mean())["knows" if rule == "knows" else teach]()
        cost.backward()
        with torch.no_grad():
            for v in (look, take):
                v -= args.lr * v.grad
                v.grad = None
    out = []
    with torch.no_grad():
        for long in (False, True):
            x, y, size = draw(2000, long, g)
            P = answers(look, take, x, args.most, args.crisp)
            at = halt(args, rule, P, size)
            right = (P[at, torch.arange(2000), :VALUES].argmax(1) == y).float()
            by = [round(right[size == k].mean().item(), 3) if (size == k).any() else None for k in range(1, N - ENDS + 2)]
            out.append(dict(right=round(right.mean().item(), 3), rounds=(at + 1).float().mean().item(),
                needed=size.float().mean().item(), by=by))
        x[:, :, 2 * N:] = 0
        P = answers(look, take, x, args.most, args.crisp)
        halted = P.argmax(2) < VALUES if rule == "knows" else P.amax(2) >= args.lead
        out[1]["made_up"] = halted.any(0).float().mean().item()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rules", nargs="*", default=RULES, choices=RULES)
    p.add_argument("--teach", nargs="*", default=["own"], choices=["own", "all", "last"])
    p.add_argument("--most", type=int, default=10, help="most rounds")
    p.add_argument("--still", type=float, default=0.05)
    p.add_argument("--lead", type=float, default=0.8)
    p.add_argument("--flip", type=float, default=0.0)
    p.add_argument("--crisp", type=int, default=0)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--first", type=int, default=0, help="the first seed")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--runs", type=int, default=16, help="examples a step")
    p.add_argument("--lr", type=float, default=2.0)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--save", default="")
    args = p.parse_args()
    keys = [(r, t) for t in args.teach for r in args.rules]
    jobs = [(args, *k, args.first + s) for k in keys for s in range(args.seeds)]
    with ProcessPoolExecutor(args.jobs) as ex:
        out = list(ex.map(run, jobs))
    rows = [dict(rule=r, teach=t, seed=s, short=a, long=b) for (_, r, t, s), (a, b) in zip(jobs, out)]
    for r, t in keys:
        for kind in ("short", "long"):
            c = [v[kind] for v in rows if (v["rule"], v["teach"]) == (r, t)]
            mean = lambda k: sum(v[k] for v in c) / len(c)
            by = [[v for v in b if v is not None] for b in zip(*(v["by"] for v in c))]
            print(f"{r:8}{t:5}{kind:6}{mean('right'):5.2f}  rounds {mean('rounds'):4.1f} of {mean('needed'):.1f}  by length "
                + " ".join(f"{sum(b) / len(b):.2f}" if b else "  - " for b in by) + "   seeds " + " ".join(f"{v['right']:.2f}" for v in c) + (f"   made up {mean('made_up'):.2f}" if kind == "long" else ""), flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(options={k: v for k, v in vars(args).items() if k not in ("jobs", "save")}, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
