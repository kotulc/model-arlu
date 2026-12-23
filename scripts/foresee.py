"""Self-checked questions: a two-step lookup learned from questions whose answers are only seen later.
The world of ask.py, one fresh example after another (--runs at a time). Every node guesses the answer to each of its
questions; a guess is checked only when the world shows the answer (--seen: how often). Where it shows (--worlds):
 sense  every node has --senses inputs that show something after it has guessed: six show a relation of the world (field C
        of the node whose field A equals my field B), one of them the halfway fact, and the rest noise. Its questions are
        "what will this input show?", one for each.
 skill  the nodes never see it. The last node is at times asked one-step questions, of 9 kinds, and sees the answers. The
        rule learned there is shared, so every node applies it to itself.
 never  as sense, but no input shows the halfway fact (control).
All questions are asked at once: choosing among them (as in ask.py) only filled the places with the slightly useful.
Usage: python foresee.py [--worlds ...] [--puzzles ...] [--seen P] [--flip P] [--seeds N] [--save FILE]"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import torch
from torch.nn.functional import one_hot

from ask import FIELDS, Match, N, PUZZLES, W, draw, truth


WORLDS = ("sense", "skill", "never")


def questions(args, world, useful, g):
    """Relations (A, B, C), or None for noise."""
    if world == "skill":
        return [(a, 2, c) for a in range(FIELDS) for c in range(FIELDS)]
    others = [(a, b, c) for a in range(FIELDS) for b in range(FIELDS) for c in range(FIELDS) if (a, b, c) != useful]
    some = [others[i] for i in torch.randperm(26, generator=g)[:6]]
    return ([useful] + some[:5] if world == "sense" else some) + [None] * (args.senses - 6)


def shown(args, world, asks, F, g):
    """What the world shows of the answers: (R, N + 1, questions), -1 where nothing is seen."""
    Y = truth(F, [q or (0, 0, 0) for q in asks])
    noise = torch.randint(0, W, Y.shape, generator=g)
    Y = torch.where(torch.tensor([q is None for q in asks]), noise, Y)
    Y = torch.where((torch.rand(Y.shape, generator=g) < args.flip) & (Y >= 0), noise, Y)
    Y[torch.rand(Y.shape, generator=g) >= args.seen] = -1
    Y[:, slice(N) if world == "skill" else N] = -1  # skill: only the last node is asked; else only the others see
    return Y


def run(job):
    """Learn on one stream, then the share right on 1000 others."""
    args, world, puzzle, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g, say = torch.Generator().manual_seed(seed), PUZZLES[puzzle]
    asks = questions(args, world, (0, 2, say), g)
    heads, last = Match(len(asks)), Match(1, len(asks) * W)
    params = [*heads.parameters(), *last.parameters()]
    for v in params:
        torch.nn.init.normal_(v, 0, 0.01)

    def answer(F):
        """What every node says to each question, and the last node's answer, read from that; no error passes between."""
        x = one_hot(F + 1, W + 1)[..., 1:].float().flatten(2)
        said = heads(x, x, x)
        return said, last(x[:, N:], x, torch.cat([x, said.detach().flatten(2)], 2))[:, 0, 0]

    cost = lambda p, y: -torch.log(p.gather(-1, y[..., None])[..., 0] + 1e-6)
    for _ in range(args.steps):
        F, y = draw(args.runs, say, g)
        y = torch.where(torch.rand(args.runs, generator=g) < args.flip, torch.randint(0, W, y.shape, generator=g), y)
        (said, p), Y = answer(F), shown(args, world, asks, F, g)
        seen = Y >= 0
        own = (cost(said, Y.clamp(min=0)) * seen).sum((0, 1)) / seen.sum((0, 1)).clamp(min=1)
        (cost(p, y).mean() + own.sum()).backward()
        with torch.no_grad():
            for v in params:
                v -= args.lr * v.grad
                v.grad = None
    with torch.no_grad():
        F, y = draw(1000, say, g)
        return (answer(F)[1].argmax(1) == y).float().mean().item()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--worlds", nargs="*", default=WORLDS, choices=WORLDS)
    p.add_argument("--puzzles", nargs="*", default=list(PUZZLES), choices=list(PUZZLES))
    p.add_argument("--seen", type=float, default=0.3, help="how often the world shows an answer")
    p.add_argument("--flip", type=float, default=0.0, help="share of shown answers replaced by random ones while learning")
    p.add_argument("--seeds", type=int, default=6)
    p.add_argument("--first", type=int, default=0, help="the first seed")
    p.add_argument("--senses", type=int, default=9, help="questions per node; all but six are noise")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--runs", type=int, default=1, help="examples a step")
    p.add_argument("--lr", type=float, default=0.3)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--save", default="")
    args = p.parse_args()
    jobs = [(args, w, q, args.first + s) for w in args.worlds for q in args.puzzles for s in range(args.seeds)]
    with ProcessPoolExecutor(args.jobs) as ex:
        out = list(ex.map(run, jobs))
    rows = [dict(world=w, puzzle=q, seed=s, score=round(a, 3)) for (_, w, q, s), a in zip(jobs, out)]
    for w in args.worlds:
        for q in args.puzzles:
            c = [v for v in rows if (v["world"], v["puzzle"]) == (w, q)]
            print(f"{w:6}{q:6}{sum(v['score'] for v in c) / len(c):5.2f}  {sum(v['score'] >= 0.95 for v in c)}/{len(c)}  "
                + " ".join(f"{v['score']:.2f}" for v in c), flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(options={k: v for k, v in vars(args).items() if k not in ("jobs", "save")}, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
