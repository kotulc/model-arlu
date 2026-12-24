"""Answers over the flow medium. The medium's nodes see (flow.py) and recognize (codes.py) without a teacher; a reader
turns that into votes for each answer to a question about the whole scene, and adds up the votes of all nodes. Every node
has its own weights. What it learns from is the error of the sum (one per answer, sent to all), by the delta rule, one pass.
Questions about single nodes are answered by match.py.
Two readers learn side by side, one of the codes and one of what the nodes see; the one that guessed best before being told
answers. No forecast is made or trained.
Usage: python reader.py sound|digits [--inputs codes seen random raw] ... ; prints the test accuracy.
Controls: raw is the plain input, random as many random features of it as there are codes."""
import json
import time

import torch
from torch.nn.functional import one_hot

import digits
import flow as fl
import sound
from codes import Codes


class Reader:
    """Softmax regression per seed group, for inputs (R, D) in any units."""

    def __init__(self, args, size, answers):
        self.args, self.W = args, torch.zeros(args.seeds, size, answers, device=args.device)
        self.hits, self.told = 0, 0  # right guesses before being told, per seed group, later ones counting more

    def split(self, s):
        s = s.reshape(self.args.seeds, -1, s.shape[-1])
        return s / (s.norm(dim=2, keepdim=True) + 1e-6)

    def say(self, s):
        """Log shares (seed groups, runs, answers)."""
        return (self.split(s) @ self.W).log_softmax(2)

    def judge(self, said, truth):
        """Count a batch of guesses made before the truth was told; the n-th batch counts n times."""
        self.told += 1
        self.hits = self.hits + self.told * (said.argmax(2) == truth.view(self.args.seeds, -1)).float().sum(1)

    def learn(self, s, truth):
        """The delta rule; each input's step divided by its use over the batch."""
        p, truth = self.say(s), truth.view(self.args.seeds, -1)
        e, s = one_hot(truth, p.shape[2]) - p.exp(), self.split(s)
        self.W += self.args.rate * s.transpose(1, 2) @ e / (s.pow(2).sum(1)[:, :, None] + 1)


class Eyes:
    """What the medium's nodes see and recognize, at every level. Nothing is forecast."""

    def __init__(self, args, graph):
        self.args, self.net, self.levels = args, fl.Medium(args, graph), []
        level = self.net.top
        while level:
            self.levels.append((level, Codes(args, level.g)))
            level = level.up and level.up[0]

    def look(self, mem, learn):
        """Per level: codes and observations, (R, D, N) each."""
        out = []
        for level, codes in self.levels:
            own, mem = mem if level.up else (mem, None)
            obs, act = level.observe((*own[:-1], 0 * own[-1]))  # there is no last forecast to read
            out.append((codes.read(obs, act, learn), obs))
        return out

    def watch(self, clips, learn=False):
        """Clips (R, steps, N) -> the scene as the readers get it: all nodes' codes, and what the finest nodes see, summed
        over the clip."""
        mem, codes, seen = self.net.start(torch.zeros_like(clips[:, :1])), 0, 0
        for x in clips.unbind(1):
            mem = self.net.see(mem, x[:, None])
            views = self.look(mem, learn)
            codes = codes + torch.cat([c.flatten(1) for c, _ in views], 1)
            seen = seen + views[0][1].flatten(1)
        return dict(codes=codes, seen=seen)


def pick(readers, says):
    """Per seed group, the answers (G, runs) of the reader that guessed best while learning."""
    best = torch.stack([r.hits for r in readers.values()]).argmax(0)
    said = torch.stack([says[k].argmax(2) for k in readers])
    return said[best, torch.arange(len(best), device=best.device)], [list(readers)[b] for b in best.tolist()]


def run(args):
    """Sound or digits: (accuracy per input and picked, per seed group), the inputs picked."""
    if args.task == "sound":
        (x, y), (xt, yt), graph = *sound.load(args.device), sound.line(32, args.device)
    else:
        (x, y), (xt, yt) = digits.mnist("train", args.device), digits.mnist("test", args.device)
        x, y, xt, yt, graph = x[:args.images, None], y[:args.images], xt[:2000, None], yt[:2000], fl.grid(28, args.device)
    eyes, readers, mean = Eyes(args, graph), {}, x.flatten(1).mean(0)
    size = sum(level.g.N for level, _ in eyes.levels) * args.depth * args.protos
    gen = torch.Generator(args.device).manual_seed(args.seed)
    mix = torch.randn(len(mean), size * ("random" in args.inputs), generator=gen, device=args.device)

    def inputs(clips, learn=False):
        raw = clips.flatten(1)
        views = dict(raw=raw, random=torch.relu((raw - mean) @ mix))
        if {"codes", "seen"} & set(args.inputs):
            views.update(eyes.watch(clips, learn))
        return {k: views[k] for k in args.inputs}

    order = [sound.batches(len(x), args, args.seed + g) for g in range(args.seeds)]
    for i in torch.cat(order, 1).to(args.device):
        for k, s in inputs(x[i], True).items():
            reader = readers.setdefault(k, Reader(args, s.shape[1], 10))
            reader.judge(reader.say(s), y[i])
            reader.learn(s, y[i])
    right = []
    for c, t in zip(xt.split(100), yt.split(100)):
        says = {k: readers[k].say(s) for k, s in inputs(c.repeat(args.seeds, 1, 1)).items()}
        said, picked = pick(readers, says)
        right.append(torch.stack([v.argmax(2) == t for v in says.values()] + [said == t]))
    return torch.cat(right, 2).float().mean(2), picked


def parser():
    p = fl.parser()
    p.set_defaults(seeds=2, grow=0)  # nothing is forecast, so nothing can be on trial
    p.add_argument("task", choices=["sound", "digits"])
    p.add_argument("--inputs", nargs="+", choices=["codes", "seen", "random", "raw"], default=["codes", "seen"])
    p.add_argument("--depth", type=int, default=3, help="layers of codes")
    p.add_argument("--protos", type=int, default=128, help="most samples a layer keeps")
    p.add_argument("--images", type=int, default=6400, help="digits: training images")
    p.add_argument("--passes", type=int, default=1, help="times through the training examples")
    return p


@torch.no_grad()
def main():
    args, start = parser().parse_args(), time.time()
    args.colors = 1
    acc, picked = run(args)
    row = {k: [round(a, 3) for a in v] for k, v in zip(args.inputs + ["acc"], acc.tolist())}
    mean = round(acc[-1].mean().item(), 3)
    print(json.dumps(dict(domain=args.task, kind="reader", **dict(row, acc=mean, each=row["acc"]), picked=picked,
        seconds=round(time.time() - start))), flush=True)


if __name__ == "__main__":
    main()
