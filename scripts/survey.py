"""Survey: which parts does one shared unit need for which kind of problem?
Tiny problems on small graphs, each needing one ability, and one bare unit whose parts switch on by letter.
The unit reads its own and its neighbors' signals (a sum per edge type), makes features, and says an answer (softmax).
 r  rounds: hears its neighbors' answers and decides again, --rounds times
 k  keep: its own last answer (the truth while learning, where known) and last input
 m  match: looks at one linked node, chosen by content: what I ask for against what each neighbor shows
 w  weigh: every node also has a learned weight of its own for each linked node's input and answer (a reader)
 h  hidden: signals without a target, taught one hop back by the units that hear them
 t  traces: four fading averages of its input, against their usual level
Learning: local (no error passes through an answer, a round or a step; hidden signals: one hop), bp (backprop through
all rounds and steps, the last round taught), bpall (backprop, every round taught). All use Adam, so only credit differs.
Some problems come in pairs: only the final answer is taught (chase, row, spare0, recall), or every node also
has a one-step question of its own (asked, line, spare, held).
Who answers the spare nodes' questions (--teacher): truth (the true signal), local (only what is at hand: what the watched
node just showed or said, or the spare's own last answer; no truth is fed back in), copy (hard-wired, nothing learned).
Usage: python survey.py [--problems ...] [--parts rkmh ...] [--modes local bp] [--seeds N] ... ; prints a table."""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from os import environ

import torch
from torch.nn.functional import one_hot, relu


HIDDEN, FEATURES, FADE = 8, 48, 0.5 ** torch.arange(1.0, 5)[:, None]


def hot(v, n):
    return one_hot(v, n).float()


def ring(n):
    """Two edge types: the left and the right neighbor."""
    return torch.stack([torch.eye(n).roll(1, 1), torch.eye(n).roll(-1, 1)])


# Problems: (args, runs R, generator) -> links (K, N, N), inputs (T, R, N, C), truth (T, R, N) with -1 where unknown,
# and marks (T, R, N, D): what a node shows to those who look for it (its input, unless given)
def logic(args, R, g):
    """XOR of the two neighbors."""
    b = torch.randint(0, 2, (R, 3), generator=g)
    X, Y = hot(b, 2), torch.full((R, 3), -1)
    X[:, 1], Y[:, 1] = 0, b[:, 0] ^ b[:, 2]
    return ring(3), X[None], Y[None]


def rule(args, R, g, N=16):
    """The next state of cellular automaton 110: things appear and vanish."""
    b = torch.randint(0, 2, (R, N), generator=g)
    return ring(N), hot(b, 2)[None], (110 >> (4 * b.roll(1, 1) + 2 * b + b.roll(-1, 1)) & 1)[None]


def move(args, R, g, N=16, T=4):
    """The next frame of an object of one of 3 colors that moves left or right."""
    p, v, c = (torch.randint(0, n, (R,), generator=g) for n in (N, 2, 3))
    at = torch.stack([(p + (2 * v - 1) * t) % N for t in range(T + 1)])
    frames = torch.zeros(T + 1, R, N, dtype=torch.long).scatter_(2, at[:, :, None], (c + 1).expand(T + 1, R)[:, :, None])
    Y = frames[1:].clone()
    Y[0] = -1  # one frame does not show the direction
    return ring(N), hot(frames[:-1], 4), Y


def toggle(args, R, g, T=12):
    """Has the number of presses been odd?"""
    b = torch.randint(0, 2, (T, R), generator=g)
    X, Y = torch.zeros(T, R, 3, 2), torch.full((T, R, 3), -1)
    X[:, :, 0], Y[:, :, 1] = hot(b, 2), b.cumsum(0) % 2
    return ring(3), X, Y


def recall(args, R, g, taught=False):
    """A cue shown once, asked for 5 to --wait steps later. Taught: a spare node is asked what the cue node last showed."""
    T = args.wait + 1
    b, w, i = torch.randint(0, 2, (R,), generator=g), torch.randint(5, T, (R,), generator=g), torch.arange(R)
    X, Y, A = torch.zeros(T, R, 4, 3), torch.full((T, R, 4), -1), torch.zeros(2, 4, 4)
    X[0, i, 0, b], X[w, i, 2, 2], Y[w, i, 1] = 1, 1, b
    A[0, 1, 0], A[1, 1, 2], A[0, 3, 0], A[0, 1, 3] = 1, 1, 1, 1  # nodes: cue, answer, question, spare
    if taught:
        Y[:, :, 3] = b
    return A, X, Y


def held(args, R, g):
    return recall(args, R, g, True)


def reach(args, R, g):
    """Which open cells of a maze (--side) can be reached from the seed?"""
    n = args.side
    cell = torch.stack(torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij"), -1).view(-1, 2)
    A = ((cell[:, None] - cell[None]).abs().sum(2) == 1).float()
    wall, s = torch.rand(R, n * n, generator=g) < 0.4, torch.randint(0, n * n, (R,), generator=g)
    wall[torch.arange(R), s] = False
    on = hot(s, n * n) > 0
    for _ in range(n * n):
        on = on | ((on.float() @ A > 0) & ~wall)
    return A[None], torch.stack([(~wall).float(), wall.float(), hot(s, n * n)], 2)[None], on.long().masked_fill(wall, -1)[None]


def majority(args, R, g):
    """What do most nodes of the ring show? Every node must know."""
    N = 3 * args.side
    b = (torch.rand(R, N, generator=g) < 0.3 + 0.4 * torch.rand(R, 1, generator=g)).long()
    return ring(N), hot(b, 2)[None], (b.sum(1, keepdim=True) > N / 2).long().expand(R, N)[None]


def lookup(R, g, hops, taught, N=6, V=4):
    """N nodes with a key, a value and the key of a next node; the last node names a key and is asked for the value there
    (hops 1) or at that node's next (hops 2). Taught: every node is also asked for the value its own next names."""
    key, i = torch.rand(R, N, generator=g).argsort(1), torch.arange(R)
    val, nxt = torch.randint(0, V, (R, N), generator=g), torch.randint(0, N, (R, N), generator=g)
    q = torch.randint(0, N, (R,), generator=g)
    where = lambda k: (key[:, None] == k[:, :, None]).long().argmax(2)  # the nodes that hold keys k (R, any)
    X, Y = torch.zeros(R, N + 1, 2 * N + V), torch.full((R, N + 1), -1)
    X[:, :N] = torch.cat([hot(key, N), hot(val, V), hot(nxt, N)], 2)
    X[i, N, N + V + q] = 1
    at = where(q[:, None])
    at = where(nxt.gather(1, at)) if hops == 2 else at
    Y[:, N] = val.gather(1, at)[:, 0]
    if taught:
        Y[:, :N] = val.gather(1, where(nxt))
    return (1 - torch.eye(N + 1))[None], X[None], Y[None]


def match(args, R, g):
    return lookup(R, g, 1, False)


def chase(args, R, g):
    return lookup(R, g, 2, False)


def asked(args, R, g):
    return lookup(R, g, 2, True)


def line(args, R, g, T=14, taught=True):
    """The input --delay steps ago, on a row of nodes. Taught: each is asked what its left neighbor showed a step ago."""
    d, b = args.delay, torch.randint(0, 2, (T, R), generator=g)
    X, Y, A = torch.zeros(T, R, d + 1, 2), torch.full((T, R, d + 1), -1), torch.zeros(1, d + 1, d + 1)
    X[:, :, 0], A[0, range(1, d + 1), range(d)] = hot(b, 2), 1
    for i in range(1 if taught else d, d + 1):
        Y[i:, :, i] = b[:-i]
    return A, X, Y


def row(args, R, g):
    return line(args, R, g, taught=False)


def wires(args, M=16):
    """The node each spare watches: the input or an earlier spare, drawn at random (--wire)."""
    pick = torch.Generator().manual_seed(args.wire)
    return [int(torch.randint(0, i, (1,), generator=pick)) for i in range(1, M + 1)]


def spare(args, R, g, T=14, M=16, taught=True):
    """The input --delay steps ago, with M spare nodes wired at random (--wire): each is asked what one random node (the
    input or an earlier spare) showed a step ago. The last node must find out which spare to look at, by its mark."""
    N = M + 2
    d, b = args.delay, torch.randint(0, 2, (T, R), generator=g)
    X, Y, A = torch.zeros(T, R, N, 3), torch.full((T, R, N), -1), torch.zeros(2, N, N)
    X[:, :, 0, :2], X[:, :, -1, 2], A[1, -1, 1:-1] = hot(b, 2), 1, 1
    depth = [0]
    for i, j in enumerate(wires(args, M), 1):
        depth.append(depth[j] + 1)
        A[0, i, j] = 1
        if taught:
            Y[depth[i]:, :, i] = b[:-depth[i]]
    Y[d:, :, -1] = b[:-d]
    return A, X, Y, torch.eye(N).expand(T, R, N, N)


def spare0(args, R, g):
    return spare(args, R, g, taught=False)


PROBLEMS = {f.__name__: f for f in (logic, rule, move, toggle, recall, held, reach, majority, match, chase, asked, row, line, spare0, spare)}
FINAL = ("asked", "line", "spare", "spare0")  # scored on the last node only


def watched(args, name):
    """For --teacher local and copy: {spare: the node it watches}, and whether it holds what it saw (else: one step ago)."""
    pairs = dict(line=lambda: {i: i - 1 for i in range(1, args.delay)}, spare=lambda: dict(enumerate(wires(args), 1)),
        held=lambda: {3: 0})
    return (pairs[name](), name == "held") if name in pairs and args.teacher != "truth" else ({}, False)


class Unit(torch.nn.Module):
    """One unit, shared by all nodes. K edge types, C input channels, D mark channels, Z answers, N nodes."""

    def __init__(self, args, parts, mode, K, C, D, Z, N):
        super().__init__()
        self.args, self.parts, self.mode, self.Z = args, parts, mode, Z
        own = C + Z * ("r" in parts) + (Z + C) * ("k" in parts) + (C + Z) * ("m" in parts)
        own += 2 * HIDDEN * ("h" in parts) + 4 * C * ("t" in parts)
        S = own * (K + 1) + 1
        self.feature, self.answer = torch.nn.Linear(S, FEATURES), torch.nn.Linear(S + FEATURES, Z)
        self.hidden, self.alone = torch.nn.Linear(S + FEATURES, HIDDEN), torch.nn.Linear(S, 1)
        self.ask = torch.nn.Parameter(torch.zeros(C, D))  # what I hold against what others show
        self.take = torch.nn.Parameter(torch.zeros(C + Z, Z))  # what a source's input and answer say about mine
        self.weigh = torch.nn.Parameter(torch.zeros(N, N, C + Z, Z)) if "w" in parts else None
        torch.nn.init.zeros_(self.answer.weight)
        self.register_buffer("usual", torch.stack([torch.zeros(4, C), torch.ones(4, C)]))  # traces: mean, mean square

    def forward(self, A, X, marks, Y=None, rounds=1, watch=({}, False)):
        """Answers of the last round (T, R, N, Z), and with the truth Y the loss."""
        (T, R, N, C), Z, on = X.shape, self.Z, self.parts.__contains__
        cut = torch.Tensor.detach if self.mode == "local" else lambda v: v
        blank = lambda *s: X.new_zeros(R, N, *s)
        said, last, kept, trace, loss, out = blank(Z), blank(C), blank(HIDDEN), blank(4, C), 0, []
        near, linked = A.permute(2, 0, 1).reshape(N, -1), A.sum(0) > 0
        (pairs, hold), own_ways = watch, self.args.teacher != "truth"
        spares, sources = list(pairs), list(pairs.values())
        if pairs and Y is not None:
            Y = Y.clone()
        for t in range(T):
            x, y, h, pulled = X[t], blank(Z), blank(HIDDEN), blank(C + Z)
            trace = trace + FADE * (x[:, :, None] - trace)
            if on("t") and Y is not None:
                self.usual += 0.01 * (torch.stack([trace, trace ** 2]).mean((1, 2)) - self.usual)
            if pairs:  # what is at hand: ink in view (now, or a step ago), else an answer (its own, or the watched node's)
                ink, word = (X[t] if hold else last)[:, sources, :Z], said[:, spares if hold else sources]
                lit, told = ink.sum(2) > 0, word.sum(2) > 0
                hint = torch.where(lit, ink.argmax(2), word.argmax(2)).masked_fill(~lit & ~told, -1)
                if Y is not None:
                    Y[t][:, spares] = hint if self.args.teacher == "local" else -1
            for r in range(rounds if on("r") else 1):
                own = [x] + [y] * on("r") + [said, last] * on("k") + [pulled] * on("m") + [h, kept] * on("h")
                if on("t"):
                    own.append(((trace - self.usual[0]) / (self.usual[1] - self.usual[0] ** 2 + 1e-4).sqrt()).flatten(2))
                own = torch.cat(own, 2)
                heard = (own.transpose(1, 2).reshape(-1, N) @ near).view(R, own.shape[2], len(A), N).flatten(1, 2)
                s = torch.cat([own, heard.transpose(1, 2), torch.ones(R, N, 1)], 2)
                e = torch.cat([s, relu(self.feature(s))], 2)
                source = torch.cat([x, said if on("k") and r == 0 else y], 2)
                told = torch.einsum("rjc,ijcz->riz", source, self.weigh * linked[:, :, None, None]) if on("w") else 0
                p = (self.answer(e) + told).softmax(2)
                if on("m"):  # the answer is a mix: what each linked node suggests, and what I say alone
                    score = (x @ self.ask @ marks[t].transpose(1, 2)).masked_fill(~linked, -1e9)
                    P = torch.cat([score, self.alone(s)], 2).softmax(2)
                    p = P[:, :, :N] @ (source @ self.take).softmax(2) + P[:, :, N:] * p
                    pulled = cut(P[:, :, :N] @ source / (P[:, :, :N].sum(2, keepdim=True) + 1e-9))
                if pairs and self.args.teacher == "copy":
                    p = p.clone()
                    p[:, spares] = hot(hint.clamp(min=0), Z) * (hint >= 0)[:, :, None]
                known = Y is not None and Y[t] >= 0
                if Y is not None and known.any() and (self.mode != "bp" or r == rounds - 1 or not on("r")):
                    loss = loss - torch.log(p[known].gather(1, Y[t][known][:, None]) + 1e-6).mean()
                h, y = torch.tanh(self.hidden(cut(e))), cut(p)
            out.append(p)
            last, kept = x, h
            said = y if Y is None or own_ways else torch.where(known[:, :, None], hot(Y[t].clamp(min=0), Z), y)
        return torch.stack(out), loss


def run(args, name, parts, mode, seed):
    """Train on fresh examples, then the share of right answers, balanced over the answers, on 400 others.
    Tests run on the unit's own answers; --later rounds and --big sizes are used in tests only."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    draw = lambda R: (lambda A, X, Y, marks=None: (A, X, X if marks is None else marks, Y))(*PROBLEMS[name](args, R, g))
    A, X, marks, _ = draw(2)
    net = Unit(args, parts, mode, len(A), X.shape[3], marks.shape[3], 4 if name in ("move", "match", "chase", "asked") else 2, X.shape[2])
    if args.fixed:  # features and hidden signals stay as drawn; only the combination learns
        net.feature.requires_grad_(False), net.hidden.requires_grad_(False)
    opt = torch.optim.Adam([v for v in net.parameters() if v.requires_grad], args.lr)
    for _ in range(args.steps):
        _, loss = net(*draw(args.runs), args.rounds, watched(args, name))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
    args.side, args.wait = args.big or args.side, args.long or args.wait
    with torch.no_grad():
        A, X, marks, Y = draw(400)
        p = net(A, X, marks, None, args.rounds + args.later, watched(args, name))[0].argmax(3)
    right = p == Y
    if name in ("recall", "held"):
        p, Y, right = p[..., 1], Y[..., 1], right[..., 1]
    if name in FINAL:
        p, Y, right = p[..., -1], Y[..., -1], right[..., -1]
    if name == "move":  # overlap: places lit in the truth or the forecast
        return right[(Y > 0) | ((p > 0) & (Y == 0))].float().mean().item()
    return torch.stack([right[Y == c].float().mean() for c in range(net.Z)]).nanmean().item()


def launch(args, job):
    """One run as its own process with a time limit; returns its score, or NaN."""
    options = [f"--{k}={getattr(args, k)}" for k in ("steps", "runs", "rounds", "later", "side", "big", "delay", "wire", "wait", "long", "teacher", "fixed", "lr")]
    flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    env = dict(environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        out = subprocess.run([sys.executable, __file__, "--one", *map(str, job)] + options, capture_output=True, text=True,
            timeout=args.limit, env=env, creationflags=flags)
        return float(out.stdout)
    except (subprocess.TimeoutExpired, ValueError):
        return float("nan")


def parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--problems", nargs="*", default=list(PROBLEMS), choices=list(PROBLEMS))
    p.add_argument("--parts", nargs="*", default=["rkmh"], help="sets of parts; '-' for the bare unit")
    p.add_argument("--modes", nargs="*", default=["local"], choices=["local", "bp", "bpall"])
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--steps", type=int, default=600, help="training steps")
    p.add_argument("--runs", type=int, default=32, help="examples a step")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--later", type=int, default=0, help="extra rounds in tests")
    p.add_argument("--side", type=int, default=5, help="maze side; the ring has 3 times as many nodes")
    p.add_argument("--big", type=int, default=0, help="another side in tests")
    p.add_argument("--delay", type=int, default=5)
    p.add_argument("--wait", type=int, default=11, help="recall: the longest wait")
    p.add_argument("--long", type=int, default=0, help="another longest wait in tests")
    p.add_argument("--teacher", choices=["truth", "local", "copy"], default="truth")
    p.add_argument("--fixed", type=int, default=0, help="1: features and hidden signals stay random")
    p.add_argument("--wire", type=int, default=0, help="seed of the spare nodes' wiring")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--jobs", type=int, default=6, help="processes at once, one thread each")
    p.add_argument("--limit", type=float, default=300, help="seconds a run may take")
    p.add_argument("--save", default="", help="write the scores to this JSON file")
    p.add_argument("--one", nargs=4, help=argparse.SUPPRESS)
    return p


def main():
    args, start = parser().parse_args(), time.time()
    if args.one:
        name, parts, mode, seed = args.one
        torch.set_num_threads(1)
        return print(run(args, name, parts.strip("."), mode, int(seed)))
    keys = [(n, p.strip("-") or ".", m) for m in args.modes for p in args.parts for n in args.problems]
    with ThreadPoolExecutor(args.jobs) as pool:
        scores = list(pool.map(lambda job: launch(args, job), [(*k, s) for k in keys for s in range(args.seeds)]))
    got = {k: scores[i * args.seeds:(i + 1) * args.seeds] for i, k in enumerate(keys)}
    print(" " * 13 + "".join(f"{n:>9}" for n in args.problems) + f"   (mean of {args.seeds}; * seeds differ by over 0.1)")
    for m in args.modes:
        for p in args.parts:
            cells = [got[n, p.strip("-") or ".", m] for n in args.problems]
            print(f"{m:6}{p:7}" + "".join(f"{sum(c) / len(c):8.2f}{'*' if max(c) - min(c) > 0.1 else ' '}" for c in cells))
    print(f"({time.time() - start:.0f}s)")
    if args.save:
        rows = [dict(problem=n, parts=p.strip("."), mode=m, scores=[round(v, 3) for v in s]) for (n, p, m), s in got.items()]
        options = {k: v for k, v in vars(args).items() if k not in ("one", "save", "jobs", "limit", "problems", "parts", "modes")}
        with open(args.save, "w") as f:
            json.dump(dict(options=options, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
