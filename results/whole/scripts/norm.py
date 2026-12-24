"""The whole unit: do the parts that worked alone work together, with one set of settings on every puzzle?
One unit, shared by all nodes. Every node holds its input, its last answer, and a chain of copies of its input, each a step
older, that keep their value while the input is blank. Each round it answers from two sources, mixed by learned scores:
 itself   what it holds and says, and what the match finds within each kind of link, through one layer of features
 a match  one linked node, found by comparing all both hold; what that node holds and says suggests the answer
The match is an average of the neighbors until it has learned, so no separate sum of them is needed.
Beside its answer, a node forecasts its doubt: is this answer wrong? Every node starts each step without an answer and in
full doubt. Nodes pass on the shares of their answers (as log odds), their doubt, and, once out of doubt, their leading answer.
A node also remembers what it said the round before the last: what both its neighbors have counted, so it isn't counted twice.
A node stops when its doubt is under --doubt, or after --rounds. When the world shows a node its answer, every
round is taught it, and its doubt whether that round's guess was wrong. No error passes between nodes, rounds or steps.
Puzzles: from survey.py logic, rule (combine), move, toggle (keep), recall (hold), reach, majority (spread), match (look up),
asked (two steps, halfway facts seen at times); from stop.py end (a chain of unknown length; far: longer than learned);
from spares.py delay, last, vote (find the memory).
Parts to switch off (--without): keep, copies, match (only averages), features, doubt (always all rounds), crisp (pass on only
shares), shares (pass on only the leading answer), told
(neighbors don't hear of a node's doubt), gate (the leading answer goes out in
doubt too), itself (answers come from the match only), heard (features don't read what the match finds), older (no memory of the
round before the last), odds (plain shares are passed on).
CPU only: run it with a Python whose torch keeps to one thread (the ROCm build does not).
Usage: python whole.py [--puzzles ...] [--without part ...] [--seeds N] [--save FILE]"""
import sys
sys.path.insert(0, 'C:/Users/clayt/Development/model-arlu/scripts')
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import torch
from torch.nn.functional import one_hot

import spares
import stop
import survey


SURVEY = ("logic", "rule", "move", "toggle", "recall", "reach", "majority", "match", "asked")
PUZZLES, PARTS = SURVEY + ("end", "far", "delay", "last", "vote"), ("keep", "copies", "match", "features", "doubt", "crisp", "shares", "told", "gate", "itself", "heard", "older", "odds")
ANSWERS = dict(move=4, match=4, asked=4, end=4, far=4)


def draw(args, name, R, g, test=False):
    """Links (K, N, N), inputs (T, R, N, C) and truths (T, R, N), -1 where the world shows none."""
    if name in SURVEY:
        A, X, Y = survey.PROBLEMS[name](args, R, g)[:3]
        if name == "asked" and not test:  # the halfway facts show only at times
            Y[:, :, :-1] = Y[:, :, :-1].masked_fill(torch.rand(Y[:, :, :-1].shape, generator=g) > 0.3, -1)
        return A, X, Y
    if name in ("end", "far"):
        x, y, _ = stop.draw(R, name == "far" and test, g)
        Y = torch.full(x.shape[:2], -1)
        Y[:, -1] = y
        return torch.ones(1, stop.N + 1, stop.N + 1), x[None], Y[None]
    T, C = 24, spares.INPUTS  # one node per input, each linked to the last node by a kind of its own
    seed = lambda: int(torch.randint(0, 2 ** 31, (1,), generator=g))
    runs = [spares.stream(name, T, args.delay, spares.np.random.default_rng(seed())) for _ in range(R)]
    X, y = (torch.tensor(spares.np.stack(v, 1)) for v in zip(*runs))
    Y, A = torch.full((T, R, C + 1), -1), torch.zeros(C, C + 1, C + 1)
    Y[:, :, -1], A[torch.arange(C), -1, torch.arange(C)] = y, 1
    shown = torch.stack([X == -1, X == 1], 3).float()
    return A, torch.cat([shown, torch.zeros(T, R, 1, 2)], 2), Y


class Step(torch.autograd.Function):
    """x @ w, whose lesson is flow.py's: each example's divided by the size of its input, each input's by its use."""
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return x @ w

    @staticmethod
    def backward(ctx, d):
        x, w = ctx.saved_tensors
        a, b = x.reshape(-1, x.shape[-1]), d.reshape(-1, d.shape[-1])
        on = (b != 0).any(1)
        a, b = a[on], b[on]
        size = a.pow(2).sum(1, keepdim=True) + 1
        use = (a.pow(2) / size).sum(0)[:, None]
        if MODE == "size":  # only each example by its size, then the mean over examples
            return d @ w.T, a.T @ (b / size) / (len(a) + 1)
        if MODE == "use":  # only each input by its use
            return d @ w.T, a.T @ b / (a.pow(2).sum(0)[:, None] + 1)
        if MODE == "mean":  # neither: the mean over examples
            return d @ w.T, a.T @ b / (len(a) + 1)
        if MODE == "root":  # each input by the root of its use times the mean use
            return d @ w.T, a.T @ (b / size) / ((use * use.mean()).sqrt() + 1)
        if MODE == "fourth":  # weaker still: the fourth root
            return d @ w.T, a.T @ (b / size) / (use ** 0.25 * use.mean() ** 0.75 + 1)
        if MODE == "floor":  # each input by its use, but never by less than the mean use
            return d @ w.T, a.T @ (b / size) / (use.clamp(min=use.mean().item()) + 1)
        return d @ w.T, a.T @ (b / size) / (use + 1)


import os
MODE = os.environ.get('MODE', 'both')
mul = lambda args, x, w: Step.apply(x, w) if args.norm else x @ w


class Unit(torch.nn.Module):
    """K kinds of links, C input channels, Z answers."""

    def __init__(self, args, K, C, Z):
        super().__init__()
        self.args, self.Z, self.on = args, Z, lambda part: part not in args.without
        H = C * (1 + args.chain) + self.Z  # holds: input, copies, last answer
        M = H + 2 * Z + 1  # and says: the leading answer, its shares, its doubt
        S = M * (K + 1 + (args.hear == 'both')) + 2 * Z + 1 + 1
        small = lambda *s: torch.nn.Parameter(0.01 * torch.randn(*s))
        self.feature = torch.nn.Parameter(torch.randn(S, args.features) / S ** 0.5)
        self.own, self.alone = small(S + args.features, self.Z), small(S, 1)
        self.unsure = small(S + args.features + Z, 1)
        self.look, self.take = small(H, H), small(M, self.Z)

    def lead(self, p):
        return one_hot(p.argmax(-1), self.Z).float()

    def tell(self, p):
        """What the shares sound like: themselves, or their log odds, which keep apart 0.97 and 0.999."""
        return torch.tanh(torch.logit(p, 1e-4) / 4) if self.on("odds") else p

    def forward(self, A, X, Y=None):
        """The answers after every round of every step (T, rounds, R, N, Z + 1), doubt last, and, with truths, the loss."""
        (T, R, N, C), on, rounds = X.shape, self.on, self.args.rounds
        linked = A.sum(0) > 0
        blank = X.new_zeros(R, N, self.Z)
        full = X.new_ones(R, N, 1)
        chain, last, loss, out = X.new_zeros(self.args.chain, R, N, C), blank, 0, []
        for t in range(T):
            holds = torch.cat([X[t], last * on("keep"), *(chain * on("copies"))], 2)
            score = (mul(self.args, holds, self.look) @ holds.transpose(1, 2) * on("match")).masked_fill(~linked, -1e9)
            within = [score.masked_fill(a == 0, -1e9).softmax(2) * (a.sum(1, keepdim=True) > 0) for a in A]
            said, steps = torch.cat([blank, blank, full * on("told")], 2), []
            before = said
            for _ in range(rounds):
                both = torch.cat([holds, said], 2)
                heard = [(w @ both).detach() for w in within]
                if self.args.hear != 'match':
                    heard = [((a / a.sum(1, keepdim=True).clamp(min=1)) @ both).detach() for a in A]
                    if self.args.hear == 'both':
                        heard.append((score.softmax(2) * linked.any(1, keepdim=True) @ both).detach())
                s = torch.cat([both, *(h * on("heard") for h in heard), before * on("older"), X.new_ones(R, N, 1)], 2)
                e = torch.cat([s, torch.relu(mul(self.args, s, self.feature)) * on("features")], 2)
                p = (mul(self.args, e, self.own)).softmax(2)
                if on("match"):
                    share = torch.cat([score, mul(self.args, s, self.alone) - (0 if on("itself") else 1e8)], 2).softmax(2)
                    p = share[:, :, :N] @ (mul(self.args, both, self.take)).softmax(2) + share[:, :, N:] * p
                d = mul(self.args, torch.cat([e.detach(), p.detach()], 2), self.unsure).sigmoid() if on("doubt") else full
                steps.append(torch.cat([p, d], 2))
                before = said
                said = torch.cat([self.lead(p) * on("crisp") * (d < self.args.doubt if on("gate") and on("doubt") else 1), self.tell(p.detach()) * on("shares"), d.detach() * on("told")], 2)
            P = torch.stack(steps)
            out.append(P.detach())
            at = self.stop(P)
            last = self.lead(P.gather(0, at[None, :, :, None].expand(1, -1, -1, self.Z))[0])
            if Y is not None:
                known = Y[t] >= 0
                if known.any():
                    y = Y[t].clamp(min=0)
                    goal = y.expand(rounds, -1, -1)
                    cost = -torch.log(P.gather(3, goal[..., None])[..., 0] + 1e-6)[:, known]
                    wrong = (P[..., :self.Z].argmax(3) != y).float()[:, known]
                    loss = loss + (cost.sum() / rounds / T if self.args.norm else cost.mean())
                    if on("doubt"):
                        loss = loss + torch.nn.functional.binary_cross_entropy(P[..., -1][:, known], wrong, reduction='sum' if self.args.norm else 'mean') / (rounds * T if self.args.norm else 1)
                    last = torch.where(known[..., None], one_hot(y, self.Z).float(), last)  # the world has shown it
            chain = torch.stack([torch.where(v.sum(2, keepdim=True) > 0, v, c) for v, c in zip([X[t], *chain[:-1]], chain)])
        return torch.stack(out), loss

    def stop(self, P):
        """The round each node stops at (R, N): the first with little doubt, else the last."""
        done = P[..., -1] < self.args.doubt if self.on("doubt") else torch.zeros(P.shape[:3], dtype=torch.bool)
        done[-1] = True
        return done.long().argmax(0)


class Pace:
    """How large the learning steps are.
    cool   fall to 0 over the first task, by a schedule
    agree  each weight's step shrinks with how much its recent lessons cancel out: |mean lesson| / mean |lesson|
    trial  one rate: when the losses of --span steps are not clearly lower than before, it tries half the rate, and keeps it
           only if they then are; when they are clearly higher, it starts over"""

    def __init__(self, args, net, opt):
        self.args, self.opt, self.losses, self.before, self.trial = args, opt, [], None, False
        self.weights = [(w, torch.zeros_like(w), torch.zeros_like(w)) for w in net.parameters()]

    def set(self, i, loss):
        args, group = self.args, self.opt.param_groups[0]
        if args.rate == "cool":
            group["lr"] = args.lr * (1 + math.cos(math.pi * min(i / args.steps, 1))) / 2
        if args.rate == "agree":
            keep = 1 - 1 / args.span
            for w, mean, size in self.weights:
                if w.grad is not None:
                    mean.lerp_(w.grad, 1 - keep)
                    size.lerp_(w.grad.abs(), 1 - keep)
                    w.grad.mul_(mean.abs() / (size + 1e-12))
        if args.rate == "trial":
            self.losses.append(loss)
            if len(self.losses) == args.span:
                now, self.losses = self.losses, []
                gain = self.gain(self.before, now) if self.before else 0
                if gain < -4 and not self.trial:
                    group["lr"] = args.lr  # the world has changed
                elif self.trial and gain < 2:
                    group["lr"], self.trial = group["lr"] * 2, False  # it didn't pay
                    return
                elif self.before:
                    self.trial = not self.trial and gain < 2
                    group["lr"] /= 1 + self.trial
                self.before = now

    def gain(self, before, now):
        """How much lower the losses are now than before, in standard errors."""
        a, b = torch.tensor(before), torch.tensor(now)
        return (a.mean() - b.mean()) / (a.var() / len(a) + b.var() / len(b)).sqrt()


def turn(Y, Z):
    """The second task: every answer becomes the next one."""
    return torch.where(Y >= 0, (Y + 1) % Z, Y)


def run(job):
    """Learn on fresh examples, then, with --then, as long on turned answers; returns the final grade and the first task's."""
    args, name, seed = job
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    g, start = torch.Generator().manual_seed(seed), time.time()
    A, X, _ = draw(args, name, 2, g)
    net = Unit(args, len(A), X.shape[3], ANSWERS.get(name, 2))
    opt = torch.optim.Adam(net.parameters(), args.lr) if args.adam else torch.optim.SGD(net.parameters(), args.lr)
    slow = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.slow))
    pace, first = Pace(args, net, opt), None
    for i in range(args.steps * (1 + args.then)):
        if i == args.steps:
            first = grade(args, slow.module if args.slow else net, name, g)[0]
        A, X, Y = draw(args, name, args.runs, g)
        loss = net(A, X, turn(Y, net.Z) if i >= args.steps else Y)[1]
        opt.zero_grad()
        loss.backward()
        if not args.norm:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        pace.set(i, loss.item())
        opt.step()
        if args.slow:
            slow.update_parameters(net)
    score, used, made_up = grade(args, slow.module if args.slow else net, name, g, args.then)
    return score, used, round(time.time() - start), made_up, first


def grade(args, net, name, g, turned=0):
    """The share right on 400 new examples, balanced over the answers, the rounds used, and for far: answers made up."""
    with torch.no_grad():
        A, X, Y = draw(args, name, 400, g, True)
        Y = turn(Y, net.Z) if turned else Y
        P = net(A, X)[0]
        at = torch.stack([net.stop(p) for p in P])
        guess = P.gather(1, at[:, None, ..., None].expand(-1, 1, -1, -1, net.Z))[:, 0, ..., :net.Z].argmax(3)
    made_up = None
    if name == "far":  # the same question where the ends hold nothing: how often does a node stop before the last round?
        X[..., 2 * stop.N:] = 0
        with torch.no_grad():
            made_up = round((net(A, X)[0][0, :-1, :, -1, -1] < args.doubt).any(0).float().mean().item(), 3)
    if name in ("asked", "end", "far"):
        guess, Y, at = guess[..., -1], Y[..., -1], at[..., -1]
    if name == "recall":
        guess, Y, at = guess[..., 1], Y[..., 1], at[..., 1]
    right = guess == Y
    if name == "move":  # overlap: places lit in the truth or the forecast
        score = right[(Y > 0) | ((guess > 0) & (Y == 0))].float().mean()
    else:
        score = torch.stack([right[Y == c].float().mean() for c in range(net.Z)]).nanmean()
    return round(score.item(), 3), round((at[Y >= 0] + 1).float().mean().item(), 1), made_up


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--puzzles", nargs="*", default=PUZZLES, choices=PUZZLES)
    p.add_argument("--without", nargs="*", default=[], choices=PARTS)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--first", type=int, default=0, help="the first seed")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--runs", type=int, default=16, help="examples a step")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--chain", type=int, default=6, help="copies")
    p.add_argument("--features", type=int, default=48)
    p.add_argument("--doubt", type=float, default=0.03, help="stop when doubt has a smaller share")
    p.add_argument("--rate", default="cool", choices=("fixed", "cool", "agree", "trial"), help="how the steps shrink")
    p.add_argument("--span", type=int, default=200, help="agree, trial: over how many steps it looks back")
    p.add_argument("--norm", type=int, default=1)
    p.add_argument("--hear", default="match")
    p.add_argument("--then", type=int, default=0, help="1: a second task follows, with every answer turned into the next")
    p.add_argument("--slow", type=float, default=0, help="answer with a running average of the weights, this share kept a step")
    p.add_argument("--adam", type=int, default=0)
    p.add_argument("--lr", type=float, default=1.0)
    p.add_argument("--side", type=int, default=5, help="maze side; the ring has 3 times as many nodes")
    p.add_argument("--wait", type=int, default=11, help="recall: the longest wait")
    p.add_argument("--delay", type=int, default=6)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--save", default="")
    args = p.parse_args()
    jobs = [(args, q, args.first + s) for q in args.puzzles for s in range(args.seeds)]
    rows = []
    with ProcessPoolExecutor(args.jobs) as ex:
        for (_, q, s), (score, used, took, made_up, first) in zip(jobs, ex.map(run, jobs)):
            rows.append(dict(puzzle=q, seed=s, score=score, rounds=used, seconds=took, made_up=made_up, first=first))
            if s == args.first + args.seeds - 1:
                c = [v for v in rows if v["puzzle"] == q]
                print(f"{q:9}{sum(v['score'] for v in c) / len(c):5.2f}  rounds {sum(v['rounds'] for v in c) / len(c):3.1f}  "
                    + " ".join(f"{v['score']:.2f}" for v in c) + f"   ({max(v['seconds'] for v in c)}s)"
                    + (f"  answers a question without one: {[v['made_up'] for v in c]}" if q == "far" else "")
                    + (f"  first task: {[v['first'] for v in c]}" if args.then else ""), flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(options={k: v for k, v in vars(args).items() if k not in ("jobs", "save")}, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
