"""Does depth pay? Stacks of bounded linear cells on tasks one local layer can't solve.

World (ring of 32 pixels): one bump moved by an action in {-1, 0, +1}, cells read one noisy frame's
patch (radius 2) and the action; target: the next frame.
- near: speed 1. Needs a conjunction of action and position; in reach of one layer.
- far: speed 4. Also needs pixels up to 5 away: three layers of radius 2.

Stack: LAYERS layers; hidden layers have C channels of P cells (one weight set per channel),
each cell reading the patch of every channel below and the action; the top layer is the estimate.
Where hidden cells get their targets:
- shallow: no hidden layers. routed: one layer, a pool per action (the agent's world model).
- frozen: hidden layers keep their random weights; only the top learns.
- refine: every hidden channel estimates the final target; the best channel at each cell learns
  (fair competition), all are read above.
- encode: an encoder-decoder chain; each hidden layer's own decoder estimates that layer's input,
  and asks for the code it needs. The top reads the last code. Nothing about the task goes down.
- wish: the layer above asks its inputs to change (normalized LMS with input and weights
  swapped); target = estimate + the sum of the wishes of its readers, times the bound's slope.
- wish fixed: the same through fixed random weights instead of the readers' own.
- wish fired: only surprised cells send their wishes.
- both: encode and wish.
- backprop: the same network trained by Adam on the top error (reference; best of two rates).

Score: R² on clean next frames, learning off.

Near uses two layers, far three and five; 4 or 12 channels.

Usage: python scripts/depth.py [WORKERS] -> results/estimator/depth.json
"""
import json
import os
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np

from local_pools import OUT, RAD, SIGMA, r2
from suite import lower_priority

import torch

from arlu.layer import EstimatorLayer
from world import P, action


TRAIN, TEST, SEEDS, SPEED = 20000, 2000, range(5), dict(near=1, far=4)
RULES = ("shallow", "routed", "frozen", "refine", "encode", "wish", "wish fixed", "wish fired",
    "both", "backprop")
IDX = torch.as_tensor((np.arange(P)[:, None] + np.arange(-RAD, RAD + 1)) % P)
D = torch.float64


def reads(Z, extra):
    """Per-cell inputs (P, n): the patch of every channel of Z (C, P), and `extra` for all."""
    return torch.cat([Z[:, IDX].permute(1, 0, 2).reshape(P, -1), extra.expand(P, -1)], 1)


def send(W, C):
    """Sum per source cell (C, P) of its readers' wishes W (cells, n), reads as in `reads`."""
    m = IDX.shape[1]
    W = W[:, :C * m].reshape(-1, P, C, m).sum(0).permute(1, 0, 2)  # (C, P, m)
    return torch.zeros(C, P, dtype=D).index_add_(1, IDX.reshape(-1), W.reshape(C, -1))


class Stack:
    """Layers of bounded linear cells trained by one rule."""

    def __init__(self, rule, layers, C, seed, scale=1.5, hidden=(-1.0, 1.0), eta=3.0,
            eta_hidden=3.0):
        self.rule, self.C = rule, C
        gen, m = torch.Generator().manual_seed(seed), IDX.shape[1]
        widths = [1] + [C] * (layers - 1) + [1]  # channels of the input, hidden layers, top
        if rule == "refine":  # hidden estimates share the target's range
            hidden = (0.0, 1.0)
        # Surprise pooling needs an error that can be predicted away; a hidden cell's is a request
        make = lambda a, b, s, bound, asked=False: EstimatorLayer(a * m + 3, b * P, k=1, scale=s,
            gen=gen, bound=bound, pooling="mean" if asked else "surprise",
            eta=eta_hidden if asked else eta, groups=torch.arange(b).repeat_interleave(P))
        ranges = [(0.0, 1.0)] + [hidden] * (layers - 1) + [(0.0, 1.0)]
        self.net = [make(a, b, scale if i < layers - 1 else 0.0, ranges[i + 1],
            i < layers - 1 and rule != "refine")
            for i, (a, b) in enumerate(zip(widths, widths[1:]))]
        self.back = [make(C, a, 0.0, ranges[i]) for i, a in enumerate(widths[:-2])]  # decoders
        self.fixed = [make(a, b, 1.0, None) for a, b in zip(widths, widths[1:])]
        self.wins = torch.ones(layers, C, dtype=D)

    def forward(self, o, act):
        """Every layer's inputs and estimates."""
        Z, X = [o[None]], []
        for L in self.net:
            x = reads(Z[-1], act)
            X.append(x.repeat(len(L.b), 1)[None])
            Z.append(L.estimate(X[-1])[1].reshape(-1, P))
        return X, Z

    def heard(self, L, e):
        """The errors e (C, P) a layer sends down: all, or only its surprised cells'."""
        e = e.reshape(1, -1)
        return e * (e * e >= L.theta ** 2 * (L.v + L.eps)) if self.rule == "wish fired" else e

    def step(self, o, act, target):
        """Set every layer's targets from the state before the step, then learn."""
        X, Z = self.forward(o, act)
        e, jobs = target[None] - Z[-1], []
        for i in range(len(self.net) - 1, -1, -1):
            L = self.net[i]
            jobs.append((L, X[i], Z[i + 1] + e, 1.0))
            if i == 0:
                break
            ask = torch.zeros_like(Z[i])
            if self.rule in ("wish", "both", "wish fixed", "wish fired"):
                reader = self.fixed[i] if self.rule == "wish fixed" else L
                ask = ask + send(reader.wish(X[i], self.heard(L, e))[0], self.C)
            if self.rule in ("encode", "both"):
                R, x = self.back[i - 1], reads(Z[i], act)
                x = x.repeat(len(R.b), 1)[None]
                miss = Z[i - 1] - R.estimate(x)[1].reshape(-1, P)
                ask = ask + send(R.wish(x, self.heard(R, miss))[0], self.C)
                jobs.append((R, x, Z[i - 1], 1.0))
            c, r = self.net[i - 1].bound
            e = ask * (1 - ((Z[i] - c) / r) ** 2)  # no request past the bound (tanh slope)
            if self.rule == "refine":
                e = target[None] - Z[i]
                near = (e * e)[:, IDX].sum(-1) * (self.wins[i] / self.wins[i].sum())[:, None]
                won = torch.nn.functional.one_hot(near.argmin(0), self.C).T.to(D)
                self.wins[i] += won.sum(1)
                e = e * won
        for L, x, T, gate in jobs:
            frozen = self.rule == "frozen" and L is not self.net[-1]
            if not frozen:
                L.step(x, T.reshape(1, -1), gate)
        return Z[-1][0]


class Backprop(Stack):
    """The same network, trained by Adam on the top layer's squared error."""

    def __init__(self, layers, C, seed, rate):
        super().__init__("backprop", layers, C, seed)
        self.params = [v.requires_grad_() for L in self.net for v in (L.w, L.b)]
        self.opt = torch.optim.Adam(self.params, rate)

    def step(self, o, act, target):
        """One gradient step."""
        z = self.forward(o, act)[1][-1][0]
        self.opt.zero_grad()
        ((z - target) ** 2).sum().backward()
        self.opt.step()
        return z


class Routed:
    """One layer with a pool per action."""

    def __init__(self, seed):
        self.net = [Stack("shallow", 1, 1, seed) for _ in range(3)]

    def forward(self, o, act):
        """The acting pool's estimate."""
        return self.net[int(act.argmax())].forward(o, act)

    def step(self, o, act, target):
        """The acting pool learns."""
        return self.net[int(act.argmax())].step(o, act, target)


def job(args):
    """One (task, rule, layers, channels, seed) run: final score and the learning curve."""
    task, rule, layers, C, seed, rate = args
    torch.set_num_threads(1)
    net = (Backprop(layers, C, seed, rate) if rule == "backprop" else Routed(seed)
        if rule == "routed" else Stack(rule, layers, C, seed))
    curve, test = [], action(np.random.default_rng(1000 + seed), TEST, SPEED[task])
    noise = np.random.default_rng(2000 + seed).standard_normal(test[0].shape)
    rng = np.random.default_rng(seed)
    F, acts = action(rng, TRAIN, SPEED[task])
    O = torch.as_tensor(F + SIGMA * rng.standard_normal(F.shape))
    A = torch.eye(3, dtype=D)
    for t in range(TRAIN):
        net.step(O[t], A[acts[t]][None], O[t + 1])
        if (t + 1) % (TRAIN // 6) == 0:
            with torch.no_grad():
                Z = np.stack([net.forward(torch.as_tensor(test[0][i] + SIGMA * noise[i]),
                    A[test[1][i]][None])[1][-1][0].numpy() for i in range(TEST)])
            curve.append(r2(Z, test[0][1:]))
    return dict(task=task, rule=rule, layers=layers, channels=C, seed=seed, rate=rate,
        r2=curve[-1], curve=curve)


def show(rows):
    """Mean (lowest seed) and mean learning curve per kind; backprop at its best rate."""
    for key in dict.fromkeys((r["task"], r["rule"], r["layers"], r["channels"]) for r in rows):
        pick = [r for r in rows if (r["task"], r["rule"], r["layers"], r["channels"]) == key]
        by = {q: [r for r in pick if r["rate"] == q] for q in {r["rate"] for r in pick}}
        best = max(by.values(), key=lambda g: np.mean([r["r2"] for r in g]))
        print(*key, f"{np.mean([r['r2'] for r in best]):.2f} ({min(r['r2'] for r in best):.2f})",
            np.mean([r["curve"] for r in best], 0).round(2).tolist())


def main():
    """Every rule on both tasks, two and three layers."""
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, os.cpu_count() // 2)
    one = [(t, r, 1, 1, s, None) for t, r, s in product(SPEED, RULES[:2], SEEDS)]
    jobs = one + [(t, rule, n, C, s, q) for (t, n), rule, C, s in product((("near", 2), ("far", 3),
        ("far", 5)), RULES[2:], (4, 12), SEEDS)
        for q in ((1e-3, 4e-3) if rule == "backprop" else (None,))]
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(job, sorted(jobs, key=lambda j: -j[2]), chunksize=1)
    (OUT / "depth.json").write_text(json.dumps(rows) + "\n")
    show(rows)


if __name__ == "__main__":
    main()
