"""Competition and depth together: motion that is hidden and out of one layer's reach.

World: two bumps on a ring of 64 pixels, each with its own speed, redrawn with probability 0.02
per frame; cells read one noisy frame, radius 2. Only the choice of pool can tell the motion.
- near (±1): needs routing. far (±4): also depth (three layers). mix (±1, ±4): four pools.

Networks (hidden layers of C channels, learning by requests from above):
- one layer / one stack: no competition.
- one stack, Adam: the same network trained by backprop, to tell the rule's limits from the task's.
- pools: one-layer pools compete (the minimal template).
- top competes: shared hidden layers; the pools are the top layer's channels.
- stacks compete: every pool is a whole stack, with C channels, or C / pools (same total).
- top, labels: as top competes, routed by the true speed of the nearest bump (reference).
Evidence at a cell is the error within the network's reach.

Scores on clean next frames, learning off: R², R² where bumps of different speeds meet, and role:
share of single-bump cells won by the pool that most often serves that speed.

Usage: python scripts/combined.py [WORKERS] -> results/estimator/combined.json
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

from arlu.routed import Contest
from arlu.stack import Stack


P, TRAIN, TEST, SEEDS, C, LAYERS = 64, 30000, 3000, range(5), 12, 3
TASKS = dict(near=(-1, 1), far=(-4, 4), mix=(-4, -1, 1, 4))
NETS = ("one layer", "one stack", "one stack, Adam", "pools", "top competes", "stacks compete",
    "stacks compete, same total", "top, labels")


def ring(r):
    """Patches (P, 2r + 1) on the ring."""
    return torch.as_tensor((np.arange(P)[:, None] + np.arange(-r, r + 1)) % P)


def world(rng, T, speeds, n=2, flip=0.02):
    """Clean frames (T + 1, P) and labels (T, P) of the cells each bump could reach at any of the
    speeds: its speed's index, -1 no bump, -2 bumps of different speeds."""
    reach = max(speeds) + RAD
    pos, v = rng.integers(P, size=n), rng.integers(len(speeds), size=n)
    F, lab = np.zeros((T + 1, P)), np.full((T, P), -1)
    for t in range(T + 1):
        v = np.where(rng.random(n) < flip, rng.integers(len(speeds), size=n), v)
        for j, x in zip((-1, 0, 1), (0.5, 1.0, 0.5)):
            np.add.at(F[t], (pos + j) % P, x)
        if t < T:
            for q, d in zip(pos, v):
                near = (q + np.arange(-reach, reach + 1)) % P
                lab[t, near] = np.where(np.isin(lab[t, near], (-1, d)), d, -2)
        pos = (pos + np.take(speeds, v)) % P
    return np.minimum(F, 1.0), lab


class Net:
    """One network: stacks, and a contest between their top channels."""

    def __init__(self, kind, M, seed):
        gen = torch.Generator().manual_seed(seed)
        layers = 1 if kind in ("one layer", "pools") else LAYERS
        self.kind, self.M = kind, 1 if kind.startswith("one") else M
        whole = kind.startswith("stacks")
        width = C // M if kind.endswith("same total") else C
        self.stacks = [Stack([1] + [width] * (layers - 1) + [1 if whole else self.M], ring(RAD),
            gen=gen) for _ in range(self.M if whole else 1)]
        self.reach = ring(RAD * layers)
        self.contest = Contest(self.M, self.reach)
        if kind.endswith("Adam"):
            params = [v.requires_grad_() for L in self.stacks[0].net for v in (L.w, L.b)]
            self.opt = torch.optim.Adam(params, 1e-3)

    def step(self, o, T, lab, learn):
        """Predict, then observe the next frame T; returns the estimate and winners (P,)."""
        passes = [S.forward(o[None]) for S in self.stacks]
        z = torch.cat([Z[-1] for _, Z in passes])
        if self.kind.endswith("Adam"):
            if learn:
                self.opt.zero_grad()
                ((z - T) ** 2).sum().backward()
                self.opt.step()
            return z[0].detach(), torch.zeros(P, dtype=torch.long)
        w = self.contest.winner()
        if self.kind == "top, labels":
            lab = torch.as_tensor(lab)
            w = torch.stack([torch.where(lab == m, 1.0, 0.0) for m in range(self.M)]).to(z.dtype)
            w = torch.where(lab < 0, 1.0 / self.M, w)
        active = (o[self.reach].amax(-1) > 0.5).to(z.dtype)
        gate = self.contest.judge(z, T, active, learn)
        if learn:
            gate = torch.where(active > 0, w, 1.0) if self.kind == "top, labels" else gate
            for S, (X, Z), g in zip(self.stacks, passes, gate.split(self.M // len(self.stacks))):
                S.learn(X, Z, T, g)
        return (w * z).sum(0), w.argmax(0)


def job(args):
    """One (task, network, seed) run."""
    task, kind, seed = args
    torch.set_num_threads(1)
    speeds = TASKS[task]
    net = Net(kind, len(speeds), seed)
    for learn, T, s in ((True, TRAIN, seed), (False, TEST, 1000 + seed)):
        rng = np.random.default_rng(s)
        F, lab = world(rng, T, speeds)
        O = torch.as_tensor(F + SIGMA * rng.standard_normal(F.shape))
        Z, win = np.zeros((T, P)), np.zeros((T, P), int)
        for t in range(T):
            z, w = net.step(O[t], O[t + 1], lab[t], learn)
            Z[t], win[t] = z.numpy(), w.numpy()
    one = lab >= 0
    share = np.array([[((win == m) & (lab == d)).sum() for d in range(len(speeds))]
        for m in range(net.M)]) / one.sum()
    return dict(task=task, net=kind, seed=seed, r2=r2(Z, F[1:]), meet=r2(Z, F[1:], lab == -2),
        role=float(share.max(1).sum()))


def main():
    """Every network on every task."""
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, os.cpu_count() // 2)
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(job, list(product(TASKS, NETS, SEEDS)), chunksize=1)
    (OUT / "combined.json").write_text(json.dumps(rows) + "\n")
    for task, kind in product(TASKS, NETS):
        pick = [r for r in rows if (r["task"], r["net"]) == (task, kind)]
        print(f"{task:5}{kind:27}", {k: f"{np.mean([r[k] for r in pick]):.2f} "
            f"({min(r[k] for r in pick):.2f})" for k in ("r2", "meet", "role")})


if __name__ == "__main__":
    main()
