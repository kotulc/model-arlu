"""Can one rule route, gate, and select pools? One-step prediction under random actions.

Routing (which of POOLS world pools learns and predicts), each by its own rule:
- one: a single pool learns everything.
- wired: one pool per action (the agent's current routing).
- frame error: the pool with the least error over the whole frame learns.
- object error: the same per channel.
- likelihood: per channel, pool k learns with its responsibility r_k, proportional to
  prior(k | action) exp(-1/2 sum over active cells of (e² / v_k + log v_k)), v_k its own error
  variance there; the log v term charges a pool for being vague.
Error and likelihood rules predict with prior(k | action), learned from who won; no rule sees
the next frame before predicting.

Cell ablations (wired routing): drop one mechanism of the estimator cell at a time.

Score, per channel over the last quarter: 1 - squared error / that of predicting no change, on
active cells (a patch pixel above 0.5).

Usage: python scripts/mixture.py [WORKERS] -> results/estimator/mixture.json
"""
import json
import os
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np

from suite import ENVS, ROOT, lower_priority  # first: limits threads, finds the repo

import torch

from arlu.agent import Agent
from arlu.bank import Bank


OUT = ROOT / "results" / "estimator" / "mixture.json"
STEPS, POOLS, SEEDS, RATE, FLOOR = 8000, 6, range(3), 0.01, 0.01
ROUTES = ("one", "wired", "frame error", "object error", "likelihood")
CELLS = {"full": {}, "no power memory q": {}, "no bias": {}, "no leak": dict(leak=0.0),
    "no bound": dict(bound=None), "positive branches": dict(signed=False), "linear": dict(k=1),
    "mean pooling": dict(pooling="mean")}


def responsibilities(route, e2, active, var, prior, a):
    """Learning weights (K, C) of the pools for each channel, from squared errors (K, C, HW)."""
    K, C, _ = e2.shape
    if route in ("one", "wired"):
        return torch.eye(K, dtype=e2.dtype)[a if route == "wired" else 0][:, None].expand(K, C)
    total = (e2 * active).sum(2)  # (K, C)
    if route == "likelihood":
        n = active.sum(1)
        score = prior[a].clamp(min=1e-6).log() - 0.5 * (total / var + n * var.log())
        return score.softmax(0)
    if route == "frame error":
        total = total.sum(1, keepdim=True).expand(K, C)
    return torch.nn.functional.one_hot(total.argmin(0), K).T.to(e2.dtype)


def job(args):
    """One (environment, seed, route, cell) run: skill per channel and routing summary."""
    name, seed, route, cell = args
    torch.set_num_threads(1)
    env, rng = ENVS[name](seed), np.random.default_rng(seed)
    (C, H, W), A = env.shape, env.actions
    idx, groups = Agent.patches(env.shape, 1, env.wrap)
    K = {"one": 1, "wired": A}.get(route, POOLS)
    opts = dict(k=4, pooling="surprise", gen=torch.Generator().manual_seed(seed)) | CELLS[cell]
    bank = Bank(idx.shape[1], C * H * W, K, groups, rng, **opts)
    var = torch.full((K, C), 0.1, dtype=torch.float64)
    prior = torch.full((A, K, C), 1.0 / K, dtype=torch.float64)
    err, base, o = np.zeros(C), np.zeros(C), env.reset()
    for t in range(STEPS):
        a = int(rng.integers(A))
        o_next, _ = env.step(a)
        X = Agent.pad(o[None])[:, idx]
        active = (X[0].amax(-1) > 0.5).reshape(C, -1).to(o.dtype)
        z = bank.estimate(X, range(K))[0].reshape(K, C, -1)
        T, past = o_next.reshape(C, -1), o.reshape(C, -1)
        e2 = (z - T) ** 2

        # Score the prediction made from the action alone, then learn
        if t >= STEPS * 3 // 4:
            p = (responsibilities(route, e2, active, var, prior, a) if route in ("one", "wired")
                else prior[a])
            err += (((p[..., None] * z).sum(0) - T) ** 2 * active).sum(1).numpy()
            base += ((past - T) ** 2 * active).sum(1).numpy()
        r = responsibilities(route, e2, active, var, prior, a)
        gate = torch.where(active > 0, r[..., None], 1.0)  # background: every pool
        bank.step(X, o_next[None, None], gate.reshape(1, K, -1))
        n = active.sum(1).clamp(min=1)
        var += RATE * r * ((e2 * active).sum(2) / n - var)
        var.clamp_(min=FLOOR)
        prior[a] += RATE * (r - prior[a])
        if cell == "no power memory q":
            bank.layer.q.zero_()
        if cell == "no bias":
            bank.layer.b.zero_()
        o = o_next
    return dict(env=name, seed=seed, route=route, cell=cell, skill=(1 - err / base).tolist(),
        prior=prior.tolist())


def main():
    """Every route with the full cell, and every ablation with wired routing."""
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, os.cpu_count() // 2)
    kinds = [(r, "full") for r in ROUTES] + [("wired", c) for c in CELLS if c != "full"]
    jobs = [(n, s, *k) for n, s, k in product(ENVS, SEEDS, kinds)]
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    OUT.write_text(json.dumps(rows) + "\n")
    for route, cell in kinds:
        skill = {n: np.mean([r["skill"] for r in rows if (r["env"], r["route"], r["cell"]) ==
            (n, route, cell)], 0).round(2).tolist() for n in ENVS}
        print(f"{route:13} {cell:18}", skill)


if __name__ == "__main__":
    main()
