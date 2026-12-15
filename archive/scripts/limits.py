"""What limits the agent on an environment? Replace its world model by the truth.

- learned: one pool per action only. dream: the agent as is (see below). true model: the planner imagines with noiseless copies of the real
  environment (hidden state included); value and reward maps are still learned
  (and reward: true rewards on the imagined path too).
- competing: four shared pools compete for what the action doesn't move.
- dream: the default agent: competing, and the world model also learns from its own imagined frames where they came
  true.
- depth: imagined steps. Exploration is off in the last quarter.

Usage: python scripts/limits.py [ENV] [WORKERS] [VARIANT ...] -> results/agent/limits-<env>.json
(given the start of variant names, runs only those and keeps the other results)
"""
import copy
import json
import os
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np

from suite import ENVS, OUT, lower_priority, normalised

import torch

from arlu.agent import Agent


STEPS, SEEDS = 16000, range(5)
KINDS = {"learned": dict(shared=0, dream=False), "competing": dict(dream=False), "dream": {},
    "true model": {}, "true model and reward": {}}
VARIANTS = {f"{kind}, depth {d}": traits | dict(depth=d) for kind, traits in KINDS.items()
    for d in ((1, 4, 8) if kind in ("learned", "dream") or "true" in kind
    else (4, 8))}


CHANCE = np.random.default_rng(0)  # what the true model draws: never the real future


def simulate(env, a):
    """A copy of the environment after action a, and its noiseless frame; chance events (a new
    ball, moved food) are drawn anew, not foreseen."""
    sim = copy.copy(env)
    sim.rng = CHANCE
    sim.noisy = lambda F: torch.as_tensor(np.array(F, float).reshape(-1))
    return sim, *sim.step(a)


class Informed(Agent):
    """The agent, planning with copies of the true environment `env` (and, with `paid`, its
    true rewards)."""

    env, paid = None, False

    def scores(self, S):
        """As Agent.scores, with true next frames."""
        A, gamma = self.A, self.t["gamma"]
        sims, frames, pay = zip(*(simulate(self.env, a) for a in range(A)))
        x, values, gain = self.advance(S[None].expand(A, -1), torch.stack(frames)), [], 0.0
        u = self.read(self.value, x, [self.vpick])[:, 0]
        for d in range(self.t["depth"]):
            if d:
                pairs = [simulate(s, b) for s in sims for b in range(A)]
                nxt = self.advance(x.repeat_interleave(A, 0), torch.stack([p[1] for p in pairs]))
                un = self.read(self.value, nxt, [self.vpick]).reshape(A, A)
                best = torch.nan_to_num(un, nan=-torch.inf).argmax(1)
                at = torch.arange(A) * A + best
                sims, _, pay = zip(*(pairs[i] for i in at.tolist()))
                x, u = nxt[at], un.reshape(-1)[at]
            values.append(gain + gamma ** d * u)
            r = (torch.tensor(pay, dtype=x.dtype) if self.paid else
                self.read(self.reward, x, [self.rpick])[:, 0])
            gain = gain + gamma ** d * r
        return torch.nan_to_num(torch.stack(values).nanmean(0), nan=-torch.inf).numpy()


@torch.inference_mode()
def job(args):
    """One (environment, variant, seed) run: normalised score per quarter."""
    name, variant, seed = args
    torch.set_num_threads(1)
    env = ENVS[name](seed)
    agent = (Informed if variant.startswith("true") else Agent)(env.shape, env.actions, seed,
        env.wrap, **VARIANTS[variant])
    agent.env, agent.paid = env, variant.startswith("true model and reward")
    o, r, rewards = env.reset(), 0.0, []
    for t in range(STEPS):
        if t == STEPS * 3 // 4:
            agent.t = agent.t | dict(explore=0.0)
        o, r = env.step(agent.step(o, r))
        rewards.append(r)
    return dict(variant=variant, seed=seed, score=[normalised(name, float(np.mean(q)))
        for q in np.split(np.array(rewards), 4)])


def main():
    """Every variant in parallel."""
    name = sys.argv[1] if len(sys.argv) > 1 else "catch"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, os.cpu_count() // 2)
    prefix = tuple(sys.argv[3:]) or ""
    path, todo = OUT / f"limits-{name}.json", [v for v in VARIANTS if v.startswith(prefix)]
    old = json.loads(path.read_text()) if prefix and path.exists() else []
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(job, list(product([name], todo, SEEDS)), chunksize=1)
    rows = [r for r in old if r["variant"] not in todo] + rows
    path.write_text(json.dumps(rows) + "\n")
    for v in VARIANTS:
        S = np.array([r["score"] for r in rows if r["variant"] == v])
        if not len(S):
            continue
        print(f"{v:22}", "quarters", S.mean(0).round(2).tolist(), "last, per seed",
            S[:, -1].round(2).tolist())


if __name__ == "__main__":
    main()
