"""Run agents on the environment suite; scores normalised by random and oracle policies.

Score per run: mean reward per step over the last quarter; normalised score (agent - random) /
(oracle - random), 1 = oracle, 0 = random.

Studies (trait variants compared on every environment):
- objects: a shared, action-independent world pool, with and without one earlier frame.
- plan: rollout depth, and n-step returns combined by mean or max.
- select: 1 or 3 candidate pools, from the default or from bad starting traits.

Usage: python scripts/suite.py [STUDY] [WORKERS] -> results/agent/<study>.json (saved as runs
finish)
"""
import json
import os
import sys
from functools import lru_cache
from itertools import product
from multiprocessing import Pool
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arlu.agent import Agent  # noqa: E402
from capacity import lower_priority  # noqa: E402
from envs import ENVS  # noqa: E402


OUT = ROOT / "results" / "agent"
STEPS, SEEDS = 10000, range(5)
BAD = dict(eta=0.2, theta=1.2)
STUDIES = {
    "objects": {name: dict(dream=False) | t for name, t in {"per action": dict(shared=0), "shared":
        dict(shared=1), "per action, hist 1": dict(shared=0, hist=1), "shared, hist 1":
        dict(shared=1, hist=1)}.items()},
    "plan": {"depth 1": dict(depth=1), "mean, depth 4": {}, "max, depth 4": dict(plan="max")},
    "select": {"default x1": {}, "default x3": dict(pools=3), "bad x1": BAD,
        "bad x3": dict(BAD, pools=3)},
}


def run(name, traits=None, seed=0, steps=STEPS, policy="agent"):
    """Mean reward per step over the last quarter for one policy on one environment."""
    torch.set_num_threads(1)
    env = ENVS[name](seed)
    o, r, rewards = env.reset(), 0.0, []
    agent = (Agent(env.shape, env.actions, seed, env.wrap, **(traits or {}))
        if policy == "agent" else None)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        a = (agent.step(o, r) if agent else env.oracle() if policy == "oracle"
            else int(rng.integers(env.actions)))
        o, r = env.step(a)
        rewards.append(r)
    return float(np.mean(rewards[-steps // 4:]))


@lru_cache(maxsize=None)
def baselines(name, steps=STEPS):
    """Random and oracle reward rates (seed 0)."""
    return run(name, seed=0, steps=steps, policy="random"), run(name, seed=0, steps=steps,
        policy="oracle")


def normalised(name, rate, steps=STEPS):
    """(rate - random) / (oracle - random)."""
    lo, hi = baselines(name, steps)
    return (rate - lo) / (hi - lo)


def job(args):
    """One (study, variant, environment, seed) run."""
    study, variant, name, seed = args
    rate = run(name, STUDIES[study][variant], seed)
    return dict(variant=variant, env=name, seed=seed, rate=rate, score=normalised(name, rate))


def main():
    """Run one study in parallel; print each variant's mean score per environment."""
    study = sys.argv[1] if len(sys.argv) > 1 else "objects"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, os.cpu_count() // 2)
    jobs, rows = [(study, *j) for j in product(STUDIES[study], ENVS, SEEDS)], []
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(workers, initializer=lower_priority) as pool:
        for row in pool.imap_unordered(job, jobs):
            rows.append(row)
            (OUT / f"{study}.json").write_text(json.dumps(rows) + "\n")
    for v in STUDIES[study]:
        by = {n: [r["score"] for r in rows if (r["variant"], r["env"]) == (v, n)] for n in ENVS}
        print(v, {n: f"{np.mean(x):.2f} ({min(x):.2f} to {max(x):.2f})" for n, x in by.items()},
            f"mean {np.mean(list(by.values())):.3f}")


if __name__ == "__main__":
    main()
