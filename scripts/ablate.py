"""Which parts of the estimator agent are needed? Remove one at a time from the full agent.

Full: the agent with its default traits. The first ablation (2026-12-12) also covered
parts since removed: branches, their signs, leak and bias, input-power memory, contest memory,
and curiosity (results ablate-screen.json, ablate-confirm.json; docs/studies/agent/ablation.md).
Each entry of CUTS is (traits, patch): traits override the full agent's; patch edits the built
agent, for terms that have no trait. Cuts joined by " + " are made together.

Usage: python scripts/ablate.py NAME [STEPS] [FIRST SEED] [SEEDS] [CUT ...]
-> results/agent/ablate-<NAME>.json (scores of the last quarter, exploration off; 0 random,
1 hand-written policy) and a table of changes from the full agent, paired by seed.
"""
import json
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np
import torch

from suite import ENVS, OUT, lower_priority, normalised

from arlu.agent import Agent


WORKERS = 10


def after(obj, name, then):
    """Run `then()` after every call of obj's method `name`."""
    method = getattr(obj, name)

    def call(*args, **kwargs):
        out = method(*args, **kwargs)
        then()
        return out
    setattr(obj, name, call)


def layers(agent):
    """The estimator layers of the agent's banks."""
    return [bank.layer for bank in (agent.world, agent.value, agent.reward)]


def flat(agent):
    """No self: value is read wherever there is activity, in any channel."""
    def gate(S):
        act = (S[:, :agent.N].reshape(len(S), agent.shape[0], -1) - agent.t["active"]).clamp(
            min=0).sum(1)
        return act / act.sum(1, keepdim=True).clamp(min=1e-6)
    agent.gate = gate


def spreadless(agent):
    """Errors are not calibrated: the error spread stays at zero."""
    for L in layers(agent):
        after(L, "lesson", L.v.zero_)


def tight(agent):
    """No margin around the target range."""
    L = agent.world.layer
    L.bound = (L.bound[0], 0.5)


def unbiased(agent):
    """No bias at the soma."""
    for L in layers(agent):
        after(L, "apply", L.b.zero_)


def unbounded(agent):
    """World estimates without the squash."""
    agent.world.layer.bound = None


def unfair(agent):
    """The contest ignores each pool's share of wins."""
    for contest in agent.contests:
        after(contest, "judge", lambda wins=contest.wins: wins.fill_(1.0))


CUTS = {
    "full": ({}, None),
    # Cell
    "no bias": ({}, unbiased), "no bound": ({}, unbounded), "no margin": ({}, tight),
    "no error spread": ({}, spreadless), "mean pooling": (dict(pooling="mean"), None),
    # Pools
    "no shared pools": (dict(shared=0), None), "2 shared pools": (dict(shared=2), None),
    "8 shared pools": (dict(shared=8), None), "unfair contest": ({}, unfair),
    "no familiarity": (dict(limit=1.0), None),
    # Agent
    "no imagination": (dict(dream=False), None), "no self": ({}, flat),
    "no planning": (dict(depth=1), None), "no exploration": (dict(explore=0.0), None)}


@torch.inference_mode()
def job(args):
    """Score of one (cut, environment, seed) run."""
    cut, name, seed, steps = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env, traits, cuts = ENVS[name](seed), {}, [CUTS[c] for c in cut.split(" + ")]
    for change, _ in cuts:
        traits |= change
    agent = Agent(env.shape, env.actions, seed, env.wrap, **traits)
    for _, patch in cuts:
        if patch:
            patch(agent)
    o, r, rewards = env.reset(), 0.0, []
    for t in range(steps):
        if t == steps * 3 // 4:
            agent.t = agent.t | dict(explore=0.0)
        o, r = env.step(agent.step(o, r))
        rewards.append(r)
    return dict(cut=cut, env=name, seed=seed, score=normalised(name, float(np.mean(
        rewards[-steps // 4:]))))


def table(rows):
    """Per cut: change of each environment's score from the full agent, and of their mean with its
    standard error over seeds."""
    cuts, envs, seeds = (list(dict.fromkeys(r[k] for r in rows)) for k in ("cut", "env", "seed"))
    S = {(r["cut"], r["env"], r["seed"]): r["score"] for r in rows}
    S = np.array([[[S[c, e, s] for s in seeds] for e in envs] for c in cuts])
    print(f"{'':26}", *(f"{e:>7}" for e in envs), "   mean   s.e.")
    print(f"{cuts[0]:26}", *(f"{v:7.2f}" for v in S[0].mean(1)), f"{S[0].mean():7.3f}")
    for cut, D in zip(cuts[1:], S[1:] - S[0]):
        m = D.mean(0)
        if len(cut) > 26:  # a long name gets its own line
            print(cut)
        print(f"{cut if len(cut) <= 26 else '':26}", *(f"{v:+7.2f}" for v in D.mean(1)), f"{m.mean():+7.3f}",
            f"{m.std(ddof=1) / len(m) ** 0.5:6.3f}")


def main():
    """Every cut on every environment and seed, in parallel."""
    name, *rest = sys.argv[1:]
    steps, first, count = (int(v) for v in rest[:3] + ["10000", "0", "5"][len(rest[:3]):])
    cuts = ["full"] + (rest[3:] or [c for c in CUTS if c != "full"])
    jobs = [(c, e, s, steps) for s, c, e in product(range(first, first + count), cuts, ENVS)]
    with Pool(WORKERS, initializer=lower_priority) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    (OUT / f"ablate-{name}.json").write_text(json.dumps(dict(steps=steps, rows=rows)) + "\n")
    table(rows)


if __name__ == "__main__":
    main()
