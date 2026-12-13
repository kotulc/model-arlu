"""Forage: an agent of estimator layers (world model, value, policy) on a ring with food.

World: the agent sits on a ring of P pixels and acts in {-1, 0, +1}; food is a bump. Views,
with noise SIGMA: ego, the food at its offset from the agent (the agent at pixel P // 2); allo,
an agent channel and a food channel (2P pixels). Reaching the food gives reward 1 on that
frame; on the next step the food reappears at random.

Agent (all online, from the first step):
- world model: one pool per action (local patches; weights shared, per channel in the allo
  view) predicts the next frame; only the pool of the action taken learns (the action is the
  control signal). With `familiar`
  learning, after WARM learning steps a pool learns only on frames where at most LIMIT of its
  active cells (a patch pixel above ACTIVE) are surprised: one-off events (the food
  reappearing) train nothing. With `renew`, every 500 steps each pool's skill per channel
  (1 - error spread / target spread) is compared with the median of the action pools; a pool
  older than MATURE frames (age, not use: a broken model makes its action look bad, so it is
  rarely used) and more than MARGIN below on STRIKES checks in a row has failed and is
  replaced by a fresh one (selection among peers).
- value U(s), TD target r(s) + GAMMA U(s'), reward attached to the state it arrives in:
  linear, one linear cell reading the whole frame, starting at zero (all actions tie, so the
  agent explores until rewards arrive); branches, one cell with 32 branches; map (allo), cell
  i reads the food channel, learns and is read out in proportion to the agent channel at i
  (activity above ACTIVE); map shared, the same with one weight set, each cell reading the
  food channel relative to its own pixel; map auto, no channel named: each cell reads every
  channel relative to its pixel, and the gate is activity weighted by each channel's
  controllability (how much the action pools' predictions differ).
- policy: imagine the next frame under each action with its pool, take the best U (ties at
  random), explore with probability EPS. With `curious`, each action's score gets BONUS times
  (1 - its pool's skill): actions whose outcome the agent can't yet predict are tried. With rollout depth D, each first action is followed
  by D - 1 imagined greedy steps (imagined frames fed back through the pools: recurrence); its
  score is the best discounted U along the way.
Policies: random; oracle (toward the food); agent; agent with the true model (isolates value);
agent with rollout depth 4; each agent with familiar-only world-model learning. Ego agents use
the linear value; allo agents each value design.
Score: reward per 100 steps over the first and the last quarter of STEPS.

Usage: python scripts/forage.py [WORKERS] -> results/estimator/forage.json
"""
import json
import os
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arlu.layer import EstimatorLayer  # noqa: E402
from world import BUMP, H, P, RAD, render  # noqa: E402


OUT = ROOT / "results" / "estimator"
IDX = torch.as_tensor((np.arange(P)[:, None] + np.arange(-RAD, RAD + 1)) % P)
ROT = torch.as_tensor((np.arange(P)[:, None] + np.arange(P) - P // 2) % P)  # relative to cell
STEPS, SIGMA, GAMMA, EPS = 20000, 0.1, 0.9, 0.1
WARM, LIMIT, ACTIVE, MARGIN, MATURE, STRIKES, BONUS = 200, 0.25, 0.5, 0.3, 2000, 4, 0.5
POLICIES = ("random", "oracle", "agent", "agent, true model", "agent, rollout 4",
    "agent familiar", "agent familiar, rollout 4")


class Forage:
    """Ring world with one food item; seen from the agent (ego) or from the world (allo)."""

    def __init__(self, rng, view):
        self.rng, self.view, self.agent = rng, view, 0
        self.food = int(rng.integers(1, P))

    def frame(self, agent, food):
        """Clean frame: the food at its offset from the agent (P,), or agent and food channels
        (2P,)."""
        if self.view == "ego":
            return render(np.array([[(food - agent + P // 2) % P]]), BUMP)[0]
        return render(np.array([[agent], [food]]), BUMP).reshape(-1)

    def observe(self):
        """Noisy frame of the current state."""
        F = self.frame(self.agent, self.food)
        return torch.as_tensor(F + SIGMA * self.rng.standard_normal(F.shape))

    def offset(self):
        """Food position relative to the agent."""
        return (self.food - self.agent) % P

    def step(self, u):
        """Move by action u in {-1, 0, 1}; returns the reward on arrival."""
        if self.offset() == 0:  # eaten last step: the food reappears
            self.food = int((self.agent + self.rng.integers(1, P)) % P)
        self.agent = (self.agent + u) % P
        return float(self.offset() == 0)


def reads(view):
    """Per-cell index sets into the frame: ego, radius-2 patches; allo, each channel's cell
    reads the patch of its own channel, then of the other, at its pixel."""
    if view == "ego":
        return IDX
    own = torch.cat([IDX, IDX + P])  # (2P, 5)
    return torch.cat([own, (own + P) % (2 * P)], 1)


def run(spec):
    """Run one policy online for STEPS; reward rates over the first and last quarter."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(spec["seed"])
    gen = torch.Generator().manual_seed(spec["seed"])
    view, kind = spec["view"], spec.get("value", "linear")
    env, idx = Forage(rng, view), reads(view)
    ego = view == "ego"
    groups = None if ego else torch.arange(2 * P) // P  # allo: one weight set per channel
    make = lambda: EstimatorLayer(idx.shape[1], len(idx), groups=groups,  # noqa: E731
        leak=spec.get("leak", 0.1), h=H, gen=gen)
    pools = [make() for _ in range(3)]
    parts = [slice(None)] if ego else [slice(0, P), slice(P, 2 * P)]  # skill per channel
    n = P if ego else 2 * P
    auto = kind == "map auto"
    ctrl = torch.zeros(2, dtype=torch.float64)  # controllability per channel (map auto)
    if kind.startswith("map"):  # cell i: the value if the agent is at i, from the food channel
        value = EstimatorLayer(2 * P if auto else P, P, k=1, shared=kind != "map", bound=None,
            h=H, gen=gen)
    else:
        value = EstimatorLayer(n, 1, k=1 if kind == "linear" else 32, shared=False, bound=None,
            h=H, gen=gen)

    def where(o):
        """Value-map weights (1, P) from activity above ACTIVE (noise alone would spread them
        over every cell) in the agent channel, or (map auto) in every channel weighted by its
        controllability: readout and learning gate."""
        if auto:
            share = ctrl / ctrl.sum() if ctrl.sum() > 0 else torch.full((2,), 0.5)
            g = (share[:, None] * (o.reshape(2, P) - ACTIVE).clamp(min=0)).sum(0)
        else:
            g = (o[:P] - ACTIVE).clamp(min=0)
        return (g / g.sum().clamp(min=1e-6))[None]

    def food(o):
        """Value-cell inputs: the food channel (1, P, P) as is, or (shared map) rotated so that
        each cell reads it relative to its own pixel; map auto, every channel rotated (1, P,
        2P)."""
        if auto:
            return torch.cat([o[:P][ROT], o[P:][ROT]], 1)[None]
        return o[P:][ROT][None] if kind == "map shared" else o[P:][None].expand(P, -1)[None]

    def U(o):
        """Value of a frame."""
        if kind.startswith("map"):
            return float((where(o) * value.estimate(food(o))[1]).sum())
        return float(value.estimate(value.inputs(o[None]))[1][0, 0])

    def learn_value(o, target):
        """One TD step toward a scalar target."""
        if kind.startswith("map"):
            value.step(food(o), torch.full((1, P), target, dtype=o.dtype), where(o))
        else:
            value.step(o[None], torch.tensor([[target]], dtype=o.dtype))

    depth = int(spec["policy"].split()[-1]) if "rollout" in spec["policy"] else 1

    def imagine(o, u):
        """The next frame under action u, by its pool."""
        return pools[u + 1].estimate(pools[u + 1].inputs(o[idx][None]))[1][0]

    def score(o, u):
        """Best discounted value along an imagined greedy rollout starting with action u."""
        x = imagine(o, u)
        best = U(x)
        for d in range(1, depth):
            x = max((imagine(x, v) for v in (-1, 0, 1)), key=U)
            best = max(best, GAMMA ** d * U(x))
        return best

    o, r, rewards, used, renewed = env.observe(), 0.0, [], np.zeros(3), 0
    age, strikes = np.zeros(3), np.zeros(3, int)  # frames since created, low-skill checks
    for t in range(STEPS):
        # Act
        if spec["policy"] == "random" or rng.random() < EPS and spec["policy"] != "oracle":
            u = int(rng.integers(3)) - 1
        elif spec["policy"] == "oracle":
            u = 0 if env.offset() == 0 else 1 if env.offset() <= P // 2 else -1
        else:
            q = np.array([U(torch.as_tensor(env.frame(env.agent + u, env.food)))
                if "true" in spec["policy"] else score(o, u) for u in (-1, 0, 1)])
            if spec.get("curious"):  # try actions whose model has little skill
                q = q + BONUS * np.array([max(0.0, 1 - q_.skill()) for q_ in pools])
            u = int(rng.choice(np.flatnonzero(q == q.max()))) - 1
        if auto:  # controllability: how much the action pools disagree, per channel
            spread = torch.stack([imagine(o, v) for v in (-1, 0, 1)]).var(0)
            ctrl += 0.01 * (spread.reshape(2, P).mean(1) - ctrl)
        r_next = env.step(u)
        o_next = env.observe()

        # Learn: the acting pool predicts the next frame (familiar frames only, when set); the
        # value takes its TD target
        L, X = pools[u + 1], o[idx][None]
        gate = 1.0
        if "familiar" in spec["policy"] and used[u + 1] >= WARM:
            e = o_next - L.estimate(L.inputs(X))[1][0]
            active = o[idx].amax(-1) > ACTIVE
            a = (e * e >= L.theta ** 2 * (L.v + L.eps))[active]
            gate = float(a.double().mean() <= LIMIT) if len(a) else 1.0
        used[u + 1] += gate
        L.step(X, o_next[None], gate)

        # Renew: a pool whose skill on a channel falls far below its peers' has failed
        age += 1
        if spec.get("renew") and t % 500 == 0:
            low = np.zeros(3, bool)
            for c in parts:
                skill = np.array([q.skill(c) for q in pools])
                low |= skill < np.median(skill) - MARGIN
            strikes[:] = np.where(low & (age >= MATURE), strikes + 1, 0)
            for k in np.flatnonzero(strikes >= STRIKES):
                pools[k], used[k], age[k], strikes[k] = make(), 0, 0, 0
                renewed += 1
        learn_value(o, r + GAMMA * U(o_next))
        o, r = o_next, r_next
        rewards.append(r)
    quarter = STEPS // 4
    return dict(spec, renewed=renewed, early=100 * float(np.mean(rewards[:quarter])),
        rate=100 * float(np.mean(rewards[-quarter:])))


def main():
    """Every policy, 3 seeds."""
    from capacity import lower_priority
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, os.cpu_count() // 2)
    specs = [dict(view="ego", policy=p) for p in POLICIES]
    specs += [dict(view="allo", policy=p) for p in ("random", "oracle")]
    specs += [dict(view="allo", policy=p, value=v) for p, v in product(("agent, true model",
        "agent familiar, rollout 4"), ("linear", "branches", "map", "map shared"))]
    specs = [dict(s, seed=seed) for s in specs for seed in (0, 1, 2)]
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(run, specs, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "forage.json").write_text(json.dumps(rows) + "\n")
    for key in dict.fromkeys((r["view"], r["policy"], r.get("value", "")) for r in rows):
        e, v = ([r[k] for r in rows if (r["view"], r["policy"], r.get("value", "")) == key]
            for k in ("early", "rate"))
        print(*key, f"first quarter {min(e):.2f}-{max(e):.2f}, last {min(v):.2f}-{max(v):.2f}")


if __name__ == "__main__":
    main()
