"""Recruiting per-dynamic pools without labels on the action world.

A bank of BANK pools; cells read this frame's patch only (as in dynamics.py), no action input.
Each frame, by pool surprise rates (smoothed at SMOOTH, from last frame):
- familiar: the trained pool with the lowest rate counts as familiar; it learns.
- novel: no trained pool is familiar. After `streak` novel frames in a row the novice learns,
  recruited from the bank when there is none; shorter bursts train nothing. After WARM learning
  frames the novice joins the trained pools.
- release: a novice not trained within TIMEOUT frames, and (when pruning) a trained pool that
  won fewer than WINS frames in its first GRACE frames, is reset to the bank. Lifetime wins,
  not recent use, so dynamics that are absent for a while are kept.
- merge: when at least MERGE of a trained pool's wins came on frames where another pool with
  more wins was also familiar, the pair is redundant; the weaker pool is released and the
  survivor learns those frames from then on.
  With a full bank and no novice, the winner learns.

Familiarity tests:
- relative (rule basic): rate = mean surprise over all cells; familiar when within RECRUIT times
  the pool's baseline, which tracks its rate while it wins.
- absolute: rate = surprise among active cells (a patch pixel above ACTIVE); familiar when at
  most LIMIT.

Test: no labels; route by the lowest recent surprise rate among trained pools (dynamics.route).
Scores: R², pools used, purity (share of a pool's learning frames from its main action), and how
often routing picks a pool whose main action is the current one.

Usage: python scripts/recruit.py [WORKERS] -> results/estimator/recruit.json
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

import dynamics  # noqa: E402
from arlu.layer import EstimatorLayer  # noqa: E402
from dynamics import IDX, inputs, route  # noqa: E402
from world import H, P, RAD, TEST, TRAIN, r2  # noqa: E402


OUT = ROOT / "results" / "estimator"
BANK, WARM, RECRUIT, SMOOTH, BASE = 10, 100, 3.0, 0.5, 0.01
TIMEOUT, WINS, GRACE, LIMIT, ACTIVE, MERGE = 1000, 100, 2000, 0.25, 0.5, 0.5
RULES = {  # test, novel frames in a row before the novice learns, releases, pruning, merging
    "basic": dict(test="relative", streak=1, release=False, prune=False, merge=False),
    "absolute": dict(test="absolute", streak=1, release=False, prune=False, merge=False),
    "absolute sustained": dict(test="absolute", streak=5, release=True, prune=False,
        merge=False),
    "absolute sustained+prune": dict(test="absolute", streak=5, release=True, prune=True,
        merge=False),
    "absolute sustained+prune+merge": dict(test="absolute", streak=5, release=True, prune=True,
        merge=True),
}


def run(spec):
    """Train a bank with recruitment; test with surprise routing among trained pools."""
    torch.set_num_threads(1)
    dynamics.SWITCH = spec["switch"]
    rule = RULES[spec["rule"]]
    absolute = rule["test"] == "absolute"
    rng = np.random.default_rng(spec["seed"])
    gen = torch.Generator().manual_seed(spec["seed"])
    make = lambda: EstimatorLayer(2 * RAD + 1, P, h=H, gen=gen)  # noqa: E731
    pools = [make() for _ in range(BANK)]
    rate, base, wins = np.ones(BANK), np.ones(BANK), np.zeros(BANK, int)
    warm, since, count = np.zeros(BANK, int), np.zeros(BANK, int), np.zeros((BANK, 3), int)
    trained, free, novice, streak, released = [], list(range(BANK)), None, 0, 0
    co = np.zeros((BANK, BANK), int)  # frames on which both pools were familiar

    def release(k):
        """Reset a pool and return it to the bank."""
        nonlocal released
        pools[k], rate[k], base[k], wins[k], warm[k], count[k] = make(), 1, 1, 0, 0, 0
        co[k], co[:, k] = 0, 0
        free.append(k)
        released += 1

    # Training: the familiar winner learns; on sustained novelty, the novice
    O, _, lab, acts = dynamics.frames(rng, "action", TRAIN)
    for t in range(1, TRAIN):
        w = min(trained, key=lambda k: rate[k]) if trained else None
        familiar = w is not None and rate[w] <= (LIMIT if absolute else RECRUIT * base[w])
        streak = 0 if familiar else streak + 1
        if not familiar and streak >= rule["streak"] and novice is None and free:
            novice = free.pop(0)
            since[novice] = t
        learner = w if familiar else novice if streak >= rule["streak"] else None
        if learner is None and novice is None and not free:  # bank full: the winner learns
            learner = w

        X, T = inputs(O, t, "pools", acts), O[t + 1][None]
        active = (O[t][IDX].amax(-1) > ACTIVE).to(X.dtype) if absolute else torch.ones(P)
        for k in trained + ([novice] if novice is not None else []):
            _, a = pools[k].step(X, T, float(k == learner))
            frac = float((a[0] * active).sum() / max(float(active.sum()), 1.0))
            rate[k] += SMOOTH * (frac - rate[k])
        if learner is not None:
            count[learner, acts[t]] += 1
        if familiar:
            base[w] += BASE * (rate[w] - base[w])
            wins[w] += 1
            for k in trained:
                if k != w and rate[k] <= LIMIT:
                    co[w, k] += 1
                    co[k, w] += 1
        elif learner is not None and learner == novice:
            warm[novice] += 1
            if warm[novice] >= WARM:
                trained, base[novice], since[novice] = trained + [novice], rate[novice], t
                novice = None

        # Release a stalled novice and, when pruning, trained pools that rarely win
        if rule["release"] and novice is not None and t - since[novice] > TIMEOUT:
            release(novice)
            novice = None
        if rule["prune"]:
            for k in [k for k in trained if t - since[k] == GRACE and wins[k] < WINS]:
                trained.remove(k)
                release(k)
        if rule["merge"] and t % 100 == 0:  # the weaker of a redundant pair is absorbed
            for j, k in [(j, k) for j in trained for k in trained if wins[j] >= wins[k] > 0
                    and j != k and co[j, k] >= MERGE * wins[k]]:
                if j in trained and k in trained:
                    trained.remove(k)
                    release(k)

    # Test: route among trained pools by lowest recent surprise
    O, F, lab, acts = dynamics.frames(rng, "action", TEST)
    Z, A = (np.empty((len(trained), TEST - 1, P)) for _ in range(2))
    for t in range(1, TEST):
        X, T = inputs(O, t, "pools", acts), O[t + 1][None]
        for i, k in enumerate(trained):
            z, a = pools[k].step(X, T, 0.0)
            Z[i, t - 1], A[i, t - 1] = z[0].numpy(), a[0].numpy()
    Zr, W = route(Z, A, None, "action")
    main = count[trained].argmax(1)  # each trained pool's main action
    right = (main[:, None] == acts[1:TEST][None]).astype(float)  # (pools, T - 1)
    used = count[trained]
    return dict(spec, pools=len(trained), released=released, r2=float(r2(Zr, F[2:TEST + 1])),
        purity=float(used.max(1).sum() / used.sum()), main=main.tolist(),
        pick=float((W[:, :, 0] * right).sum(0).mean()), counts=count.tolist())


def main():
    """Each rule at switch probabilities 0.005, 0.02, 0.05; 3 seeds."""
    from capacity import lower_priority
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, os.cpu_count() // 2)
    specs = [dict(rule=r, switch=s, seed=seed) for r, s, seed in product(RULES, (0.005, 0.02,
        0.05), (0, 1, 2))]
    with Pool(workers, initializer=lower_priority) as pool:
        rows = pool.map(run, specs, chunksize=1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "recruit.json").write_text(json.dumps(rows) + "\n")
    for r in rows:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()
            if k != "counts"})


if __name__ == "__main__":
    main()
