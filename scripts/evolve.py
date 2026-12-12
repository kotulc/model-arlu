"""Evolve agent traits: (mu + lambda) selection on the mean normalised score across the suite.

Genome: the agent's traits (`arlu.agent.TRAITS`). Each generation evaluates every genome on
every environment with a fresh seed (parents again too); fitness is the mean normalised score
over all of a genome's evaluations, so lucky single runs are diluted as parents age. The best
`MU` survive; `LAMBDA` children are uniform crossovers of two survivors, then mutated.

Training environments may be a subset (the rest held out); at the end the best genome and the
defaults are tested on every environment with fresh seeds.

Usage: python scripts/evolve.py [GENERATIONS] [STEPS] [WORKERS] [ENV,ENV,...]
    -> results/agent/evolve-<envs>.json
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

from capacity import lower_priority
from envs import ENVS
from suite import OUT, normalised, run
from arlu.agent import TRAITS  # noqa: E402 (suite puts the repo on the path)


MU, LAMBDA, RATE, TEST = 4, 6, 0.3, dict(seeds=(100, 101, 102), steps=10000)
GENES = dict(radius=("int", 1, 2), k=("int", 1, 8), leak=("lin", 0.0, 0.5),
    eta=("log", 0.1, 2.0), theta=("log", 1.0, 4.0), gamma=("lin", 0.5, 0.99),
    explore=("log", 0.01, 0.3), depth=("int", 1, 8), bonus=("lin", 0.0, 2.0),
    warm=("log", 50, 2000), limit=("lin", 0.05, 0.6), active=("lin", 0.3, 0.8),
    ctrl_rate=("log", 0.001, 0.1), h=("log", 0.01, 1.0), pooling=("cat", "mean", "surprise"),
    plan=("cat", "mean", "max"), hist=("int", 0, 2))


def mutate(genome, rng, rate=RATE):
    """Each gene changes with probability `rate`: log genes by a factor exp(N(0, 0.3)), linear
    by N(0, 0.1 range), integers by +-1, categories to a random choice; clipped to range."""
    child = dict(genome)
    for name, (kind, *span) in GENES.items():
        if rng.random() >= rate:
            continue
        v = child[name]
        if kind == "cat":
            v = span[rng.integers(len(span))]
        elif kind == "log":
            v = float(np.clip(v * np.exp(0.3 * rng.standard_normal()), *span))
        elif kind == "lin":
            v = float(np.clip(v + 0.1 * (span[1] - span[0]) * rng.standard_normal(), *span))
        else:
            v = int(np.clip(v + rng.choice((-1, 1)), *span))
        child[name] = int(round(v)) if name == "warm" else v
    return child


def cross(a, b, rng):
    """Uniform crossover: each gene from either parent."""
    return {name: (a if rng.random() < 0.5 else b)[name] for name in GENES}


def job(args):
    """One genome on one environment: normalised score."""
    traits, name, seed, steps = args
    return normalised(name, run(name, traits, seed, steps), steps)


def main():
    """Evolve, saving every generation's genomes and scores."""
    gens = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, os.cpu_count() // 2)
    train = sys.argv[4].split(",") if len(sys.argv) > 4 else list(ENVS)
    path = OUT / f"evolve-{'-'.join(train)}.json"
    rng = np.random.default_rng(0)
    base = {name: TRAITS[name] for name in GENES}

    # Start: the defaults and heavily mutated copies; scores: per genome, per environment
    pop = [base] + [mutate(base, rng, 0.8) for _ in range(MU + LAMBDA - 1)]
    scores, log = [{n: [] for n in train} for _ in pop], []
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(workers, initializer=lower_priority) as pool:
        for g in range(gens):
            # Evaluate everyone on this generation's seed
            jobs = [(traits, n, g, steps) for traits in pop for n in train]
            out = iter(pool.map(job, jobs, chunksize=1))
            for s in scores:
                for n in train:
                    s[n].append(next(out))
            fit = [float(np.mean([np.mean(v) for v in s.values()])) for s in scores]
            log.append([dict(traits=p, fitness=f, scores={n: list(v) for n, v in s.items()})
                for p, f, s in zip(pop, fit, scores)])
            path.write_text(json.dumps(dict(train=train, log=log)) + "\n")
            best = int(np.argmax(fit))
            print(g, f"best {fit[best]:.3f}", {n: round(float(np.mean(v)), 2)
                for n, v in scores[best].items()}, pop[best], flush=True)

            # Select the survivors, breed the children
            keep = np.argsort(fit)[::-1][:MU]
            parents, kept = [pop[i] for i in keep], [scores[i] for i in keep]
            pairs = [rng.choice(MU, 2, replace=False) for _ in range(LAMBDA)]
            children = [mutate(cross(parents[i], parents[j], rng), rng) for i, j in pairs]
            pop, scores = parents + children, kept + [{n: [] for n in train} for _ in children]

        # Test the best genome and the defaults everywhere, fresh seeds
        genomes = dict(best=pop[0], default=base)
        jobs = [(genomes[k], n, s, TEST["steps"]) for k in genomes for n in ENVS
            for s in TEST["seeds"]]
        out = iter(pool.map(job, jobs, chunksize=1))
        test = {k: {n: [next(out) for _ in TEST["seeds"]] for n in ENVS} for k in genomes}
    path.write_text(json.dumps(dict(train=train, log=log, test=test, best=pop[0])) + "\n")
    for k, v in test.items():
        print(k, {n: [round(x, 2) for x in xs] for n, xs in v.items()})


if __name__ == "__main__":
    main()
