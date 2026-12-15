"""Frozen circuits as building blocks: how deep can they be stacked, and which kinds are worth having?

Circuits of scripts/fast.py on four inputs. Kept ones answer along, and half of the new circuits can read
their answers as further inputs; the new circuit with the least error is judged on noiseless tests.
- tower: level after level, four new problems, each a random function of two from the level below
  ("library" reads everything kept so far, "alone" only the four inputs).
- kits: hard problems learned with twelve kept circuits of one kind.

Usage: python scripts/skills.py tower|kits [WORKERS] -> results/estimator/skills-<STUDY>.json
"""
import json
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np

from circuits import ROOT, SIGMA, lower_priority
from problems import (INPUTS, PAIRS, SKIP, Problem, answers, bits, combine, delay, flip, function,
    hold, logic, machine, signals, skill, tests)

from fast import play, train


CIRCUITS, SEEDS = 8, 40
LEVELS, WIDTH, STEPS = 6, 4, 12000
KITS = ("none", "delays", "XOR", "AND and OR", "states", "mixed", "random skills")
HARD = ("parity 4", "logic 4", "5 steps ago", "XOR of two delays", "count to 3", "machine 4",
    "machine 6")
KIT_STEPS = 6000


def extend(X, kept):
    """Inputs (steps, INPUTS) followed by the answers of the kept circuits, each of which read as many
    of these channels as it knew."""
    X = np.concatenate([X, np.zeros((len(X), len(kept)))], 1)
    for k, (c, m) in enumerate(kept):
        X[:, INPUTS + k] = play(c, m, np.ascontiguousarray(X[:, :c.last.shape[1]]))
    return X


def learn(problem, kept, X, Xt, seed):
    """The best new circuit for a problem (the circuits, its index), and whether it passes the tests
    Xt (tests, steps, INPUTS). X: noisy inputs; both already extended by the kept circuits."""
    chance = np.ones((CIRCUITS, X.shape[1]))
    chance[:, INPUTS:] = 0.0
    chance[::2, INPUTS:] = 1.0
    c = train(X, signals(answers(problem, X[:, :INPUTS] > 0)), CIRCUITS, chance, seed)
    m = int(c.error.argmin())
    good = [np.abs(play(c, m, x) - signals(answers(problem, x[:, :INPUTS] > 0)))[SKIP:] < 0.5
        for x in Xt]
    return (c, m), bool(np.all(good)), float(np.mean(good))


def data(steps, rng):
    """Noisy inputs to learn from, and noiseless test sequences."""
    return signals(bits(steps, rng)) + SIGMA * rng.standard_normal((steps, INPUTS)), signals(tests(rng))


def balanced(make):
    """The first problem from `make` whose answer isn't nearly always the same."""
    while True:
        p = make()
        if 0.2 < answers(p, bits(400, np.random.default_rng(0))).mean() < 0.8:
            return p


def tower(way, seed):
    """Per level: the share of problems passed, and of test answers right."""
    rng, kept, out, level = np.random.default_rng(seed), [], [], []
    for h in range(LEVELS):
        level = [balanced(lambda: combine(*(level[i] for i in rng.choice(WIDTH, 2, replace=False)),
            rng) if h else skill(rng)) for _ in range(WIDTH)]
        X, Xt = data(STEPS, rng)
        wide, wide_t = extend(X, kept), np.stack([extend(x, kept) for x in Xt])
        runs = [learn(p, kept, wide, wide_t, 100 * seed + 10 * h + k) for k, p in enumerate(level)]
        out.append([float(np.mean([r[i] for r in runs])) for i in (1, 2)])
        kept += [r[0] for r in runs] if way == "library" else []
    return out


def kit(kind, rng):
    """Twelve small problems of one kind."""
    tables = dict([("XOR", ((0, 1, 1, 0), (1, 0, 0, 1))), ("AND and OR", ((0, 0, 0, 1), (0, 1, 1, 1)))])
    if kind == "delays":
        return [delay(c, d) for c, d in product(range(INPUTS), (1, 2, 3))]
    if kind in tables:
        return [function(p, t) for p, t in product(PAIRS, tables[kind])]
    if kind == "states":
        return [make(*p) for p, make in product(PAIRS, (flip, hold))]
    if kind == "mixed":
        return [kit(k, rng)[i] for k in KITS[1:5] for i in rng.choice(12, 3, replace=False)]
    return [skill(rng) for _ in range(12)] if kind == "random skills" else []


def hard(name, rng):
    """A hard problem on the four inputs."""
    a, b = rng.permutation(INPUTS)[:2].tolist()
    every = range(INPUTS)
    if name == "XOR of two delays":
        one, two = delay(a, 2), delay(b, 4)
        return Problem(name, (one.first, two.first), lambda m, x: (one.step(m[0], x),
            two.step(m[1], x)), lambda m: one.answer(m[0]) ^ two.answer(m[1]))
    if name == "count to 3":
        return Problem(name, 0, lambda m, x: 0 if x[a] & x[b] else (m + x[a]) % 3, lambda m: m == 2)
    if name[:7] == "machine":
        return machine(int(name[-1]), rng, inputs=(a, b))[0]
    return {"parity 4": function(every, [bin(k).count("1") % 2 for k in range(16)]),
        "logic 4": function(every, logic(4, rng)), "5 steps ago": delay(a, 5)}[name]


def kits(kind, seed):
    """Which hard problems are passed with a kit, and whether its skills were learned."""
    rng = np.random.default_rng(seed)
    goals, (X, Xt) = [hard(name, rng) for name in HARD], data(STEPS, rng)
    runs = [learn(p, [], X, Xt, 100 * seed + k) for k, p in enumerate(kit(kind, rng))]
    kept, (X, Xt) = [r[0] for r in runs], data(KIT_STEPS, rng)
    wide, wide_t = extend(X, kept), np.stack([extend(x, kept) for x in Xt])
    return dict(learned=float(np.mean([r[1] for r in runs])) if runs else 1.0,
        passed=[learn(p, kept, wide, wide_t, 100 * seed + 50 + k)[1] for k, p in enumerate(goals)])


def job(args):
    """One run of a study."""
    study, way, seed = args
    return dict(way=way, seed=seed, result=dict(tower=tower, kits=kits)[study](way, seed))


def main():
    """Every way of a study on the same seeds, in parallel."""
    study = sys.argv[1] if len(sys.argv) > 1 else "tower"
    ways, first = dict(tower=(("alone", "library"), 8100), kits=(KITS, 9100))[study]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 10, initializer=lower_priority) as pool:
        rows = pool.map(job, product([study], ways, range(first, first + SEEDS)), chunksize=1)
    (ROOT / "results" / "estimator" / f"skills-{study}.json").write_text(json.dumps(rows) + "\n")
    if study == "kits":
        print(f"{'passed':14}", *(f"{name:>18}" for name in HARD), "  mean  kit learned")
    for way in ways:
        some = [r["result"] for r in rows if r["way"] == way]
        if study == "tower":
            v = np.mean(some, 0)
            print(f"{way:8} passed", v[:, 0].round(2), "answers right", v[:, 1].round(3))
            continue
        v = np.mean([r["passed"] for r in some], 0)
        print(f"{way:14}", *(f"{x:18.2f}" for x in v), f"{v.mean():6.2f}",
            f"{np.mean([r['learned'] for r in some]):6.2f}")


if __name__ == "__main__":
    main()
