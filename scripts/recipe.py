"""One recipe on every kind of problem: arlu/circuit.py with its defaults, nothing tuned per test.

- puzzles: the twelve of scripts/prune.py.
- life: 20 problems in a row that build on each other and return (scripts/life.py), with room for copies.
- questions: 2 to 4 questions about one random machine, sharing answers (scripts/questions.py).
- joint: three machines with three questions each, then the same three again: do kept copies and
  shared answers work together?
- catch: paddle and ball under random actions (scripts/prune.py), with 8, 16, and 24 circuits per channel.
Scores are fresh tests run freely: from an empty memory, without the truth.
Acting is in scripts/act.py. Run catch with a GPU build of torch (docs/guide.md): much faster.

Usage: python scripts/recipe.py puzzles|life|questions|joint|catch [WORKERS]
-> results/estimator/recipe-<STUDY>.json
"""
import json
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np
import torch

import life
from puzzles import LENGTH, TASKS, TESTS, stream
from runs import ROOT, SIGMA, lower_priority
from envs import Catch
from problems import SKIP, answers, bits, machine, signals, tests
from prune import land

from arlu.circuit import Population
from arlu.grid import Grids


PUZZLE_STEPS, QUESTION_STEPS, PHASE, CATCH_STEPS, START = 12000, 24000, 12000, 8000, 1000
WAYS = {"neither": dict(share=False), "copies": dict(share=False, room=24), "shared answers": {},
    "both": dict(room=24)}  # of the joint test
STUDIES = {"puzzles": (list(TASKS), 20), "life": (["life"], 60),
    "questions": (list(product((4, 6, 8), (2, 3, 4))), 30), "joint": (list(WAYS), 30),
    "catch": ([8, 16, 24], 20)}  # cases, seeds
SEED = 30000


def learn(p, X, T):
    """Run population p through inputs X (steps, n) and truths T (steps, questions)."""
    for x, y in zip(X, T):
        p.step(x[:, None, None])
        p.correct(y)


def passed(p, Xt, Tt):
    """Which questions are answered right in all tests Xt (tests, steps, n), running freely: from an
    empty memory, without the truth."""
    good = np.ones(p.Q, bool)
    for X, T in zip(Xt, Tt):
        twin = p.twin(rest=True)
        Z = np.array([twin.step(x[:, None, None])[:, 0, 0] for x in X])
        good &= (np.abs(Z - T)[SKIP:] < 0.5).all(0)
    return good


def noisy(X, rng):
    """Signals with noise."""
    return X + SIGMA * rng.standard_normal(X.shape)


def puzzles(task, seed):
    """Whether one puzzle is solved."""
    rng = np.random.default_rng(seed)
    (X, T), (Xt, Tt) = (stream(task, *size, rng) for size in ((PUZZLE_STEPS, 1),
        (LENGTH, TESTS)))
    p = Population((X.shape[2], 1, 1), side=1, seed=seed)
    learn(p, noisy(X[:, 0].double().numpy(), rng), T[:, 0].double().numpy())
    return dict(passed=float(passed(p, *(v.transpose(0, 1).double().numpy() for v in (Xt, Tt)))[0]))


def lives(_, seed):
    """Tests passed over a life, from the fourth problem on: early (after START steps), at the end."""
    kinds, X, T, Xt, Tt = life.plot(20, seed)
    p, early, good = Population((X.shape[1], 1, 1), side=1, room=24, seed=seed), [], []
    for k, at in enumerate(range(0, len(X), life.STEPS)):
        test = Xt[k], Tt[k][..., None]
        learn(p, X[at:at + START], T[at:at + START, None])
        early.append(passed(p, *test)[0])
        learn(p, X[at + START:at + life.STEPS], T[at + START:at + life.STEPS, None])
        good.append(passed(p, *test)[0])
    out = dict(early=np.mean(early[3:]))
    for kind in ("new", "combined", "returns"):
        some = [g for g, k in zip(good[3:], kinds[3:]) if k == kind]
        out[kind] = np.mean(some) if some else np.nan
    return {k: float(v) for k, v in out.items()} | dict(passed=float(np.mean(good[3:])), kept=p.kept)


def world(states, asked, rng):
    """A random machine as functions that make a stream and tests: inputs and all answers."""
    problems = machine(states, rng, asked)
    def make(X):
        return signals(X), signals(np.stack([answers(q, X) for q in problems], 1))
    return (lambda steps: make(bits(steps, rng, 2, 0.4)),
        lambda: [np.stack(v) for v in zip(*(make(x) for x in tests(rng, 2, 0.4)))])


def questions(case, seed):
    """Share of the questions about one machine that are passed."""
    rng = np.random.default_rng([seed, *case])
    stream, exam = world(*case, rng)
    p, (X, T) = Population((2, 1, 1), case[1], side=1, seed=seed), stream(QUESTION_STEPS)
    learn(p, noisy(X, rng), T)
    return dict(passed=float(passed(p, *exam()).mean()))


def joint(way, seed):
    """Tests passed on the first and second visits to three machines of 4 states: early (after START
    steps), at the end."""
    rng = np.random.default_rng(seed)
    worlds = [world(4, 3, rng) for _ in range(3)]
    p, out = Population((2, 1, 1), 3, side=1, seed=seed, **WAYS[way]), []
    for stream, exam in worlds * 2:
        X, T = stream(PHASE)
        X, (Xt, Tt) = noisy(X, rng), exam()
        learn(p, X[:START], T[:START])
        early = passed(p, Xt, Tt).mean()
        learn(p, X[START:], T[START:])
        out.append([early, passed(p, Xt, Tt).mean()])
    first, second = np.mean(out[:3], 0), np.mean(out[3:], 0)
    return {f"{visit} {k}": float(v) for visit, some in (("first", first), ("second", second))
        for k, v in zip(("early", "passed"), some)} | dict(kept=p.kept)


@torch.inference_mode()
def catch(circuits, seeds):
    """Paddle right after one more move, and ball located 4 imagined steps ahead, late in a run; for
    all seeds at once."""
    envs, B, scores = [Catch(s) for s in seeds], len(seeds), [([], []) for _ in seeds]
    W, actions, rngs = Catch.W, Catch.actions, [np.random.default_rng(s) for s in seeds]
    grids = Grids([Population(Catch.shape, 2, actions, circuits, seed=s, share=False)
        for s in seeds], "cuda" if torch.cuda.is_available() else "cpu")
    frames = lambda some: np.stack([2 * o - 1 for o in some]).reshape(B, *Catch.shape)
    x = frames(env.reset() for env in envs)
    for t in range(1, CATCH_STEPS + 1):
        a = np.array([rng.integers(actions) for rng in rngs])
        y = frames(env.step(int(v))[0] for env, v in zip(envs, a))
        grids.step(x, a)
        grids.correct(y)
        x = y
        if t > CATCH_STEPS * 0.8 and any(env.by == 2 for env in envs):
            ahead = grids.imagine(x, np.tile(a, (4, 1))).cpu().numpy()
            for i, env in enumerate(envs):
                if env.by == 2:
                    at = int(np.clip(env.paddle + a[i] - 1, 0, W - 1))
                    want = np.abs(np.arange(W) - at) <= 1
                    scores[i][0].append(((ahead[0, i, 0, -1] > 0) == want).all())
                    scores[i][1].append(ahead[3, i, 1].argmax() == land(env.by, env.bx, env.vx))
    return [dict(case=circuits, seed=s, paddle=float(np.mean(paddle)), ball=float(np.mean(ball)))
        for s, (paddle, ball) in zip(seeds, scores)]


@torch.inference_mode()
def job(args):
    """One run of a study."""
    study, case, seed = args
    torch.set_num_threads(1)
    run = dict(puzzles=puzzles, life=lives, questions=questions, joint=joint)[study]
    return dict(case=case, seed=seed) | run(case, seed)


def main():
    """Every case of a study in parallel, and its means."""
    study = sys.argv[1] if len(sys.argv) > 1 else "puzzles"
    cases, seeds = STUDIES[study]
    seeds = range(SEED, SEED + seeds)
    if study == "catch":  # one batch per case, on the GPU if there is one
        rows = [r for case in cases for r in catch(case, seeds)]
    else:
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 10, initializer=lower_priority) as pool:
            rows = pool.map(job, product([study], cases, seeds), chunksize=1)
    (ROOT / "results" / "estimator" / f"recipe-{study}.json").write_text(json.dumps(rows) + "\n")
    keys = [k for k in rows[0] if k not in ("case", "seed")]
    for case in cases + (["all"] if len(cases) > 4 else []):
        some = [r for r in rows if case in (r["case"], "all")]
        print(f"{str(case):15}", *(f"{k} {np.nanmean([r[k] for r in some]):.3f} " for k in keys))


if __name__ == "__main__":
    main()
