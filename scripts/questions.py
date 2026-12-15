"""Do answers to other questions help with a state that can't be seen?

Random machines (scripts/problems.py): two inputs move a hidden state, and questions about it are to be
answered. Every question has CIRCUITS circuits (scripts/fast.py); the one with the least error answers.
- given: the world asks 2 to 4 questions about the same machine. Each group answers alone, or reads
  what the other questions' last answers were. Tested running freely, on their own answers.
- own: there is one question only. While it is still answered wrong, every EVERY steps a question is
  added that the population can check by itself: "what will the next answer be, if these inputs are on
  and those off?", for random inputs. Once ROOM questions are in use, the worst starts anew. All groups
  read all last answers. Also on the twelve puzzles, which need no such help.

Usage: python scripts/questions.py given|own [WORKERS] -> results/estimator/questions-<STUDY>.json
"""
import json
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np
import torch
from numba import njit

import grow  # noqa: F401 (adds its puzzles to memory.TASKS)
import memory
from circuits import ROOT, SIGMA, lower_priority
from problems import SKIP, answers, bits, machine, signals, tests

from fast import SIZE, TOL, Circuits, answer, correct, create, draw, renew, rested, train


CIRCUITS, EVERY, ROOM = 8, 1500, 8
STATES, ASKED, GIVEN_STEPS = (3, 4, 6, 8), (2, 3, 4), 24000
WAYS = {"alone": (CIRCUITS, 0), "alone, 72 circuits": (CIRCUITS * (1 + ROOM), 0),
    "own questions": (CIRCUITS, ROOM)}  # circuits per question, room for questions
OWN = {**{f"machine {n}": 48000 for n in STATES}, **{name: 12000 for name in memory.TASKS}}
SEEDS = {"given": (30, 10000), "own": (40, 11000)}


def shared(X, T, q):
    """Inputs (steps, n) followed by the last answers T (steps, questions) to all questions but q."""
    last = np.concatenate([np.zeros((1, T.shape[1])), T[:-1]])
    return np.concatenate([X, np.delete(last, q, 1)], 1)


@njit(cache=True)
def together(groups, Xt, share):
    """Answers (tests, steps, questions) of one circuit per question, running freely."""
    Q, n = groups.w.shape[0], Xt.shape[2]
    out = np.zeros((Xt.shape[0], Xt.shape[1], Q))
    for s in range(len(Xt)):
        c, x = rested(groups), np.zeros(groups.last.shape[1])
        for t in range(Xt.shape[1]):
            x[:n] = Xt[s, t]
            for q in range(Q):
                if share and t:
                    x[n:n + q], x[n + q:] = out[s, t - 1, :q], out[s, t - 1, q + 1:]
                out[s, t, q] = answer(c, q, t, x)
    return out


def given(case, seed):
    """Shares of questions passed, and of test answers right, alone and shared."""
    states, asked = case
    rng = np.random.default_rng([seed, states, asked])
    problems = machine(states, rng, asked)
    X, Xt = bits(GIVEN_STEPS, rng, 2, 0.4), tests(rng, 2, 0.4)
    T = signals(np.stack([answers(p, X) for p in problems], 1))
    Tt = signals(np.stack([[answers(p, x) for p in problems] for x in Xt]).transpose(0, 2, 1))
    X, out = signals(X) + SIGMA * rng.standard_normal(X.shape), {}
    for way in ("alone", "shared"):
        best = []
        for q in range(asked):
            x = X if way == "alone" else shared(X, T, q)
            c = train(x, T[:, q].copy(), CIRCUITS, np.ones((CIRCUITS, x.shape[1])), 10 * seed + q)
            best.append([v[c.error.argmin()] for v in c])
        chosen = Circuits(*(np.stack(v) for v in zip(*best)))
        right = np.abs(together(chosen, signals(Xt), way == "shared") - Tt)[:, SKIP:] < 0.5
        out[way] = [float(right.all((0, 1)).mean()), float(right.mean())]
    return out


@njit(cache=True)
def pose(when, q):
    """Question q gets a new random condition: 1 to 3 inputs (tests, n) that are to be on or off."""
    n = when.shape[1]
    for _ in range(50):  # unlike the others, if possible
        new = np.zeros(n)
        for i in np.random.permutation(n)[:np.random.randint(1, min(3, n) + 1)]:
            new[i] = 1.0 if np.random.random() < 0.5 else -1.0
        if not np.array([np.all(when[k] == new) for k in range(1, len(when)) if k != q] + [False]).any():
            break
    when[q] = new


@njit(cache=True)
def ask(X, clean, T, Xt, Tt, count, room, seed):
    """A population that adds its own questions while it is wrong. Question 0 is the real one. Returns
    whether the tests are passed, the share of answers right, and the number of questions added."""
    np.random.seed(seed)
    n, Q = X.shape[1], 1 + room
    c, C = create(Q * count, n + 1 + Q), n + 1 + Q  # channels: inputs, the truth now, last answers
    chance, when, age = np.zeros(C), np.zeros((Q, n)), np.zeros(Q)
    chance[:n] = 1.0
    said, x, used, lead = np.zeros(Q), np.zeros(C), 1, np.arange(Q) * count
    for m in range(count):
        draw(c, m, chance)
    for t in range(len(X)):
        for q in range(used):
            x[:n], x[n], x[n + 1:] = X[t], T[t] if q else 0.0, said  # own questions come after the truth
            held = q > 0 and t > 0 and age[q] > 0
            for i in range(n):
                held = held and when[q, i] * clean[t, i] >= 0
            for m in range(q * count, (q + 1) * count):
                if held:  # its question of the last step has just been answered
                    correct(c, m, t - 1, T[t])
                answer(c, m, t, x)
                if not q:
                    correct(c, m, t, T[t])
                if (t + 1) % 250 == 0:
                    renew(c, m, chance)
            age[q] += 1
            lead[q] = q * count + c.error[q * count:(q + 1) * count].argmin()
        for q in range(used):
            said[q] = c.memory[lead[q], 0]

        # Still wrong: one more question, or a new one in place of the worst
        if room and (t + 1) % EVERY == 0 and c.error[lead[0]] > TOL ** 2:
            q = 0
            if used < Q:
                q, used = used, used + 1
                chance[n:n + 1 + used] = 1.0
            else:
                for k in range(1, Q):
                    if age[k] > 2 * EVERY and c.error[lead[k]] > TOL ** 2 and (
                            not q or c.error[lead[k]] > c.error[lead[q]]):
                        q = k
            if q:
                pose(when, q)
                said[q], age[q] = 0.0, 0
                for m in range(q * count, (q + 1) * count):
                    draw(c, m, chance)

    right = 0
    for s in range(len(Xt)):
        r, said = rested(c), np.zeros(Q)
        for t in range(Xt.shape[1]):
            new = said.copy()
            for q in range(used):
                x[:n], x[n], x[n + 1:] = Xt[s, t], new[0] if q else 0.0, said
                new[q] = answer(r, lead[q], t, x)
            said = new
            right += t >= SKIP and abs(said[0] - Tt[s, t]) < 0.5
    total = len(Xt) * (Xt.shape[1] - SKIP)
    return right == total, right / total, used - 1


def own(case, seed):
    """Per way: passed, the share of test answers right, and questions added."""
    rng, steps = np.random.default_rng(seed), OWN[case]
    if case in memory.TASKS:
        (X, T), (Xt, Tt) = memory.stream(case, steps, 1, rng), memory.stream(case, memory.LENGTH,
            memory.TESTS, rng)
        X, T, Xt, Tt = (v.double().numpy() for v in (X[:, 0], T[:, 0, 0], Xt.transpose(0, 1),
            Tt[..., 0].T))
    else:
        (p,), X, Xt = machine(int(case[-1]), rng), bits(steps, rng, 2, 0.4), tests(rng, 2, 0.4)
        T, Tt = signals(answers(p, X)), signals(np.stack([answers(p, x) for x in Xt]))
        X, Xt = signals(X), signals(Xt)
    X, Xt, T, Tt = (np.ascontiguousarray(v) for v in (X, Xt, T, Tt))
    noisy = X + SIGMA * rng.standard_normal(X.shape)
    return {way: [float(v) for v in ask(noisy, X, T, Xt, Tt, *WAYS[way], seed)] for way in WAYS}


def job(args):
    """One run of a study."""
    study, case, seed = args
    torch.set_num_threads(1)
    return dict(case=case, seed=seed, result=dict(given=given, own=own)[study](case, seed))


def main():
    """Every case on the same seeds, in parallel."""
    study = sys.argv[1] if len(sys.argv) > 1 else "own"
    (seeds, first), cases = SEEDS[study], list(OWN) if study == "own" else list(product(STATES, ASKED))
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 10, initializer=lower_priority) as pool:
        rows = pool.map(job, product([study], cases, range(first, first + seeds)), chunksize=1)
    (ROOT / "results" / "estimator" / f"questions-{study}.json").write_text(json.dumps(rows) + "\n")
    print("passed, answers right" + ", questions added" * (study == "own"))
    for case in cases:
        some = [r["result"] for r in rows if r["case"] == case]
        print(f"{str(case):12}", *(f"{way}: " + " ".join(f"{v:.2f}" for v in np.mean([r[way]
            for r in some], 0)) + "  " for way in some[0]))


if __name__ == "__main__":
    main()
