"""Random problems for circuits: rules drawn by chance, so that nothing can be tuned to them.

A problem turns a stream of on/off inputs into on/off answers. Skills on the same inputs can be combined
into new problems.
"""
from collections import namedtuple
from itertools import product

import numpy as np


INPUTS = 4  # shared by all skills
LENGTH, TESTS, SKIP = 60, 32, 5  # of the tests: steps, sequences, unscored steps at the start
Problem = namedtuple("Problem", "kind first step answer")  # state: first, step(m, x), answer(m)


def answers(p, X):
    """Answers (steps,) to inputs X (steps, n) of 0 and 1."""
    m, out = p.first, np.zeros(len(X))
    for t, x in enumerate(X.tolist()):
        m = p.step(m, x)
        out[t] = p.answer(m)
    return out


def bits(steps, rng, n=INPUTS, share=0.5):
    """Random inputs (steps, n) of 0 and 1; all on at first, which empties most states."""
    X = (rng.random((steps, n)) < share).astype(int)
    X[0] = 1
    return X


def combine(a, b, rng):
    """A new problem: a random function of the answers to two others."""
    table = logic(2, rng)
    return Problem("combined", (a.first, b.first), lambda m, x: (a.step(m[0], x), b.step(m[1], x)),
        lambda m: table[a.answer(m[0]) + 2 * b.answer(m[1])])


def delay(c, d):
    """What input c was d steps ago."""
    return Problem("delay", (0,) * (d + 1), lambda m, x: (x[c], *m[:d]), lambda m: m[d])


def flip(a, b):
    """Input a changes the answer; a and b together switch it off."""
    return Problem("flip", 0, lambda m, x: 0 if x[a] & x[b] else m ^ x[a], lambda m: m)


def function(inputs, table):
    """A table of the inputs now."""
    return Problem("logic", 0, lambda m, x: sum(x[c] << k for k, c in enumerate(inputs)),
        lambda m: int(table[m]))


def hold(a, b):
    """What input b was when input a was last on."""
    return Problem("hold", 0, lambda m, x: x[b] if x[a] else m, lambda m: m)


def logic(n, rng):
    """A random table of n inputs that depends on all of them and isn't lopsided."""
    while True:
        table = rng.integers(0, 2, 2 ** n)
        depends = all(any(table[i] != table[i ^ 1 << k] for i in range(2 ** n)) for k in range(n))
        if depends and 0.25 <= table.mean() <= 0.75:
            return table


def machine(states, rng, questions=1, inputs=(0, 1)):
    """One random machine whose state is hidden, and that many questions about it: two inputs move it
    from state to state, both together reset it."""
    a, b = inputs
    while True:
        move, out = rng.integers(0, states, (states, 4)), rng.integers(0, 2, (questions, states))
        move[:, 3], reach = 0, {0}
        for _ in range(states):
            reach |= {int(move[s, k]) for s in reach for k in range(3)}
        apart = len({tuple(v) for v in out.T}) >= min(states, 2 ** questions - 1)
        if len(reach) == states and (out.min(1) < out.max(1)).all() and (apart or questions == 1):
            break
    return [Problem(f"machine {states}", 0, lambda m, x: int(move[m, x[a] + 2 * x[b]]),
        lambda m, row=row: int(row[m])) for row in out]


def signals(X):
    """0 and 1 as -1.0 and 1.0."""
    return np.ascontiguousarray(2.0 * X - 1)


def skill(rng):
    """A random small problem on the shared inputs."""
    kind, (a, b, c, _) = rng.choice(["logic 2", "logic 3", "delay", "flip", "hold", "machine"]), \
        rng.permutation(INPUTS).tolist()
    if kind[:5] == "logic":
        n = int(kind[-1])
        return function((a, b, c)[:n], logic(n, rng))
    if kind == "machine":
        return machine(3, rng, inputs=(a, b))[0]
    return delay(a, int(rng.integers(1, 5))) if kind == "delay" else dict(flip=flip, hold=hold)[kind](
        a, b)


def tests(rng, n=INPUTS, share=0.5):
    """Test inputs (TESTS, steps, n) of 0 and 1."""
    return np.stack([bits(LENGTH, rng, n, share) for _ in range(TESTS)])


PAIRS = [(a, b) for a, b in product(range(INPUTS), repeat=2) if a < b]
