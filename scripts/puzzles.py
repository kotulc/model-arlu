"""The twelve puzzles: memory and logic on one or a few on/off inputs.

Each puzzle: the chance of each input; an opening input, which sets a known state; the first state;
the next state; the answer. Tests are noiseless sequences, scored after the first SKIP steps.
"""
import numpy as np
import torch


TESTS, LENGTH, SKIP = 32, 40, 5  # test sequences, their length, unscored first steps
TASKS = {
    "hold": ((0.15, 0.15), (0, 1), 0, lambda m, on, off: 0 if off else m | on, lambda m: m),
    "store": ((0.3, 0.5), (1, 0), 0, lambda m, put, v: v if put else m, lambda m: m),
    "toggle": ((0.3, 0.1), (0, 1), 0, lambda m, flip, clear: 0 if clear else m ^ flip, lambda m: m),
    "count 3": ((0.4, 0.1), (0, 1), 0, lambda m, one, clear: 0 if clear else (m + one) % 3,
        lambda m: int(m == 0)),
    "delay 1": ((0.5,), (0,), (0, 0), lambda m, x: (x, m[0]), lambda m: m[1]),
    "change": ((0.5,), (0,), (0, 0), lambda m, x: (x, m[0]), lambda m: m[0] ^ m[1]),
    "delay 2": ((0.5,), (0,), (0, 0, 0), lambda m, x: (x, *m[:2]), lambda m: m[2]),
    "delay 3": ((0.5,), (0,), (0, 0, 0, 0), lambda m, x: (x, *m[:3]), lambda m: m[3]),
    "xor": ((0.5, 0.5), (0, 0), 0, lambda m, a, b: a ^ b, lambda m: m),
    "choose": ((0.5,) * 3, (0, 0, 0), 0, lambda m, s, a, b: a if s else b, lambda m: m),
    "parity 4": ((0.5,) * 4, (0,) * 4, 0, lambda m, a, b, c, d: a ^ b ^ c ^ d, lambda m: m),
    "delay 5": ((0.5,), (0,), (0,) * 6, lambda m, x: (x, *m[:5]), lambda m: m[5])}


def stream(task, length, count, rng):
    """`count` sequences: inputs (length, count, n) and answers (length, count, 1), -1 / +1."""
    chance, opening, first, step, answer = TASKS[task]
    X = (rng.random((length, count, len(chance))) < chance).astype(int)
    X[0] = opening
    T = np.zeros((length, count, 1), int)
    for i in range(count):
        m = first
        for t, x in enumerate(X[:, i].tolist()):
            m = step(m, *x)
            T[t, i] = answer(m)
    return (2.0 * torch.as_tensor(v, dtype=torch.float64) - 1 for v in (X, T))
