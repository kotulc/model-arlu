"""The core for nearly empty frames (scripts/quick.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import quick


def seen(f, last, near=0):
    K, N, _ = f.shape
    slot, W = quick.slots(N, near)
    D = 1 + K * N * N + (K * (K + 1) // 2 + K * K) * W ** 2
    idx = np.zeros(quick.FEW, np.int64)
    n = quick.look(f, last, np.full(D, -1), 0, idx, slot, W)
    assert idx[:n].max() < D and len(set(idx[:n])) == n
    return set(idx[:n].tolist()), 1 + K * N * N


def test_what_is_relative_to_what_is_the_same_anywhere():
    f = np.zeros((2, 8, 8), bool)
    f[0, 2, 2] = f[1, 3, 5] = f[1, 2, 4] = True
    moved = np.roll(f, (3, 1), (1, 2))
    (a, places), (b, _) = seen(f, f), seen(moved, moved)
    assert {i for i in a if i >= places} == {i for i in b if i >= places}
    assert {i for i in a if 0 < i < places}.isdisjoint(i for i in b if i < places and i)


def test_far_distances_share_a_slot_and_near_ones_do_not():
    slot, W = quick.slots(21, 4)
    assert len(set(slot[20 - 4:20 + 5])) == 9 and W < 41
    assert (np.diff(slot) >= 0).all() and slot[0] == 0 and slot[-1] == W - 1


def life(steps=400, A=2, **traits):
    args = quick.parser().parse_args(["--steps", str(steps)])
    vars(args).update(traits)
    return quick.Quick(args, 1, 5, A, 0)


def test_practice_carries_a_reward_back():
    """Three places in a row, then a reward and a new start: the first place hears of it, less than the last, and by the right amount."""
    m, f = life(3000, A=1, gamma=0.8, curious=0), np.eye(25, dtype=bool).reshape(25, 1, 5, 5)
    for t in range(3000):
        m.step(f[t % 3], float(t % 3 == 0 and t > 0), t % 3 == 0 and t > 0)
    said = []
    for k in range(3):
        m.read(f[k], m.W, 10 ** 6 + k)
        said.append(m.p[0, 1] * m.most)
    assert np.allclose(said, [0.64, 0.8, 1], atol=0.1), said


def test_a_test_teaches_nothing():
    m, rng = life(), np.random.default_rng(0)
    frame = lambda: rng.random((1, 5, 5)) < 0.1
    for t in range(200):
        m.step(frame(), float(t % 5 == 0))
    W, use, t = m.W.copy(), m.use.copy(), m.t
    for _ in range(20):
        m.test(frame())
    assert np.array_equal(W, m.W) and np.array_equal(use, m.use) and t == m.t


def test_it_learns_to_catch():
    args = quick.parser().parse_args(["--steps", "5000", "--gamma", "0.9"])
    rate = quick.run((args, "catch", 0))["rate"]
    assert rate[-1] > rate[0] + 30, rate
