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


def test_it_learns_to_catch():
    args = quick.parser().parse_args(["--steps", "5000", "--gamma", "0.9", "--lam", "0.8"])
    rate = quick.run((args, "catch", 0))["rate"]
    assert rate[-1] > rate[0] + 30


def test_practice_leaves_the_real_stream_alone():
    args = quick.parser().parse_args([])
    m, rng = quick.Quick(args, 2, 6, 3, 0), np.random.default_rng(0)
    for t in range(30):
        m.step(rng.random((2, 6, 6)) < 0.1, float(t % 5 == 0))
    before = m.E.copy(), m.use.copy(), m.idx[:m.n].copy(), m.told.copy(), m.t, m.m, m.last
    W = m.W.copy()
    m.practice(rng.random((2, 6, 6)) < 0.1, lambda a: (rng.random((2, 6, 6)) < 0.1, float(rng.random() < 0.3)), 3)
    after = m.E, m.use, m.idx[:m.n], m.told, m.t, m.m, m.last
    assert all(np.array_equal(a, b) for a, b in zip(before, after)) and not np.array_equal(W, m.W)
