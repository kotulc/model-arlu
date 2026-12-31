"""The one model (scripts/mind.py) and what tells it what is on (scripts/adapters.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import adapters
import answer_cells
import live
import mind


def seen(f, last, near=0):
    K, N, _ = f.shape
    slot, W = adapters.slots(N, near)
    D = 1 + K * N * N + (K * (K + 1) // 2 + K * K) * W ** 2
    idx = np.zeros(adapters.FEW, np.int64)
    n = adapters.look(f, last, np.full(D, -1), 0, idx, slot, W)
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
    slot, W = adapters.slots(21, 4)
    assert len(set(slot[20 - 4:20 + 5])) == 9 and W < 41
    assert (np.diff(slot) >= 0).all() and slot[0] == 0 and slot[-1] == W - 1


def signals(*frames):
    see = adapters.Signals(3, twos=1)
    return see, [set(see(np.array(f, float)).tolist()) for f in frames]


def test_signals_say_what_is_on_and_how_long_ago_it_was():
    see, on = signals([1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0])
    assert all(max(v) < see.D and 0 in v for v in on)
    assert 1 in on[0] and 1 not in on[1]  # high now, then silent
    ages = [v - {0} for v in on[1:]]
    assert all(len(v) == 1 for v in ages) and ages[0] != ages[1] == ages[2] != ages[3]  # 1 step ago, 2 to 3, 4 to 7


def test_every_two_signals_have_an_input_of_their_own():
    see, on = signals([1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0])
    assert len(on[0]) == 4  # always on, two signals, both at once


def make(steps=400, D=26, A=2, **traits):
    args = live.parser().parse_args(["--steps", str(steps)])
    vars(args).update(traits)
    return mind.Mind(args, D, A, 0)


def test_practice_carries_a_reward_back():
    """Three places in a row, then a reward and a new start: the first place hears of it, less than the last, and by the right amount."""
    m, place = make(3000, A=1, gammas=[0, 0.8], curious=0, grow=0), [np.array([0, 1 + k], np.int32) for k in range(3)]
    for t in range(3000):
        m.step(place[t % 3], float(t % 3 == 0 and t > 0), t % 3 == 0 and t > 0)
    said = []
    for k in range(3):
        m.read(m.row[place[k]], m.W)
        said.append(m.says(0)[0])
        assert abs(m.p[0, 0, 1] - (k == 2)) < 0.1  # the first horizon hears only of what comes next
    assert np.allclose(said, [0.64, 0.8, 1], atol=0.1), said


def test_recent_times_are_recalled_more_often():
    m = make()
    at = np.array([m.recall(10000) for _ in range(4000)])
    assert at.min() >= 0 and at.max() < 10001
    assert 0.4 < (at > 9900).mean() < 0.6  # half of 10,000 steps, counted by their logarithm


def test_a_test_teaches_nothing():
    m, rng = make(), np.random.default_rng(0)
    some = lambda: np.unique(np.r_[0, rng.integers(1, 26, 3)]).astype(np.int32)
    for t in range(200):
        m.step(some(), float(t % 5 == 0))
    W, use, t = m.W.copy(), m.use.copy(), m.t
    for _ in range(20):
        m.test(some())
    assert np.array_equal(W, m.W) and np.array_equal(use, m.use) and t == m.t


def test_the_same_model_learns_in_different_worlds():
    args = live.parser().parse_args(["--steps", "4000"])
    assert live.run((args, "walk", 0))["score"][-1] > 0.85
    assert live.run((args, "recall", 0))["score"][-1] > 0.6
    assert np.mean([live.run((args, "catch", s))["score"][-1] for s in range(4)]) > 0.4  # single lives differ a lot


def test_things_are_seen_whole():
    f = np.zeros((2, 12, 12), bool)
    f[0, 1:4, 2:5] = f[0, 9, 9] = f[1, 6:8, 0] = True
    out = np.zeros((9, 3), np.int64)
    n = adapters.things(f, out)
    assert sorted(map(tuple, out[:n].tolist())) == [(0, 2, 3), (0, 9, 9), (1, 6, 0)] and f.sum() == 12
    see = adapters.Things(2, 12)
    first, moved = see(f), see(np.roll(f, (0, 1, 1), (0, 1, 2)))
    assert max(first.max(), moved.max()) < see.D and len(set(moved.tolist())) == len(moved)


def test_a_grown_input_is_on_when_all_it_stands_for_are():
    m = make(grow=10)
    m.n = 5
    assert m.grow(1, 2) and m.grow(5, 3)  # rows 5 (1 and 2) and 6 (1, 2 and 3)
    assert not m.grow(2, 1) and not m.grow(1, 1) and len(m.grown) == 2
    on = lambda *idx: set(mind.expand(np.array(idx, np.int32), m.tree, m.on, m.said, m.room).tolist())
    assert on(0, 1, 2) == {0, 1, 2, 5} and on(3, 2, 1) == {1, 2, 3, 5, 6} and on(1, 3) == {1, 3}


def test_inputs_are_grown_where_they_are_needed():
    """What is right is the XOR of two inputs; two more say nothing. No input alone tells anything."""
    m, rng = make(4000, D=9, grow=50), np.random.default_rng(0)
    bits, r, got = rng.integers(0, 2, 4), 0.0, []
    for t in range(4000):
        act = m.step(np.r_[0, 1 + 2 * np.arange(4) + bits].astype(np.int32), r)
        r, bits = float(act == bits[0] ^ bits[1]), rng.integers(0, 2, 4)
        got.append(r)
    where = {int(i): d for d, i in enumerate(m.row)}
    first = {(where[i] - 1) // 2 for i in m.stands(m.made and min(m.made))}
    assert np.mean(got[-1000:]) > 0.9 and first == {0, 1}


def test_whims_last_any_time_and_take_their_share():
    m, on = make(40000, grow=0), np.array([0], np.int32)
    m.read = lambda idx, W, curious=0: 0  # it always wants the first move, so any other one is a whim
    m.move, whims = 0, []
    for t in range(40000):
        m.step(on)
        whims.append(m.whim > 0)
    ends = np.flatnonzero(np.diff(np.r_[0, whims, 0]))
    lasted = ends[1::2] - ends[::2]
    assert 0.02 < np.mean(whims) < 0.08 and lasted.max() > 30 and (lasted < 10).mean() > 0.3


def test_a_life_without_reward_seeks_what_is_new():
    """A long corridor, and nothing in it: the second move leads on, the first back. How many of 300 places does it get to see?"""
    def seen(new):
        m, at, places = make(3000, D=302, A=2, grow=0, new=new), 0, set()
        for t in range(3000):
            at = min(max(at + (1 if m.step(np.array([0, 1 + at], np.int32)) else -1), 0), 300)
            places.add(at)
        return len(places)

    assert seen(0.3) == 301 and seen(0) < 150


def test_recent_tells_what_was_on_at_each_step():
    see = adapters.Recent(2, back=2)
    frames = [np.array(f, float) for f in ((1, -1), (0, 1), (0, 0))]
    first, second, third = (set(see(f).tolist()) for f in frames)
    assert first == {0, 1, 4} and second == {0, 2, 5, 8} and third == {0, 6, 9, 12}
    see.clear()
    assert set(see(frames[0]).tolist()) == first


def test_cells_solve_a_maze_together():
    A = np.zeros((1, 4, 4), int)  # a row of four; the first is the start, the third a wall
    A[0, [0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]] = 1
    x = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 0], [1, 0, 0]], bool)
    own = lambda idx: set(idx[idx < 2 + x.shape[1] + 3].tolist())
    first = answer_cells.hear(A, x, np.full(4, answer_cells.WAIT), False)
    assert own(first[0]) == {0, 1, 3, 6} and own(first[2]) == {0, 2, 6}
    heard = answer_cells.hear(A, x, np.array([answer_cells.YES] + [answer_cells.WAIT] * 3), True)
    assert set(heard[1]) != set(first[1]) and own(heard[3]) == own(first[3]) | {7}
    say = lambda n, idx, last: answer_cells.YES if n == 0 else answer_cells.NO if last else answer_cells.WAIT
    assert answer_cells.solve(A, x, [0, 1, 3], 3, say).tolist() == [0, 1, 2, 1]
