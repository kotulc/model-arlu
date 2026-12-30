"""Cells that talk (scripts/cells.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cells
import live


def frame(*things, N=12):
    f = np.zeros((2, N, N), bool)
    for k, y, x in things:
        f[k, y, x] = True
    return f


def test_news_travels_one_cell_a_round():
    f, far = frame((0, 9, 4), (1, 4, 4)), np.zeros((6, 12, 12, 2), np.int64)
    for rounds in (4, 5):
        cells.talk(f, f & False, rounds, far)
        assert (far[0, 4, 4].tolist() == [5, 0]) == (rounds == 5)
    assert far[4, 4, 4].tolist() == [0, -5] and far[5, 9, 4].tolist() == [3, 0]  # the walls, straight ahead


def test_cells_do_not_know_where_they_are():
    near = [set(cells.Cells(2, N, rounds=3)(frame((0, y, x), (1, y - 2, x + 1), N=N)).tolist()) for N, y, x in ((12, 6, 5), (12, 5, 6), (20, 11, 8))]
    assert near[0] == near[1] == near[2]


def test_every_cell_with_something_on_it_has_a_list_of_its_own():
    idx = cells.Cells(2, 12)(frame((0, 6, 5), (1, 4, 6), (1, 8, 8)))
    assert (idx == -1).sum() == 2 and idx[0] == 0
    assert max(idx) < cells.Cells(2, 12).D


def test_a_few_things_hear_the_same_without_rounds():
    f, last = frame((0, 9, 4), (1, 4, 6)), frame((0, 9, 5), (1, 3, 5))
    slow, fast = cells.Cells(2, 12, rounds=11, reach=12), cells.CellThings(2, 12)
    slow(last), fast(last)
    assert set(slow(f).tolist()) == set(fast(f).tolist())


def test_with_deep_the_others_hear_which_way_a_thing_moves():
    def heard(last):
        see = cells.CellThings(2, 12, deep=1)
        see(last)
        return set(see(frame((0, 9, 4), (1, 4, 6))).tolist())

    flat = 1 + 2 + 2 * 6 * cells.CellThings(2, 12).wide ** 2  # from here on: what cells found out
    left, right = heard(frame((0, 9, 4), (1, 3, 7))), heard(frame((0, 9, 4), (1, 3, 5)))
    assert {i for i in left if i >= flat} != {i for i in right if i >= flat}


def test_talking_is_what_makes_them_play():
    score = [live.run((live.parser().parse_args(["--steps", "4000", "--talk", k]), "avoid", 0))["score"][-1] for k in ("0", "9")]
    assert score[0] < 0.4 and score[1] > 0.7


def test_with_place_a_thing_alone_knows_where_it_is():
    def heard(place, x):
        return set(cells.CellThings(2, 42, place=place)(frame((0, 20, x), N=42)).tolist())

    assert heard(0, 20) == heard(0, 19) and heard(1, 20) != heard(1, 19)  # the walls alone are far, so only roughly known


def test_with_rough_what_is_far_and_a_little_further_have_something_in_common():
    def heard(rough, y):
        return set(cells.CellThings(1, 42, near=20, rough=rough)(np.concatenate([frame((0, 5, 5), (0, y, 5), N=42)[:1]])).tolist())

    assert len(heard(1, 15) & heard(1, 16)) > len(heard(0, 15) & heard(0, 16))
