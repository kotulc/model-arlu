"""Small tests of the unit (scripts/unit.py), seconds on a CPU."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import flow as fl  # noqa: E402
import unit  # noqa: E402

torch.set_num_threads(1)
CASES = dict(plain=[], free=["--grow", "0"])


def build(*options, runs=4, size=6):
    """A unit on a small grid and a few random frames for it."""
    args = unit.parser().parse_args(["--device", "cpu", "--seeds", "1", "--mix", "16", "--size", str(size), *options])
    g = torch.Generator().manual_seed(5)
    return unit.Unit(args, fl.grid(size, "cpu")), (torch.rand(8, runs, 1, size, size, generator=g) < 0.3).float()


def learn(net, frames, steps=None):
    """Learn to forecast the frames; returns the last forecast."""
    mem = net.start(frames[0])
    for x, true in zip(frames[:steps], frames[1:]):
        out, mem, tape = net.step(net.see(mem, x))
        net.learn(tape, None, true)
    return out


def test_moving_keeps_the_total():
    net, x = build("--grow", "0", "--make", "0", "--levels", "1")
    learn(net, x)
    out, *_ = net.step(net.see(net.start(x[0]), x[1]))
    assert torch.allclose(out.sum((1, 2, 3)), x[1].sum((1, 2, 3)), atol=1e-3)


@pytest.mark.parametrize("options", CASES.values(), ids=CASES)
def test_same_seed_same_result(options):
    outs = [learn(*build(*options)) for _ in range(2)]
    assert torch.equal(*outs)


def test_nothing_asked_nothing_learned():
    net, x = build("--grow", "0")
    before = {k: w.detach().clone() for k, w in net.maps.items()}
    learn(net, torch.cat([x[:1], torch.full_like(x[1:], torch.nan)]), 1)
    assert all(torch.equal(before[k], w) for k, w in net.maps.items())
    learn(net, x)
    assert any(not torch.equal(before[k], w) for k, w in net.maps.items())


def test_only_known_nodes_teach():
    """What the world would have shown at nodes it hides makes no difference."""
    outs = []
    for fill in (0.0, 1.0):
        net, x = build("--grow", "0", "--levels", "1")
        mem = net.start(x[0])
        _, _, tape = net.step(net.see(mem, x[0]))
        true = torch.full_like(x[1], fill)
        true[..., 3:] = torch.nan
        true[..., :3] = x[1][..., :3]
        net.learn(tape, None, true)
        outs.append(net.maps["F"].detach().clone())
    assert torch.equal(*outs)


def test_copies_that_are_off_change_nothing():
    outs = []
    for copies in (0, 6):
        net, x = build("--copies", str(copies), "--make", "0", "--levels", "1")
        net.top.maps["F"].data.fill_(0.01)  # the two differ in size, so random first weights would too
        outs.append(net.step(net.see(net.start(x[0]), x[1]))[0].detach())
    assert torch.allclose(*outs, atol=1e-6)


def grow(runs):
    """Copies kept after a trial in which copies clearly helped every run that had them."""
    trial = fl.Trial(6, 20, 0, "cpu")
    g = torch.Generator().manual_seed(1)
    for _ in range(80):
        on = trial.draw(runs)[:, 0]
        trial.judge(1 - 0.5 * on + 0.1 * torch.rand(runs, generator=g))
    return trial.kept


@pytest.mark.parametrize("runs", [1, 32])
def test_helpful_part_is_kept(runs):
    assert grow(runs) > 0


def test_growth_rests_after_failed_trials_but_not_after_the_first():
    trial, busy = fl.Trial(1, 20, 0, "cpu", rest=1.0), []
    g = torch.Generator().manual_seed(1)
    for _ in range(1500):
        trial.draw(8)
        busy.append(trial.extra > 0)
        trial.judge(0.1 * torch.rand(8, generator=g))
    assert all(busy[:60]) and trial.kept == 0  # 20 steps, then 40 at once
    assert not all(busy[60:80]) and 0.4 < sum(busy[60:]) / len(busy[60:]) < 0.75


def test_looking_the_other_way_changes_nothing():
    """The same-step comparison leaves memory, tape and maps as they were, and both ways really differ."""
    net, x = build("--same", "1", "--rounds", "2", "--span", "4")
    mem, seen = net.start(x[0]), []
    net.use(4)
    for a, true in zip(x, x[1:]):
        _, mem, tape = net.step(net.see(mem, a))
        flat, maps = true.flatten(2), {k: w.detach().clone() for k, w in net.maps.items()}
        before = [t[0].detach().clone() for t in net.top.tape]
        seen += [v for v in net.compare(flat).values()]
        assert net.top.tape is tape and all(torch.equal(a, b[0]) for a, b in zip(before, net.top.tape))
        assert all(torch.equal(maps[k], w) for k, w in net.maps.items())
        net.learn(tape, None, true)
    assert seen and any(v.abs().max() > 0 for v in seen)


@pytest.mark.parametrize("runs", [1, 32])
@pytest.mark.parametrize("most, need", [(6, 0), (6, 1), (6, 5), (6, 6), (1, 0), (1, 1)])
def test_grows_and_trims_to_what_is_needed(runs, most, need):
    """Parts help only once `need` of them are there; more bring next to nothing."""
    g, size = torch.Generator().manual_seed(1), unit.Size(most, 20, 0, "cpu")
    for _ in range(1000):
        size.draw(runs)
        low = size.kept - size.n * size.trim
        help = 0.4 * (need > 0) * ((low + size.n >= need) - float(low >= need)) + 0.004 * size.n * size.trim
        size.judge(help + 0.1 * torch.randn(runs, generator=g) if size.judging() else None)
    assert size.kept == need


def test_tally_counts_every_node_once():
    import whole
    A, X, _ = whole.draw(None, "tree", 3, torch.Generator().manual_seed(0))
    args = unit.parser().parse_args(["--device", "cpu", "--seeds", "1", "--tally", "1", "--colors", "2"])
    layer = unit.Unit(args, unit.Links(A), 2, 2).top
    shown = X[0].transpose(1, 2)
    now, before = torch.cat([shown, torch.ones(3, 1, 31)], 1), None
    for _ in range(8):  # the tree is 8 links wide
        now, before = layer.count(now, before), now
    assert torch.allclose(now[:, :2], shown.sum(2, keepdim=True).expand(-1, -1, 31)) and (now[:, 2] == 31).all()


def test_tally_that_is_off_changes_nothing():
    net, x = build("--same", "1", "--tally", "1", "--rounds", "2")
    mem = net.see(net.start(x[0]), x[1])
    off = net.step(mem)[0].detach()
    net.top.maps["F"].data[:] += 0.1  # its inputs now reach every feature
    before = net.step(mem)[0].detach()
    net.top.counting = True
    net.top.counts = torch.zeros(1, 1)
    assert torch.equal(before, net.step(mem)[0].detach()) and off.shape == before.shape


def test_hidden_lessons_blank_whole_nodes_in_a_share_of_the_examples():
    import riddles
    X = torch.ones(3, 400, 10, 2)
    out, full = riddles.hide(X, 0.25, torch.Generator().manual_seed(1))
    gone = out == 0
    assert (full == ~gone.flatten(2).any(2).any(0)).all()
    assert (gone == gone[:1, :, :, :1]).all()  # a node is hidden all along, or not at all
    some = gone[0, :, :, 0].any(1).float().mean()
    assert 0.15 < some < 0.35 and (X == 1).all()


def trials(gain, steps, asked=1):
    """Feed a Size of 3 parts the same gain per part at every step that asks something; returns it and what it kept over time."""
    size, kept, compared = unit.Size(3, 20, 0, "cpu"), [], 0
    g = torch.Generator().manual_seed(3)
    for t in range(steps):
        size.draw(4)
        less = None
        if size.judging() and t % asked == asked - 1:
            less, compared = gain * size.n + 0.1 * gain * torch.randn(4, generator=g), compared + 1
        size.judge(less)
        kept.append(size.kept)
    return size, kept, compared


def test_parts_that_barely_help_are_not_added_again():
    size, kept, _ = trials(0.0003, 4000)
    assert max(kept) == 3 and kept[-1] == 0
    assert sum(b > a for a, b in zip(kept, kept[1:])) == 1  # added once, for free


def test_parts_that_help_stay_and_long_trials_compare_no_more():
    size, kept, compared = trials(0.1, 4000)
    assert kept[-1] == 3 and compared < 400
    assert trials(0.1, 4000, asked=24)[1][-1] == 3  # also if only every 24th step asks something


def test_link_sums_have_the_slope_autograd_gives():
    g, table, gen = fl.grid(4, "cpu"), torch.nn.functional.pad, torch.Generator().manual_seed(7)
    draw = lambda n: torch.randn(2, 3, n, generator=gen, dtype=torch.float64)  # exact enough to compare sums near 0
    for ends, edges, total, take in ((g.src, g.out, g.over, g.start), (g.dst, g.come, g.into, g.end)):
        v = draw(len(ends)).requires_grad_()
        w, u = draw(g.N), draw(g.N).requires_grad_()
        plain = table(v, (0, 1))[..., edges].sum(-1)
        assert torch.allclose(*(torch.autograd.grad((out * w).sum(), v)[0] for out in (total(v), plain)))
        assert torch.allclose(*(torch.autograd.grad((out * v.detach()).sum(), u)[0] for out in (take(u), u[..., ends])))


def test_hearing_the_neighborhood_is_the_same_both_ways():
    g = fl.grid(5, "cpu")
    v = torch.rand(2, 3, 25, generator=torch.Generator().manual_seed(1))
    by_edges = torch.stack([g.over(v[:, :, g.dst] * w) for w in g.read.T], 2).flatten(1, 2)
    assert torch.allclose(g.moments(v), by_edges, atol=1e-5)


def test_new_inputs_take_the_steps_and_taught_ones_are_spared():
    layer = build("--keep", "1")[0].top
    now = torch.tensor([1.0, 0, 0]).view(1, 3, 1)  # only the first input is in use: however long it was taught, its steps stay full
    assert layer.spare(now, 50 * now + 1e-30)[0, 0, 0] == 1
    new = torch.tensor([1.0, 1, 0]).view(1, 3, 1)  # the second is new
    share = layer.spare(new, 50 * now + new + 1e-30)
    assert share[0, 1, 0] > 0.9 and share[0, 0, 0] < 0.1
    assert torch.allclose((new * share ** 2).sum(), new.sum())  # shared out differently, not smaller


def test_models_side_by_side_learn_as_if_alone():
    """Two models in one, each with its own examples, against each by itself: same growth, same rate, same maps but for rounding.
    Without levels: one that is off for a model still learns, from that model's own examples, while a neighbor uses it."""
    nets = [build("--seeds", n, "--seed", s, "--rounds", "2", "--span", "4", "--look", "4", "--levels", "1")[0] for n, s in (("2", "0"), ("1", "0"), ("1", "1"))]
    frames = [(torch.rand(20, 3, 1, 6, 6, generator=torch.Generator().manual_seed(k)) < 0.3).float() for k in (1, 2)]
    for i, trials in enumerate(nets[2].grow.values(), 1):  # the same coins as the second of the pair
        trials[0].gen = torch.Generator().manual_seed(i + 10)
    learn(nets[0], torch.cat(frames, 1))
    for k, alone in enumerate(nets[1:]):
        learn(alone, frames[k])
        assert [v[k] for v in nets[0].grown().values()] == list(alone.grown().values())
        assert nets[0].pace.rate[k] == alone.pace.rate[0]
        far = max((w[k] - alone.maps[i][0]).abs().max().item() for i, w in nets[0].maps.items())
        assert far < 1e-4, far


def test_rounds_can_be_taught_in_portions():
    maps = []
    for batch in ("1", "20000000"):
        net, x = build("--batch", batch)
        learn(net, x)
        maps.append(net.maps)
    assert all(torch.allclose(w, maps[1][k], atol=1e-5) for k, w in maps[0].items())


def test_a_finished_model_stays_as_it_is():
    net, x = build("--seeds", "2", "--rounds", "2")
    learn(net, x)
    net.finish(0)
    before = {k: w.clone() for k, w in net.maps.items()}
    learn(net, x)
    assert all(torch.equal(before[k][0], w[0]) and torch.allclose(net.top.slow[k][0], w[0]) for k, w in net.maps.items())
    assert any(not torch.equal(before[k][1], w[1]) for k, w in net.maps.items())


def test_kept_parts_rest_between_removal_trials():
    size, _, _ = trials(0.1, 4000)
    size.begin(True, 1)
    size.t = 0
    assert size.now > size.span and all(bool(size.draw(50)[:, :size.kept].all()) for _ in range(5))


def test_stopping_needs_every_kind_of_answer_and_hands_over_the_weights():
    import riddles
    args = unit.parser().parse_args(["--device", "cpu", "--seeds", "1", "--mix", "16"])
    net = riddles.Solver(args, unit.Unit(args, unit.Links(1 - torch.eye(3)[None]), 2, 2), 2)
    net.seen = torch.tensor([[[990.0, 10.0]], [[990.0, 0.0]]])  # 99% right, but never the rare answer
    assert not net.solved(0.98) and net.solved(0.98)  # the count starts anew
    x = torch.ones(1, 4, 3, 2)
    with torch.enable_grad():
        net.play(x, torch.ones(1, 4, 3, dtype=torch.long))
    top = net.net.top
    assert any(not torch.equal(top.slow[k], w) for k, w in top.maps.items())
    net.net.finish(0)
    assert all(torch.equal(top.slow[k], w) for k, w in top.maps.items())
