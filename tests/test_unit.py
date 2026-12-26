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
        net, x = build("--copies", str(copies), "--make", "0", "--levels", "1", "--match", "0")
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
def test_same_step_growth_keeps_what_helps_only(runs):
    g = torch.Generator().manual_seed(1)
    kept = []
    for help in (0.1, 0.0):
        trial = unit.Pair(6, 20, 0, "cpu")
        for _ in range(80):
            trial.draw(runs)
            trial.judge(help + 0.1 * torch.randn(runs, generator=g) if trial.judging() else None)
        kept.append(trial.kept)
    assert kept[0] > 0 and kept[1] == 0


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
