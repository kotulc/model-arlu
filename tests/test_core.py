"""The minimal core and its world model (scripts/core.py), and the pixel games (scripts/games.py)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import core
import games


def brain(G=2, C=3, more=0, A=2, *options):
    args = core.parser().parse_args(["--whim", "0", "--curious", "0", *options])
    return core.Core(args, G, C, more, A, torch.Generator().manual_seed(0))


def test_a_trace_teaches_the_way_there():
    """Three places in a row, then a reward: with traces the first one hears of it on the first trial."""
    for lam, hears in (("0.8", True), ("0", False)):
        m = brain(1, 3, 0, 1, "--lam", lam, "--features", "0", "--fades", ",")
        for t in range(4):
            before = m.W[0, 0, 1, 1].item()  # the first place's say in "good"
            m.step(torch.eye(4)[t:t + 1, :3], torch.tensor([float(t == 3)]) if t else None)
        assert (m.W[0, 0, 1, 1].item() > before) == hears, lam


def test_lives_do_not_notice_each_other():
    frames, r = torch.rand(30, 2, 3), torch.randint(-1, 2, (30, 2)).float()
    out = []
    for second in (0, 1):
        m = brain()
        for x, v in zip(frames, r):
            x, v = x.clone(), v.clone()
            x[1], v[1] = x[1] * (1 - second), v[1] * (1 - second)
            m.step(x, v)
        out.append(m.W[0].clone())
    assert torch.allclose(*out)


def test_pairs_are_the_same_wherever_they_happen():
    args = core.parser().parse_args(["--pairs", "1"])
    f = torch.zeros(2, 2, 10, 10)
    f[0, 0, 2, 3] = f[0, 1, 4, 4] = f[1, 0, 6, 1] = f[1, 1, 8, 2] = 1  # both: b is two down, one right of a
    out = core.Pairs(2, 10, args)(f)[:, 200:]
    assert torch.equal(out[0], out[1]) and out[0].sum() == 3


def scene(name, steps, G=4):
    gen = torch.Generator().manual_seed(0)
    g = games.GAMES[name](G, gen)
    m, f = core.Scene(G, g.channels, games.N, g.actions, gen), g.see()
    last, wrong, pay = f, [], []
    for _ in range(steps):
        a = torch.where(torch.rand(G, generator=gen) < 0.5, g.expert(), torch.randint(0, g.actions, (G,), generator=gen))
        at = m.find(f, last, a)
        new, r = g.step(a)
        wrong.append((m.next(at) > 0.5) != (new > 0))
        pay.append((r, m.pay(at)[0]))
        m.learn(at, new, r)
        last, f = f, new
    return torch.stack(wrong), [torch.stack(v) for v in zip(*pay)]


def test_scene_learns_how_the_player_moves():
    wrong, _ = scene("avoid", 400)
    assert wrong[-100:, :, 0].flatten(2).any(2).float().mean() < 0.02


def test_scene_expects_rewards_without_false_alarms():
    _, (real, said) = scene("cross", 800)
    real, said = real[-300:], said[-300:]
    assert said[real > 0].mean() > 0.9 and said[real == 0].abs().mean() < 0.02


def test_practice_in_the_head_leaves_the_world_and_the_traces_alone():
    args = core.parser().parse_args(["--dream", "3", "--features", "4"])
    gen = torch.Generator().manual_seed(0)
    g = games.Chase(2, gen)
    see, f = core.Pairs(2, games.N, args), g.see()
    x = see(f)
    m, s = core.Core(args, 2, 200, x.shape[1] - 200, 5, gen), core.Scene(2, 2, games.N, 5, gen)
    m.step(x)
    before = {k: v.clone() for k, v in vars(m).items() if k in core.OWN and torch.is_tensor(v)}
    me, last = g.me.clone(), see.last
    core.practice(args, m, g, s, see, x, f, f)
    assert all(torch.equal(getattr(m, k), v) for k, v in before.items())
    assert torch.equal(g.me, me) and see.last is last


def test_experts_play_well():
    for name, low in dict(catch=0.09, avoid=-0.01, chase=0.12, breakout=0.12, cross=0.08).items():
        assert games.play(name, True, 500) > low, name
