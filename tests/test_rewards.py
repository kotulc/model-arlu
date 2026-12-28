"""Reward as a forecast (scripts/rewards.py)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rewards
import unit
from worlds import World


def options(*more):
    p = unit.parser()
    p.set_defaults(seeds=2, device="cpu", grow=0, copies=0, tally=0, rounds=1, slots=1, pace=0, floor=1e-4, slow=0.9995, ripe=10, forget=1e-4)
    return p.parse_args(list(more))


def test_exact_values_match_long_random_lives():
    for name in ("walk", "trap", "casino"):
        gen = torch.Generator().manual_seed(0)
        w, total, first = World(name, 4000, gen), torch.zeros(4000, 2), torch.full((4000,), 1)
        for t in range(80):
            a = first if not t else torch.multinomial(rewards.POLICY, 4000, True, generator=gen)
            _, r = w.step(a)
            total += rewards.GAMMA ** t * torch.stack([r.clamp(min=0), (-r).clamp(min=0)], 1)
        assert (total.mean(0) - rewards.exact(name)[w.start, 1]).abs().max() < 0.04, name


def test_asking_the_averaged_maps_leaves_no_trace():
    m, x = rewards.Lives(options()), torch.zeros(2, rewards.INPUTS)
    with torch.enable_grad():
        m.say(x, None)
    kept, mem = dict(vars(m.net.top)), m.mem
    first = m.steady(x)
    assert all(vars(m.net.top)[k] is v for k, v in kept.items()) and m.mem is mem
    assert torch.equal(first, m.steady(x))


def test_small_mean_amounts_are_learned():
    """Bad of 0.04 half of the time, next to a good of 1 met once: the forecast ends near the mean, 0.02."""
    m, x, a, gen = rewards.Lives(options()), torch.zeros(2, rewards.INPUTS), torch.tensor([0, 2]), torch.Generator().manual_seed(0)
    for t in range(1500):
        with torch.enable_grad():
            m.say(x, None)
            m.hold()
            m.say(x, None)
            y = torch.zeros(2, 2)
            y[:, 1] = 0.04 * torch.randint(0, 2, (2,), generator=gen)
            y[:, 0] = float(t == 0)
            m.learn(a, y)
    said = m.steady(x)[torch.arange(2), a]
    assert (said[:, 1] - 0.02).abs().max() < 0.006 and said[:, 0].max() < 0.02
