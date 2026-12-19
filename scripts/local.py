"""Grid study, local fields: cells read a 3 x 3 patch of the world and of their neighbors' state.

Every variant and seed runs in one batch on the same episodes and noise; each seed's weights learn from many
worlds at once. Variants: one or two frames, own or shared (convolution) weights, the cell's terms (world only,
plus neighbors, plus products: the response to neighbors depends on the cell's input), and the learning rule.
Trains online with input noise drawn per episode, then tests free-running on fresh episodes (no noise, no
learning). Scores per horizon: balanced accuracy and AUC over all cells, and over cells near the ball only (within NEAR px
of its pixel), where telling ahead from behind is what counts. Dynamics: the mean estimate of cells on the
ball's line by distance ahead of the ball's pixel (negative: behind); contrast = ahead minus behind at 2-3 px.
"""
import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arlu.balls import Straight
from arlu.local import Local
from grid import ROOT, auc, balanced


AHEAD = range(-3, 13)  # distances along the ball's line for the profile
NEAR = 3  # radius of the near score, in pixels
TERMS = dict(world=(0, 0, 0), neighbors=(1, 0, 0), products=(1, 1, 0), motion=(0, 0, 1),
    all=(1, 1, 1))  # (neighbors, world x state products, frame x frame products) per mode
RULES = dict(rarity=(0, 0, 0, 0), plain=(1, 0, 0, 0), unit=(0, 1, 0, 0), floor=(1, 0, 1, 0),
    last=(0, 0, 0, 1))  # (plain errors, targets in {0, 1}, rising floor, learn on the last pass only)


def feed(world, memory, noisy, one, wake, variants):
    """Each variant's input: the frame held in a fading memory, m <- wake * m + frame (the ball leaves a wake;
    wake 0 is the plain frame), plus the previous memory unless `one`; noise while training. `memory` is the
    last (memory, previous memory) pair or None."""
    x = world.frame()
    if noisy:
        x = x + world.sigma[:, None, None] * torch.randn_like(x)
    x = x.repeat(variants, 1, 1)
    now = x if memory is None else wake[:, None, None] * memory[0] + x
    before = now if memory is None else memory[0]
    return torch.stack([now, before * ~one[:, None, None]], 1), (now, before)


def near(world):
    """Cells within NEAR px of the ball's pixel (worlds, cells)."""
    n = world.size
    grid = torch.stack(torch.meshgrid(torch.arange(n), torch.arange(n), indexing="xy"), -1)
    centers = grid.reshape(-1, 2).to(world.pos.device) + 0.5
    return ((centers[None] - (world.pos[:, 0].floor() + 0.5)[:, None]).norm(dim=-1) <= NEAR)


def profile(world, y, sums, counts):
    """Add the estimates of cells on the ball's line, binned by distance ahead of the ball's pixel, per variant."""
    n = world.size
    grid = torch.stack(torch.meshgrid(torch.arange(n), torch.arange(n), indexing="xy"), -1)
    centers = grid.reshape(-1, 2).to(y.device) + 0.5
    pos, vel = world.pos[:, 0], world.vel[:, 0]
    u = vel / vel.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    rel = centers[None] - (pos.floor() + 0.5)[:, None]  # from the center of the ball's pixel
    along = (rel * u[:, None]).sum(-1)
    across = (rel[..., 0] * u[:, None, 1] - rel[..., 1] * u[:, None, 0]).abs()
    bins = along.round().long() - AHEAD.start
    keep = (across < 0.7) & (bins >= 0) & (bins < len(AHEAD))
    flat = y.flatten(2).view(sums.shape[0], world.runs, y.shape[1], -1)  # (variants, worlds, horizons, cells)
    for v, h in product(range(sums.shape[0]), range(sums.shape[1])):
        sums[v, h].index_add_(0, bins[keep], flat[v, :, h][keep])
    counts.index_add_(0, bins[keep], torch.ones_like(bins[keep], dtype=torch.float))


def passes(args, n, step):
    """The passes of one world step: (active cells or None, last pass?). A sweep moves one line of active
    cells across the field, in one of four directions taken in turn."""
    if not args.sweep:
        return [(None, p == args.passes - 1) for p in range(args.passes)]
    out, direction = [], step % 4
    for i in range(n):
        line = torch.zeros(n, n, dtype=torch.bool, device=args.device)
        j = i if direction % 2 == 0 else n - 1 - i
        if direction < 2:
            line[:, j] = True
        else:
            line[j, :] = True
        out.append((line, i == n - 1))
    return out


def run(variants, args):
    """Train every variant on all seeds in one batch, then test them on fresh episodes."""
    S, W, V, H, dev = args.seeds, args.worlds, len(variants), len(args.horizons), args.device
    per = lambda f: torch.tensor([f(*v) for v in variants for _ in range(S)], device=dev)
    rule = lambda i: per(lambda f, w, t, r, k, b: RULES[r][i])
    one = per(lambda f, w, t, r, k, b: f == 1).repeat_interleave(W) > 0
    wake = per(lambda f, w, t, r, k, b: k).repeat_interleave(W)
    field = Local(V * S, W, 2, H, args.size, shared=per(lambda f, w, t, r, k, b: w == "conv"),
        neighbors=per(lambda f, w, t, r, k, b: TERMS[t][0]), gate=per(lambda f, w, t, r, k, b: TERMS[t][1]),
        motion=per(lambda f, w, t, r, k, b: TERMS[t][2]), momentum=per(lambda f, w, t, r, k, b: b),
        plain=rule(0), unit=rule(1), floor=rule(2), last=rule(3), patch=args.patch, cross=args.cross, leak=args.leak,
        eta=args.eta, seed=args.seed, device=dev)

    torch.manual_seed(args.seed)
    world, prev = Straight(S * W, args.size, noise=args.noise, seed=args.seed, device=dev), None
    for n in range(args.steps):
        x, prev = feed(world, prev, True, one, wake, V)
        t = world.targets(args.horizons).repeat(V, 1, 1, 1)
        for active, final in passes(args, args.size, n):
            field.step(x, t, final=final, active=active)
        world.step()

    # Free-running test: fresh episodes, fresh state
    env, prev, ys, ts, ms = Straight(S * W, args.size, seed=args.seed + 1000, device=dev), None, [], [], []
    field.state.zero_(), field.before.zero_()
    sums, counts = torch.zeros(V, H, len(AHEAD), device=dev), torch.zeros(len(AHEAD), device=dev)
    for n in range(args.test):
        x, prev = feed(env, prev, False, one, wake, V)
        for active, _ in passes(args, args.size, n):
            y = field.step(x, active=active)
        ys.append(y), ts.append(env.targets(args.horizons).repeat(V, 1, 1, 1)), ms.append(near(env))
        profile(env, y, sums, counts)
        env.step()

    out = []
    for i, (frames, weights, terms, rule_name, fade, beta) in enumerate(variants):
        out.append(dict(frames=frames, weights=weights, terms=terms, rule=rule_name, wake=fade, momentum=beta))
    return summarize(out, ys, ts, ms, sums, counts, S, W, args)


def summarize(out, ys, ts, ms, sums, counts, S, W, args):
    """Add scores and profiles to each variant's record: per seed (pooled over its worlds), mean over seeds.
    ys, ts: per test step (variants * seeds * worlds, horizons, H, W); ms: per step (seeds * worlds, cells)."""
    V, H = len(out), len(args.horizons)
    y = torch.stack(ys, 1).view(V, S, W, args.test, H, -1).transpose(2, 4).flatten(3)
    t = torch.stack(ts, 1).view(V, S, W, args.test, H, -1).transpose(2, 4).flatten(3)
    m = torch.stack(ms, 0).view(args.test, S, W, -1).transpose(0, 1).flatten(1)  # (seeds, steps*worlds*cells)
    for i, o in enumerate(out):
        mean = lambda f, k: sum(f(y[i, s, k], t[i, s, k]) for s in range(S)) / S
        near_mean = lambda f, k: sum(f(y[i, s, k][m[s]], t[i, s, k][m[s]]) for s in range(S)) / S
        o["scores"] = {h: dict(bal=mean(balanced, k), auc=mean(lambda a, b: auc(a, b > 0), k),
            near_bal=near_mean(balanced, k), near_auc=near_mean(lambda a, b: auc(a, b > 0), k))
            for k, h in enumerate(args.horizons)}
        o["profile"] = (sums[i] / counts.clamp(min=1)).tolist()
    return out


def report(out, horizons):
    """Per variant and horizon: all-cell and near scores, and the ahead-minus-behind contrast."""
    at = lambda prof, d: prof[d - AHEAD.start]
    for o in out:
        print(", ".join(f"{k} {v}" for k, v in o.items() if k not in ("scores", "profile")))
        for k, h in enumerate(horizons):
            sc, prof = o["scores"][h], o["profile"][k]
            contrast = (at(prof, 2) + at(prof, 3) - at(prof, -2) - at(prof, -3)) / 2
            print(f"  h{h}: all {sc['bal']:.2f}/{sc['auc']:.2f}  near {sc['near_bal']:.2f}/{sc['near_auc']:.2f}"
                f"  contrast {contrast:+.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--weights", nargs="+", default=["own", "conv"])
    parser.add_argument("--terms", nargs="+", default=["world", "neighbors", "products"])
    parser.add_argument("--rules", nargs="+", default=["rarity"], help=f"of {list(RULES)}")
    parser.add_argument("--noise", type=float, default=0.5, help="largest training noise scale")
    parser.add_argument("--momenta", type=float, nargs="+", default=[0.0], help="state momentum (wave)")
    parser.add_argument("--wakes", type=float, nargs="+", default=[0.0], help="input memory fade (0: frame)")
    parser.add_argument("--worlds", type=int, default=32, help="worlds per seed, learning together")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--passes", type=int, default=1, help="passes per world step")
    parser.add_argument("--patch", type=int, default=3, help="side of each cell's patch (odd)")
    parser.add_argument("--cross", action="store_true", help="cells read every horizon's state")
    parser.add_argument("--sweep", action="store_true", help="update one line of cells at a time, sweeping")
    parser.add_argument("--leak", type=float, default=1.0, help="state update: 1 replaces, less mixes")
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--eta", type=float, default=0.1)
    parser.add_argument("--name", default="local")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    variants = list(product(args.frames, args.weights, args.terms, args.rules, args.wakes, args.momenta))
    start = time.time()
    out = run(variants, args)
    print(f"  {len(variants)} variants x {args.seeds} seeds: {time.time() - start:.0f}s", flush=True)
    report(out, args.horizons)
    path = ROOT / "results" / "grid" / f"{args.name}.json"
    path.write_text(json.dumps(dict(args=vars(args), runs=out), indent=1))


if __name__ == "__main__":
    main()
