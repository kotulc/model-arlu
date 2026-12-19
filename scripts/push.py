"""Grid study, pushing a hidden world state: one population learns how far the state must move.

A hidden field h (one value per pixel in [0, 1], like the frames) is the model's picture of the world. Each
frame nudges it, h <- h + seed (frame - h), so h is a memory. Then a pusher, one shared local population
reading [h, h_prev] (3 x 3, with h x h_prev products), rolls h forward: each pass, h <- clip(h + d, 0, 1),
d its drive. In training every pass k learns d toward d* = occupancy(t + k) - h, measured on h as it is, so the
pusher learns to correct its own drift. After the rollout, h keeps the one-step-pushed state. Read-outs: h
itself (the forecast for horizon k is the brightest h over the first k passes), and a B population (the best
local field so far) reading [h, h_prev]. Same test and scores as scripts/local.py.

With --pushers M > 1 the pushers compete: each pixel takes the push of the pusher with the lowest recent error
there (its one-step forecast against the next frame, smoothed over 3 x 3), and only that pusher learns there.
With --winner world, one pusher wins a whole world, by its error over the frame. With --wave P, only a stripe
of cells pushes and learns each pass: stripes P pixels apart move one pixel per pass, and their direction turns
a quarter each world step.

With --roles, two pushers (the same model) take different targets instead: rise learns the positive part of
occupancy - h, fall the negative part, and h moves by both drives. --order sets how they learn: together (same h),
sequence (fall reads the h rise left), alternate (both push, one learns per world step, in turn). --cycles
repeats rise then fall within each pass (sequence only); --squash applies tanh to each drive before it moves h. --first fall swaps the order, --first swap alternates it each world step; --feedback adds the other
population's latest drive as a third input channel.

With --timeline, h holds one value per pixel per step instead (channel c: the expected occupancy at t + c, for
c from -past to the farthest horizon; the frame nudges channel 0). One pusher reads every channel in its patch
and pushes each toward its own occupancy, once per world step. The forecast for horizon k is the brightest of
channels 1 to k.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arlu.balls import Straight
from arlu.local import Local
from grid import ROOT
from local import AHEAD, near, profile, report, summarize


def field(groups, worlds, horizons, args, seed, neighbors, gate, motion, momentum, channels=2):
    """A shared-weight local field."""
    on = lambda v: torch.full((groups,), float(v))
    return Local(groups, worlds, channels, horizons, args.size, shared=on(1), neighbors=on(neighbors), gate=on(gate),
        motion=on(motion), momentum=on(momentum), plain=on(0), unit=on(0), floor=on(0), last=on(0),
        eta=args.eta, seed=seed, device=args.device)


def occupied(world, k):
    """Where the balls of this episode will be in k steps (runs, size, size), 1 or 0."""
    ahead = world.pos + k * world.vel
    return (world.paint(ahead, world.inside(ahead)) > 0).float()


def run(args):
    """Train the pusher and B together, then test both read-outs on fresh episodes."""
    S, W, H, dev, K = args.seeds, args.worlds, len(args.horizons), args.device, max(args.horizons)
    M, n = (2 if args.roles else args.pushers), args.size
    C = 3 if args.feedback else 2
    pushers = [field(S, W, 1, args, args.seed + 10 + i, neighbors=0, gate=0, motion=1, momentum=0, channels=C)
        for i in range(M)]
    b = field(S, W, H, args, args.seed + 1, neighbors=1, gate=1, motion=0, momentum=args.momentum)
    memory = dict(h=torch.zeros(S * W, n, n, device=dev), guess=torch.zeros(M, S * W, n, n, device=dev),
        error=torch.zeros(M, S * W, n, n, device=dev), wins=torch.zeros(M, device=dev),
        drive=torch.zeros(2, S * W, n, n, device=dev))
    memory["tick"] = 0

    rows, cols = torch.meshgrid(torch.arange(n, device=dev), torch.arange(n, device=dev), indexing="ij")
    turns = [rows, cols, -rows, -cols]

    def band():
        """The cells in the wave this pass: stripes moving one pixel per pass, turning each world step."""
        tick = memory["tick"]
        memory["tick"] += 1
        return (turns[(tick // K) % 4] - tick) % args.wave < args.band

    def roles(h, before, target):
        """Rise and fall push h in turn or together; each learns its own part of the error."""
        turn = (memory["tick"] // K) % 2
        memory["tick"] += 1

        def go(i, h, learn):
            part = torch.relu if i == 0 else lambda e: -torch.relu(-e)
            goal = part(target - h)[:, None] if target is not None and learn else None
            x = [h, before] + ([memory["drive"][1 - i]] if args.feedback else [])
            pushers[i].step(torch.stack(x, 1), goal, sign=None if goal is None else (2 * target - 1)[:, None])
            d = torch.tanh(pushers[i].d[:, 0]) if args.squash else pushers[i].d[:, 0]
            memory["drive"][i] = d
            return d

        if args.order == "sequence":
            now = h
            for _ in range(args.cycles):
                rise = args.first == "rise" or (args.first == "swap" and turn == 0)
                for i in ([0, 1] if rise else [1, 0]):
                    now = (now + go(i, now, True)).clamp(0, 1)
            return now - h, (now - h)[None]
        up = go(0, h, args.order != "alternate" or turn == 0)
        down = go(1, h, args.order != "alternate" or turn == 1)
        return up + down, (up + down)[None]

    def push(h, before, target):
        """Every pusher drives h; each pixel takes its winner's drive, and only the winner learns there."""
        x = torch.stack([h, before], 1)
        for p in pushers:
            p.step(x)
        ds = torch.stack([p.d[:, 0] for p in pushers])
        error = memory["error"]
        if args.winner == "world":
            error = error.mean((2, 3), keepdim=True).expand_as(error)
        local = torch.nn.functional.avg_pool2d(error, 3, 1, 1, count_include_pad=False)
        win = torch.nn.functional.one_hot(local.argmin(0), M).permute(3, 0, 1, 2).bool()
        if args.wave:
            win = win & band()
        memory["wins"] += win.float().mean((1, 2, 3))
        if target is not None:
            for p, d, w in zip(pushers, ds, win):
                goal = torch.where(w, target - h, d)
                p.step(x, goal[:, None], sign=(2 * target - 1)[:, None])
        return (ds * win).sum(0), ds

    def live(world, learn):
        """One world step: seed h with the frame, roll it forward K passes, read both forecasts."""
        x = world.frame()
        if learn:
            x = x + world.sigma[:, None, None] * torch.randn_like(x)
        prior = memory["h"]
        memory["error"] += args.rate * ((x - memory["guess"]) ** 2 - memory["error"])
        h = seeded = prior + args.seed_rate * (x - prior)
        before, lit = prior, []
        for k in range(1, K + 1):
            d, ds = (roles if args.roles else push)(h, before, occupied(world, k) if learn else None)
            if k == 1:
                memory["guess"] = (h + ds).clamp(0, 1)
            h, before = (h + d).clamp(0, 1), h
            lit.append(h if not lit else torch.maximum(lit[-1], h))
            if k == 1:
                memory["h"] = h

        # B reads the memory, h as seeded and as it was before, toward the targets
        t = world.targets(args.horizons) if learn else None
        for _ in range(args.passes):
            y = b.step(torch.stack([seeded, prior], 1), t)
        own = torch.stack([2 * lit[h - 1] - 1 for h in args.horizons], 1)
        return torch.cat([own, y])

    torch.manual_seed(args.seed)
    world = Straight(S * W, n, seed=args.seed, device=dev)
    for _ in range(args.steps):
        live(world, True)
        world.step()

    # Free-running test: fresh episodes, fresh memory and states
    env, ys, ts, ms = Straight(S * W, n, seed=args.seed + 1000, device=dev), [], [], []
    for v in memory.values():
        if torch.is_tensor(v):
            v.zero_()
    b.state.zero_(), b.before.zero_()
    sums, counts = torch.zeros(2, H, len(AHEAD), device=dev), torch.zeros(len(AHEAD), device=dev)
    for _ in range(args.test):
        y = live(env, False)
        ys.append(y), ts.append(env.targets(args.horizons).repeat(2, 1, 1, 1)), ms.append(near(env))
        profile(env, y, sums, counts)
        env.step()
    reads = [dict(reads="h"), dict(reads="B on h")]
    if not args.roles:
        reads[0]["wins"] = (memory["wins"] / memory["wins"].sum()).tolist()
        print("  test win shares", " ".join(f"{v:.2f}" for v in reads[0]["wins"]), flush=True)
    return summarize(reads, ys, ts, ms, sums, counts, S, W, args)


def timeline(args):
    """h as a timeline per pixel, pushed once per world step toward each channel's occupancy, past and future."""
    S, W, dev, n, P = args.seeds, args.worlds, args.device, args.size, args.past
    offsets = list(range(-P, max(args.horizons) + 1))
    C = len(offsets)
    pusher = field(S, W, C, args, args.seed, neighbors=0, gate=0, motion=0, momentum=0, channels=C)
    memory = dict(h=torch.zeros(S * W, C, n, n, device=dev))

    def live(world, learn):
        """One world step: nudge channel 0 with the frame, push every channel, read the forecasts."""
        x = world.frame()
        if learn:
            x = x + world.sigma[:, None, None] * torch.randn_like(x)
        h = memory["h"].clone()
        h[:, P] += args.seed_rate * (x - h[:, P])
        target = torch.stack([occupied(world, c) for c in offsets], 1) if learn else None
        pusher.step(h, None if target is None else target - h, sign=None if target is None else 2 * target - 1)
        h = memory["h"] = (h + pusher.d).clamp(0, 1)
        lit = h[:, P + 1:].cummax(1).values
        return torch.stack([2 * lit[:, k - 1] - 1 for k in args.horizons], 1)

    torch.manual_seed(args.seed)
    world = Straight(S * W, n, seed=args.seed, device=dev)
    for _ in range(args.steps):
        live(world, True)
        world.step()

    env, ys, ts, ms = Straight(S * W, n, seed=args.seed + 1000, device=dev), [], [], []
    memory["h"].zero_()
    sums, counts = torch.zeros(1, len(args.horizons), len(AHEAD), device=dev), torch.zeros(len(AHEAD), device=dev)
    for _ in range(args.test):
        y = live(env, False)
        ys.append(y), ts.append(env.targets(args.horizons)), ms.append(near(env))
        profile(env, y, sums, counts)
        env.step()
    return summarize([dict(reads="timeline")], ys, ts, ms, sums, counts, S, W, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--timeline", action="store_true", help="h holds one channel per future step")
    parser.add_argument("--pushers", type=int, default=1, help="competing pushers")
    parser.add_argument("--winner", choices=["pixel", "world"], default="pixel", help="what a pusher wins")
    parser.add_argument("--roles", action="store_true", help="rise and fall pushers")
    parser.add_argument("--order", choices=["together", "sequence", "alternate"], default="together")
    parser.add_argument("--cycles", type=int, default=1, help="rise-fall cycles per pass, sequence order")
    parser.add_argument("--first", choices=["rise", "fall", "swap"], default="rise", help="who pushes first, sequence")
    parser.add_argument("--feedback", action="store_true", help="each reads the other's latest drive")
    parser.add_argument("--squash", action="store_true", help="tanh on each drive before it moves h")
    parser.add_argument("--wave", type=int, default=0, help="stripe period of wave selection, 0 off")
    parser.add_argument("--band", type=int, default=2, help="stripe width of wave selection")
    parser.add_argument("--rate", type=float, default=0.1, help="how fast each pusher's local error tracks")
    parser.add_argument("--past", type=int, default=0, help="timeline channels for past steps")
    parser.add_argument("--seed-rate", type=float, default=0.5, help="how far each frame nudges h")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--passes", type=int, default=4, help="B's passes per world step")
    parser.add_argument("--momentum", type=float, default=0.6, help="B's state momentum")
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--eta", type=float, default=0.1)
    parser.add_argument("--name", default="push")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    start = time.time()
    out = timeline(args) if args.timeline else run(args)
    print(f"  {len(out)} read-outs x {args.seeds} seeds: {time.time() - start:.0f}s", flush=True)
    report(out, args.horizons)
    path = ROOT / "results" / "grid" / f"{args.name}.json"
    path.write_text(json.dumps(dict(args=vars(args), runs=out), indent=1))


if __name__ == "__main__":
    main()
