"""Grid study, a shared memory: two populations read the frame and a memory field h, and both write h.

Rise and fall are the same model: shared 3 x 3 local fields reading [frame, h] (with frame x h products), each
with its own weights and its own training noise, one push per world step. Rise learns sign targets for the
ball arriving: +1 where it enters the pixel within k steps, else -1. Fall learns the trail: -1 where the ball
was within the last k steps, else +1. Each writes its rectified estimate into h at its own rate, averaged over
horizons, and a fixed divisive pool keeps h bounded:
    h <- relu(h + rise * mean(relu(y_rise)) - fall * mean(relu(-y_fall)))
    h <- h / (c + mean of h over a pool x pool patch)
With --write shunt, the shunting (membrane) rule instead, bounded in [0, 1] by itself:
    h <- h + rise * mean(relu(y_rise)) * (1 - h) - fall * mean(relu(-y_fall)) * h
With --td, each population has one more output, its write, and h is written from it instead of the estimates.
The write at t learns toward the population's own mean estimate at t + 1 (self-consistency, learned one step
late on the stored inputs, with the estimates' sign targets). With --td 2 the write learns by a three-factor
rule instead: in training it is perturbed, w = d + explore * noise, and one step later its target is
d + noise * (partner's usual error - partner's error now) at the same pixel, so a write is kept where the other
population, reading h, erred less than usual. With --cap f, h has a local capacity: wherever the mean of h over a pool x pool patch exceeds f, the patch
is scaled down to f, h <- h * min(1, f / pooled mean). Rise's estimate is the forecast. Same test and scores as scripts/local.py; also reports how full h is.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn.functional import avg_pool2d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arlu.balls import Straight
from grid import ROOT
from local import AHEAD, near, profile, report, summarize
from push import field, occupied


def trail(world, horizons):
    """Fall's sign targets: -1 where a ball was within the last k steps, else +1 (runs, horizons, H, W)."""
    past = torch.stack([occupied(world, -j) for j in range(1, max(horizons) + 1)], 1).cummax(1).values
    return 1 - 2 * past[:, [k - 1 for k in horizons]]


def run(args):
    """Train rise and fall on the shared memory, then test rise's forecast free-running on fresh episodes."""
    S, W, dev, n, hs = args.seeds, args.worlds, args.device, args.size, args.horizons
    H = len(hs)
    make = lambda seed: field(S, W, H + (args.td > 0), args, seed, neighbors=0, gate=0, motion=1, momentum=0)
    rise, fall = make(args.seed), make(args.seed + 1)
    h = torch.zeros(S * W, n, n, device=dev)
    full, last, now = [], {}, {}
    usual = dict(rise=torch.zeros_like(h), fall=torch.zeros_like(h))  # running error per pixel

    def later(pop, key, goal):
        """Learn the last step's inputs: estimates toward their sign targets, the write toward its goal."""
        if key in last:
            x, t, _, _ = last[key]
            sign = torch.cat([t, torch.ones_like(goal)], 1) if args.td == 2 else torch.cat([t, torch.sign(goal)], 1)
            pop.step(x, torch.cat([t, goal], 1), sign=(1 if key == "rise" else -1) * sign)
        last[key] = now[key]

    def goal(key, y, partner, error):
        """The write's goal: own next mean estimate (td 1), or the kept perturbation (td 2)."""
        if args.td == 1:
            return y[:, :H].mean(1, keepdim=True)
        if partner not in last:
            return None
        _, _, d, noise = last[key]
        gain = args.credit * (usual[partner] - error[partner])
        return (d + noise * gain)[:, None]

    def live(world, learn):
        """One world step: both read [frame, h] with their own noise, learn, and write h."""
        nonlocal h
        x = world.frame()
        seen = lambda: x + world.sigma[:, None, None] * torch.randn_like(x) if learn else x
        lead = world.targets(hs) if learn else None
        back = trail(world, hs) if learn else None
        if args.td:
            pops, targets, writes = dict(rise=rise, fall=fall), dict(rise=lead, fall=back), {}
            ys = {}
            for key, pop in pops.items():
                x_in = torch.stack([seen(), args.memory * h], 1)
                ys[key] = pop.step(x_in)
                noise = torch.randn_like(h) if learn and args.td == 2 else torch.zeros_like(h)
                writes[key] = pop.d[:, H] + args.explore * noise
                now[key] = (x_in, targets[key], pop.d[:, H].clone(), noise)
            if learn:
                error = {k: ((targets[k] - ys[k][:, :H]) ** 2).mean(1) for k in pops}
                partner = dict(rise="fall", fall="rise")
                goals = {k: goal(k, ys[k], partner[k], error) for k in pops}
                for key, pop in pops.items():
                    if goals[key] is None:
                        last[key] = now[key]
                    else:
                        later(pop, key, goals[key])
                for k in pops:
                    usual[k] += args.kappa * (error[k] - usual[k])
            up, down = ys["rise"], ys["fall"]
            fill = args.rise * torch.tanh(writes["rise"]).relu()
            erase = args.fall * (-torch.tanh(writes["fall"])).relu()
            up = up[:, :H]
        else:
            up = rise.step(torch.stack([seen(), args.memory * h], 1), lead)
            down = fall.step(torch.stack([seen(), args.memory * h], 1), back, sign=None if back is None else -back)
            fill, erase = args.rise * up.relu().mean(1), args.fall * (-down).relu().mean(1)
        if args.write == "shunt":
            h = (h + fill * (1 - h) - erase * h).clamp(0, 1)
            if args.cap < 1:
                pooled = avg_pool2d(h[:, None], args.pool, 1, args.pool // 2, count_include_pad=False)[:, 0]
                h = h * (args.cap / pooled.clamp(min=1e-6)).clamp(max=1)
        else:
            h = (h + fill - erase).relu()
            h = h / (args.c + avg_pool2d(h[:, None], args.pool, 1, args.pool // 2, count_include_pad=False)[:, 0])
        if not learn:
            full.append(torch.stack([h.mean(), (h > 0.5).float().mean()]))
        return up

    torch.manual_seed(args.seed)
    world = Straight(S * W, n, seed=args.seed, device=dev)
    for _ in range(args.steps):
        live(world, True)
        world.step()

    # Free-running test: fresh episodes, clean frames, fresh memory
    env, ys, ts, ms = Straight(S * W, n, seed=args.seed + 1000, device=dev), [], [], []
    h.zero_()
    sums, counts = torch.zeros(1, len(hs), len(AHEAD), device=dev), torch.zeros(len(AHEAD), device=dev)
    h_sums, h_counts = torch.zeros(1, 1, len(AHEAD), device=dev), torch.zeros(len(AHEAD), device=dev)
    for _ in range(args.test):
        y = live(env, False)
        profile(env, h[:, None], h_sums, h_counts)
        ys.append(y), ts.append(env.targets(hs)), ms.append(near(env))
        profile(env, y, sums, counts)
        env.step()
    mean, lit = torch.stack(full).mean(0).tolist()
    label = dict(reads="rise", write=args.write, td=args.td, memory=args.memory, rise=args.rise, fall=args.fall, h_mean=round(mean, 3),
        h_lit=round(lit, 3))
    h_line = (h_sums[0, 0] / h_counts.clamp(min=1)).tolist()
    label["h_line"] = [round(v, 3) for v in h_line]
    print("  h along the line, from", AHEAD.start, "px:", " ".join(f"{v:.2f}" for v in h_line), flush=True)
    return summarize([label], ys, ts, ms, sums, counts, S, W, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rise", type=float, default=0.5, help="rise's write rate into h")
    parser.add_argument("--fall", type=float, default=0.5, help="fall's write rate into h")
    parser.add_argument("--memory", type=float, default=1.0, help="1 reads h, 0 hides it (control)")
    parser.add_argument("--write", choices=["add", "shunt"], default="add", help="how both write h")
    parser.add_argument("--td", type=int, default=0, help="write from a learned output: 1 own next estimate, 2 three-factor (partner's error)")
    parser.add_argument("--explore", type=float, default=0.5, help="write perturbation, td 2")
    parser.add_argument("--credit", type=float, default=1.0, help="0 drops the partner's error, td 2")
    parser.add_argument("--kappa", type=float, default=0.05, help="rate of the usual error, td 2")
    parser.add_argument("--cap", type=float, default=1.0, help="local capacity of h (shunt), 1 = none")
    parser.add_argument("--c", type=float, default=1.0, help="constant of the divisive pool")
    parser.add_argument("--pool", type=int, default=5, help="side of the divisive pool")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--eta", type=float, default=0.1)
    parser.add_argument("--name", default="memory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    start = time.time()
    out = run(args)
    print(f"  {args.seeds} seeds: {time.time() - start:.0f}s", flush=True)
    report(out, args.horizons)
    path = ROOT / "results" / "grid" / f"{args.name}.json"
    path.write_text(json.dumps(dict(args=vars(args), runs=out), indent=1))


if __name__ == "__main__":
    main()
