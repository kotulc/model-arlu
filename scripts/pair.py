"""Grid study, two populations: A predicts its own next input, B reads A's fields and predicts the targets.

A is one local field whose target is its own next input (the ball in its pixel next frame), reading the two
frames. Its hidden fields are its state (its estimate, with momentum) and its polarity: the error of its last
estimate once the frame arrives, (2 x - 1 - y_prev) / 2, positive where something came unexpectedly, negative
where something expected didn't. B is a local field per horizon that reads one of: the two frames (the
control), A's state and polarity, A's state alone, or the frames together with A's state and polarity. Same training, test and scores as
scripts/local.py. With --chain, a chain of links replaces B: each predicts one horizon and reads the one
before it. With --rollout, A alone forecasts: it learns from real frames only, and in tests it is run forward
on its own outputs, each pass pushing the hidden world state one step ahead; the forecast for h is the most
lit state over the first h steps of the rollout.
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
from local import AHEAD, feed, near, profile, report, summarize


READS = ("frames", "A", "A-state", "both")  # what B reads; each is 4 channels, unused ones zero


def field(groups, worlds, horizons, args, seed, channels=2):
    """A local field with shared weights, neighbors, products and momentum: the best single field so far."""
    on = lambda v: torch.full((groups,), float(v))
    return Local(groups, worlds, channels, horizons, args.size, shared=on(1), neighbors=on(1), gate=on(1), motion=on(0),
        momentum=on(args.momentum), plain=on(0), unit=on(0), floor=on(0), last=on(0), eta=args.eta, seed=seed,
        device=args.device)


def inputs(a, x, polarity, reads):
    """B's input for each variant: (variants * seeds * worlds, 4, H, W): two frames, A's state, A's polarity."""
    zero = torch.zeros_like(polarity)
    keep = dict(frames=(1, 1, 0, 0), A=(0, 0, 1, 1), both=(1, 1, 1, 1))
    keep["A-state"] = (0, 0, 1, 0)
    parts = (x[:, 0], x[:, 1], a.state[:, 0], polarity)
    return torch.cat([torch.stack([p if k else zero for p, k in zip(parts, keep[r])], 1) for r in reads])


def simulate(live, fields, labels, args):
    """Train online, then test free-running on fresh episodes; `live(world, memory, said, learn)` runs one
    world step and returns (memory, A's estimate, estimates of every variant)."""
    S, W, H, dev = args.seeds, args.worlds, len(args.horizons), args.device
    torch.manual_seed(args.seed)
    world, memory, said = Straight(S * W, args.size, seed=args.seed, device=dev), None, -torch.ones(1, device=dev)
    for _ in range(args.steps):
        memory, said, _ = live(world, memory, said, True)
        world.step()

    # Free-running test: fresh episodes, fresh states
    env, memory, said, ys, ts, ms = Straight(S * W, args.size, seed=args.seed + 1000, device=dev), None, \
        -torch.ones(1, device=dev), [], [], []
    for f in fields:
        f.state.zero_(), f.before.zero_()
    V = len(labels)
    sums, counts = torch.zeros(V, H, len(AHEAD), device=dev), torch.zeros(len(AHEAD), device=dev)
    for _ in range(args.test):
        memory, said, y = live(env, memory, said, False)
        ys.append(y), ts.append(env.targets(args.horizons).repeat(V, 1, 1, 1)), ms.append(near(env))
        profile(env, y, sums, counts)
        env.step()
    return summarize([dict(reads=r) for r in labels], ys, ts, ms, sums, counts, S, W, args)


def pair(args):
    """A and every variant of B, trained together."""
    S, W, V, H, dev = args.seeds, args.worlds, len(args.reads), len(args.horizons), args.device
    a, b = field(S, W, 1, args, args.seed), field(V * S, W, H, args, args.seed + 1, channels=4)
    one, wake = torch.zeros(S * W, dtype=torch.bool, device=dev), torch.zeros(S * W, device=dev)

    def live(world, memory, said, learn):
        """One world step: polarity from the new frame, then the passes of A and B."""
        x, memory = feed(world, memory, learn, one, wake, 1)
        polarity = (2 * x[:, 0] - 1 - said) / 2
        ta = world.targets([1]) if learn else None
        t = world.targets(args.horizons).repeat(V, 1, 1, 1) if learn else None
        for _ in range(args.passes):
            ya = a.step(x, ta)
            y = b.step(inputs(a, x, polarity, args.reads), t)
        return memory, ya[:, 0], y

    return simulate(live, (a, b), args.reads, args)


def chain(args):
    """A chain of links, one per horizon: link j predicts horizon j and reads the frames, the state of link
    j - 1 and A's polarity; link 0 is A (target: its own next input)."""
    S, W, H, dev = args.seeds, args.worlds, len(args.horizons), args.device
    links = [field(S, W, 1, args, args.seed + j, channels=4) for j in range(H)]
    one, wake = torch.zeros(S * W, dtype=torch.bool, device=dev), torch.zeros(S * W, device=dev)

    def live(world, memory, said, learn):
        """One world step: polarity from the new frame, then the passes of every link in order."""
        x, memory = feed(world, memory, learn, one, wake, 1)
        polarity = (2 * x[:, 0] - 1 - said) / 2
        t = world.targets(args.horizons) if learn else None
        for _ in range(args.passes):
            ys = []
            for j, link in enumerate(links):
                before = links[j - 1].state[:, 0] if j else torch.zeros_like(polarity)
                read = torch.stack([x[:, 0], x[:, 1], before, polarity], 1)
                ys.append(link.step(read, t[:, j:j + 1] if learn else None))
        return memory, ys[0][:, 0], torch.cat(ys, 1)

    return simulate(live, links, ["chain"], args)


def rollout(args):
    """A as a local simulator: trained on real frames, rolled forward on its own estimates in tests."""
    S, W, H, dev = args.seeds, args.worlds, len(args.horizons), args.device
    a = field(S, W, 1, args, args.seed)
    one, wake = torch.zeros(S * W, dtype=torch.bool, device=dev), torch.zeros(S * W, device=dev)

    def live(world, memory, said, learn):
        """Learning: one real step of A. Testing: a rollout from the real frames, A's state then restored to
        where the real step left it."""
        x, memory = feed(world, memory, learn, one, wake, 1)
        for _ in range(args.passes):
            y = a.step(x, world.targets([1]) if learn else None)
        if learn:
            return memory, y[:, 0], None
        kept, lit, out = (a.state.clone(), a.before.clone()), y[:, 0], [y[:, 0]]
        for _ in range(max(args.horizons) - 1):
            x = torch.stack([lit.clamp(min=0), x[:, 0]], 1)  # only answers above 0 count as the ball
            for _ in range(args.passes):
                y = a.step(x)
            lit = y[:, 0]
            out.append(torch.maximum(out[-1], lit))
        a.state, a.before = kept
        return memory, out[0], torch.stack([out[h - 1] for h in args.horizons], 1)

    return simulate(live, (a,), ["rollout"], args)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reads", nargs="+", default=list(READS), help=f"what B reads, of {READS}")
    parser.add_argument("--chain", action="store_true", help="a chain of links, one per horizon, instead of B")
    parser.add_argument("--rollout", action="store_true", help="A alone, rolled forward on its own estimates")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--passes", type=int, default=4, help="passes per world step")
    parser.add_argument("--momentum", type=float, default=0.6, help="state momentum of both fields")
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--eta", type=float, default=0.1)
    parser.add_argument("--name", default="pair")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    start = time.time()
    out = rollout(args) if args.rollout else chain(args) if args.chain else pair(args)
    print(f"  {len(out)} variants x {args.seeds} seeds: {time.time() - start:.0f}s", flush=True)
    report(out, args.horizons)
    path = ROOT / "results" / "grid" / f"{args.name}.json"
    path.write_text(json.dumps(dict(args=vars(args), runs=out), indent=1))


if __name__ == "__main__":
    main()
