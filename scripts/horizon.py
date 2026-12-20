"""Grid study, the profile medium: every cell learns its activity over the next H steps (a profile) from a
template teacher, with a 9 x 9 direction map per slot and a ReLU threshold.

Plan: notes/2026-12-20-profile-medium/plan.md. A global step computes the profile slot by slot (a sweep):
slot 0 is the present (the frame gates last step's slot-1 forecast, each lit cell holds 1, dark cells keep
--carry of it), and slot h is what arrives from the neighbors' slot h - 1 along W[h], through
relu(total - theta). The teacher applies a template to each cell's future frames: a ramp from 0 (--ramp r
steps before) up to 1 when the ball arrives, a dip to -dip right after, back to 0 at --tail m. Links and
thresholds learn by the delta rule per slot, lagging until the teacher's frames are in:
    A: teacher-forced, every slot at once; the senders' activity is the teacher's positive part
    B: stepped; the sweep runs on the medium's own activity, as in the test
Test: clean episodes, learning off, free running; a cell's estimate for horizon k is the most activity in
its slots 1..k, scored as in scripts/medium.py.
"""
import argparse
import json
import time
from collections import deque

import torch
from torch.nn.functional import one_hot

from grid import ROOT
from local import AHEAD, near, profile
from medium import WORLDS, back, blend, score


def tags(x):
    """Each frame's arrival direction per cell (R, T - 1, 9, n, n), for frames 1..T-1 of x (R, T, n, n): the
    neighbors lit one frame earlier, shared out; none lit, all tags alike."""
    prev = back(x[:, :-1]).flip(1).transpose(1, 2)  # x one frame earlier at c - MOVES[d]
    total = prev.sum(2, keepdim=True)
    return torch.where(total > 1e-6, prev / total.clamp(min=1e-9), torch.full_like(prev, 1 / 9))


def template(args):
    """The template's nonzero values (j, k) by offset j from the arrival: the ramp (j <= 0), the dip (j >= 1)."""
    r, m, dip = args.ramp, args.tail, args.dip
    ramp = [(j, 1 + j / r) for j in range(1 - r, 1)]
    tail = [(j, -dip * (m - j) / (m - 1)) for j in range(1, m)] if dip else []
    return ramp, tail


def teacher(X, s, H, ramp, tail):
    """The teacher profile of the state at frame s of the stack X (R, T, n, n), slots 0..H: totals (R, H + 1,
    n, n), where the stronger of ramp and dip wins, and the ramp part by arrival tag (R, H + 1, 9, n, n)."""
    share = tags(X)
    win = lambda j: X[:, s - j:s - j + H + 1]  # frame s + h - j for each slot h
    pos = torch.stack([k * win(j) for j, k in ramp]).amax(0)
    tagged = torch.stack([k * win(j)[:, :, None] * share[:, s - j - 1:s - j + H] for j, k in ramp]).amax(0)
    tagged = tagged * (pos / tagged.sum(2).clamp(min=1e-9))[:, :, None]
    neg = torch.stack([k * win(j) for j, k in tail]).amin(0) if tail else torch.zeros_like(pos)
    return torch.where(pos >= -neg, pos, neg), tagged


def run(args):
    """Train the profile medium on noisy frames, then test its estimates free-running on clean episodes."""
    G, W, n, dev, H, M = args.seeds, args.worlds, args.size, args.device, args.slots, args.modes
    R, hs = G * W, args.horizons
    S = torch.full((G, H if args.per_slot else 1, 9, 9, n, n), 1 / 9, device=dev)
    B = torch.zeros(G, M, S.shape[1], 9, 9, n, n, device=dev)
    theta = torch.zeros(G, H, n, n, device=dev)
    ramp, tail = template(args)
    s0 = max(1, args.tail - 1) if tail else 1  # frames kept before the state: the dip looks back
    span = s0 + H + args.ramp  # frames in the stack: the ramp looks ahead r - 1 past slot H
    rows = torch.arange(R, device=dev)[:, None] // W
    slots = torch.arange(H, device=dev)[None] * args.per_slot

    def links(modes):
        """Each world's links per slot (R, H, 9, 9, n, n), plus its mode's offsets (modes (R, H), or None)."""
        L = S[rows, slots]
        if modes is not None:
            L = L + B[rows, modes, slots]
        return L.clamp(min=0)

    def hold(mode):
        """The current mode held over all slots, or None without a signal."""
        return None if mode is None or args.signal == "none" else mode[:, None].expand(-1, H)

    def slot(a, w, th):
        """One slot: activity a (N, 9, n, n) sent along links w (N, 9, 9, n, n), then relu(total - th); tags
        keep their share. Returns the activity and the arriving total."""
        got = blend(a, w, args.blend)
        u = got.sum(1)
        return got * ((u - th).clamp(min=0) / u.clamp(min=1e-9))[:, None], u

    def sweep(a, L, k=H):
        """Slots 0..k from the present a (R, 9, n, n): activity (R, k + 1, 9, n, n), arriving (R, k, n, n)."""
        th, out, us = theta.repeat_interleave(W, 0), [a], []
        for h in range(k):
            z, u = slot(out[-1], L[:, h], th[:, h])
            out.append(z), us.append(u)
        return torch.stack(out, 1), torch.stack(us, 1)

    def present(x, z1):
        """Slot 0: the frame gates last step's slot-1 forecast z1, each lit cell holds 1; dark cells keep a
        share --carry of it."""
        a = x[:, None] * (z1 + args.inject / 9)
        a = a / a.sum(1, keepdim=True).clamp(min=1e-9) * x[:, None]
        return a + args.carry * (1 - x[:, None]) * z1

    def learn(sent, z, u, T, modes):
        """The delta rule per slot: sent (R, H, 9, n, n), the senders' activity at slots 0..H-1; z, u and T
        (R, H, n, n), the total out, arriving and taught at slots 1..H."""
        nonlocal S, B, theta
        err = T - z
        if args.threshold:
            err = err * (u > theta.repeat_interleave(W, 0))
            theta = (theta - args.theta_rate * err.view(G, W, H, n, n).mean(1)).clamp(min=0)
        norm = (sent ** 2).sum(2, keepdim=True)[:, :, :, None] + 1
        ahead = back(err).transpose(1, 2)  # the error at each neighbor (R, H, 9, n, n)
        grads = (sent[:, :, :, None] * ahead[:, :, None] / norm).view(G, W, H, 9, 9, n, n)
        step = grads.mean(1) if args.per_slot else grads.mean((1, 2))[:, None]
        S = (S + args.rate * step).clamp(min=0)
        if modes is not None:
            hot = one_hot(modes, M).float().view(G, W, H, M)
            share = hot / hot.sum(1, keepdim=True).clamp(min=1)
            per = torch.einsum("gwhm,gwhdexy->gmhdexy", share, grads)
            B = B + args.rate * (per if args.per_slot else per.mean(2, keepdim=True))

    # Training: learn the state from `span - s0 - 1` steps ago once its teacher's frames are in
    torch.manual_seed(args.seed)
    world = WORLDS[args.world](R, n, seed=args.seed, device=dev)
    frames, states, modes = deque(maxlen=span), deque(maxlen=span), deque(maxlen=span)
    z1 = torch.zeros(R, 9, n, n, device=dev)
    for _ in range(args.steps):
        x = world.frame()
        if args.noise:
            x = x + world.sigma[:, None, None] * torch.randn_like(x)
        x = x.clamp(0, 1)
        mode = getattr(world, "mode", None)
        a = present(x, z1)
        frames.append(x), states.append(a), modes.append(mode)
        if args.mode == "B":
            z1 = sweep(a, links(hold(mode)), 1)[0][:, 1]
        if len(frames) == span:
            T, Tp = teacher(torch.stack(list(frames), 1), s0, H, ramp, tail)
            seq = torch.stack(list(modes)[s0:s0 + H], 1) if args.signal != "none" else None
            L = links(seq)
            if args.mode == "A":
                th = theta.repeat_interleave(W, 0).flatten(0, 1)
                z, u = slot(Tp[:, :H].flatten(0, 1), L.flatten(0, 1), th)
                sent, z, u = Tp[:, :H], z.view(R, H, 9, n, n), u.view(R, H, n, n)
            else:
                out, u = sweep(states[s0], L)
                sent, z = out[:, :H], out[:, 1:]
            learn(sent, z.sum(2), u, T[:, 1:], seq)
        world.step()
    print(f"  threshold mean {theta.mean():.3f}, max {theta.max():.3f}", flush=True)

    # Test: clean episodes, learning off, free running under the held mode
    env = WORLDS[args.world](R, n, seed=args.seed + 1000, device=dev)
    z1 = torch.zeros(R, 9, n, n, device=dev)
    sums, counts = torch.zeros(1, len(hs), len(AHEAD), device=dev), torch.zeros(len(AHEAD), device=dev)
    ys, ts, ms = [], [], []
    for _ in range(args.test):
        out, _ = sweep(present(env.frame().clamp(0, 1), z1), links(hold(getattr(env, "mode", None))))
        z1 = out[:, 1]
        y = out[:, 1:].sum(2).cummax(1).values[:, [h - 1 for h in hs]]
        ys.append(y), ts.append(env.targets(hs)), ms.append(near(env))
        profile(env, y, sums, counts)
        env.step()
    return score(ys, ts, ms, sums, counts, args, getattr(env, "hidden", None))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["A", "B"], default="B", help="teacher-forced (A) or stepped (B)")
    parser.add_argument("--slots", type=int, default=8, help="profile length H")
    parser.add_argument("--ramp", type=int, default=1, help="template: ramp length r (1: no ramp)")
    parser.add_argument("--dip", type=float, default=0.0, help="template: dip depth after the arrival")
    parser.add_argument("--tail", type=int, default=2, help="template: the dip is back to 0 at this offset")
    parser.add_argument("--carry", type=float, default=0.0, help="share of the forecast kept in dark cells")
    parser.add_argument("--per-slot", action="store_true", help="own links per slot (else shared)")
    parser.add_argument("--threshold", action="store_true", help="learn a ReLU threshold per cell and slot")
    parser.add_argument("--theta-rate", type=float, default=0.05)
    parser.add_argument("--rate", type=float, default=5.0, help="the links' learning rate")
    parser.add_argument("--blend", type=float, default=0.0, help="share of the old tag kept on a move")
    parser.add_argument("--inject", type=float, default=0.1, help="fresh activity where the frame is lit")
    parser.add_argument("--world", choices=list(WORLDS), default="straight")
    parser.add_argument("--signal", choices=["none", "bias"], default="none", help="mode offsets on links")
    parser.add_argument("--modes", type=int, default=5)
    parser.add_argument("--noise", type=int, default=1, help="training noise on the frames (0 / 1)")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--name", default="horizon")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    assert max(args.horizons) <= args.slots, "horizons beyond the profile"

    start = time.time()
    out = run(args)
    cells = "  ".join(f"h{h} {s['near_auc']:.2f} {s['contrast']:+.2f}" for h, s in out.items())
    print(f"{args.name}: {cells}   ({time.time() - start:.0f}s)", flush=True)
    path = ROOT / "results" / "grid" / f"{args.name}.json"
    path.write_text(json.dumps(dict(args=vars(args), scores=out), indent=1))


if __name__ == "__main__":
    main()
