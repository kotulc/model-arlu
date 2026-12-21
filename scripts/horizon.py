"""Grid study, the profile medium: every cell learns its activity over the next H steps (a profile) from a
template teacher; the H slots are the layers of a dynamics network.

Plan and results: notes/2026-12-20-profile-medium/plan.md. A global step computes the profile slot by slot
(a sweep): slot 0 is the present (the frame gates last step's slot-1 forecast, each lit cell holds 1, dark
cells keep --carry of it), and slot h is what arrives from the neighbors' slot h - 1 along the links, through
relu(total - theta). Activity is tagged by the offset of the move that brought it (blended with its old tag;
stays keep their tag); --reach sets the neighborhood, (2 reach + 1)^2 offsets, so a tag can hold a speed.
Links per slot: own (one map per slot), shared, base (a base learned at slot 1 plus per-slot offsets), or
tied (the base alone).
The teacher applies a template to each cell's future frames: a ramp from 0 (--ramp r steps before) up to 1
when the ball arrives, a dip to -dip right after, back to 0 at --tail m. Links and thresholds learn by the
delta rule per slot on the medium's own sweep, lagging until the teacher's frames are in.
Test: clean episodes, learning off, free running; a cell's estimate for horizon k is the most activity in its
slots 1..k, scored as in scripts/medium.py, plus the dynamics check per slot (fidelity, center).
"""
import argparse
import json
import time
from collections import deque

import torch
from torch.nn.functional import one_hot, pad

from grid import ROOT
from local import AHEAD, near, profile
from medium import WORLDS, score, snap


def offsets(reach):
    """The neighborhood's move offsets (dy, dx), row by row; the middle one is the stay."""
    span = range(-reach, reach + 1)
    return [(dy, dx) for dy in span for dx in span]


def shift(x, dy, dx, reach):
    """Move maps (..., n, n) by (dy, dx), zeros where nothing comes in."""
    p, n = pad(x, (reach,) * 4), x.shape[-1]
    return p[..., reach - dy:reach - dy + n, reach - dx:reach - dx + n]


def template(args):
    """The template's nonzero values (j, k) by offset j from the arrival: the ramp (j <= 0), the dip (j >= 1)."""
    r, m, dip = args.ramp, args.tail, args.dip
    ramp = [(j, 1 + j / r) for j in range(1 - r, 1)]
    tail = [(j, -dip * (m - j) / (m - 1)) for j in range(1, m)] if dip else []
    return ramp, tail


def teacher(X, s, H, ramp, tail):
    """The teacher profile (R, H, n, n) for slots 1..H of the state at frame s of the stack X (R, T, n, n):
    the template around each cell's future frames, the stronger of ramp and dip winning."""
    win = lambda j: X[:, s + 1 - j:s + 1 - j + H]  # frame s + h - j for each slot h
    pos = torch.stack([k * win(j) for j, k in ramp]).amax(0)
    neg = torch.stack([k * win(j) for j, k in tail]).amin(0) if tail else torch.zeros_like(pos)
    return torch.where(pos >= -neg, pos, neg)


class Medium:
    """The profile medium for G seeds x W worlds: links S (+ per-slot offsets D, + mode offsets B) and
    thresholds theta, per cell."""

    def __init__(self, args):
        self.args, G, W, n, H = args, args.seeds, args.worlds, args.size, args.slots
        self.moves = offsets(args.reach)
        K, dev = len(self.moves), args.device
        self.K, self.stay, self.R = K, K // 2, G * W
        self.S = torch.full((G, H if args.layers == "own" else 1, K, K, n, n), 1 / K, device=dev)
        self.D = torch.zeros(G, H, K, K, n, n, device=dev) if args.layers == "base" else None
        self.B = torch.zeros(G, args.modes, self.S.shape[1], K, K, n, n, device=dev)
        self.theta = torch.zeros(G, H, n, n, device=dev)
        self.group = torch.arange(self.R, device=dev) // W

    def links(self, h, mode=None):
        """Every world's links at slot h (R, K, K, n, n), plus its mode's offsets (mode (R,)), or with no
        mode the offsets' mean over modes (the dynamics expected over actions)."""
        s = h if self.args.layers == "own" else 0
        L = self.S[self.group, s]
        if self.D is not None:
            L = L + self.D[self.group, h]
        if mode is not None:
            L = L + self.B[self.group, mode, s]
        elif self.args.signal != "none":
            L = L + self.B[self.group, :, s].mean(1)
        L = L.clamp(min=0)
        return L / L.sum(2, keepdim=True).clamp(min=1e-9) if self.args.conserve else L

    def send(self, a, w):
        """Activity a (R, K, n, n) along links w: a move e retags it lam * old tags + (1 - lam) * e; stays keep
        their tag. Returns the arriving activity, tagged."""
        lam, reach = self.args.blend, self.args.reach
        out = a[:, :, None] * w
        moved = torch.stack([shift(out[:, :, e], *m, reach) for e, m in enumerate(self.moves)], 2)
        moved[:, :, self.stay] = 0
        return lam * moved.sum(2) + (1 - lam) * moved.sum(1) + a * w[:, :, self.stay]

    def back(self, x):
        """For every cell, the map x (R, n, n) at each of its neighbors (R, K, n, n)."""
        return torch.stack([shift(x, -dy, -dx, self.args.reach) for dy, dx in self.moves], 1)

    def present(self, x, z1):
        """Slot 0: the frame gates last step's slot-1 forecast z1, each lit cell holds 1; dark cells keep a
        share --carry of it, at most 1 in all."""
        a = x[:, None] * (z1 + self.args.inject / self.K)
        a = a / a.sum(1, keepdim=True).clamp(min=1e-9) * x[:, None]
        dark = self.args.carry * (1 - x[:, None]) * z1
        return a + dark / dark.sum(1, keepdim=True).clamp(min=1)

    def sweep(self, a, modes=None, k=None, T=None):
        """Slots 0..k from the present a (R, K, n, n), under modes (R, k) or None: activity (R, k + 1, K, n, n).
        With a teacher T (R, k, n, n), every slot learns by the delta rule, applied after the sweep."""
        args = self.args
        k, out, steps = k or args.slots, [a], []
        th = self.theta.repeat_interleave(args.worlds, 0)
        for h in range(k):
            mode = None if modes is None else modes[:, h]
            w = self.links(h, mode)
            got = self.send(out[-1], w)
            u = got.sum(1)
            z = got * ((u - th[:, h]).clamp(min=0) / u.clamp(min=1e-9))[:, None]
            if T is not None:
                steps.append(self.delta(out[-1], z.sum(1), u, T[:, h], th[:, h]))
            out.append(z)
        if T is not None:
            self.update(steps, modes)
        return torch.stack(out, 1)

    def delta(self, sent, z, u, T, th):
        """One slot's delta step per world (G, W, K, K, n, n), and its threshold step (G, n, n)."""
        args = self.args
        err = T - z
        if args.threshold:
            err = err * (u > th)
        norm = (sent ** 2).sum(1)[:, None, None] + 1
        grads = sent[:, :, None] * self.back(err)[:, None] / norm
        shape = (args.seeds, args.worlds) + grads.shape[1:]
        return grads.view(shape), -err.view(args.seeds, args.worlds, *err.shape[1:]).mean(1)

    def update(self, steps, modes):
        """Apply the slots' steps: own links per slot, or the base from slot 1, offsets per slot; mode offsets
        by the mode each world was in; thresholds."""
        args = self.args
        M = args.modes
        grads = torch.stack([g for g, _ in steps], 2)  # (G, W, H, K, K, n, n)
        step = grads.mean(1)
        base = dict(own=step, shared=step.mean(1, keepdim=True)).get(args.layers, step[:, :1])
        self.S = (self.S + args.rate * base).clamp(min=0)
        if self.D is not None:
            self.D = self.D + args.rate * step
        if modes is not None:
            hot = one_hot(modes, M).float().view(args.seeds, args.worlds, -1, M)
            share = hot / hot.sum(1, keepdim=True).clamp(min=1)
            per = torch.einsum("gwhm,gwhdexy->gmhdexy", share, grads)
            self.B = self.B + args.rate * (per if self.B.shape[2] > 1 else per.mean(2, keepdim=True))
        if args.threshold:
            th = torch.stack([t for _, t in steps], 1)
            self.theta = (self.theta + args.theta_rate * th).clamp(min=0)

    def report(self):
        """Print the learned links per slot: the share going straight on, and staying, of moving tags."""
        args, H = self.args, self.args.slots
        eff = self.S.expand(-1, H, -1, -1, -1, -1) + (self.D if self.D is not None else 0)
        m = eff.clamp(min=0).mean((0, 4, 5))
        m = m / m.sum(2, keepdim=True)
        moving = [d for d in range(self.K) if d != self.stay]
        on, stay = m[:, moving, moving].mean(1), m[:, moving, self.stay].mean(1)
        print(f"  theta mean {self.theta.mean():.3f}; straight-on by slot "
            + " ".join(f"{v:.2f}" for v in on.tolist()) + f"; stay {stay[0]:.2f}", flush=True)
        if args.signal != "none":  # where control matters: the mode offsets' size by row
            rows = self.B.abs().mean((0, 1, 2, 3, 4, 6))
            print("  control by row " + " ".join(f"{v / rows.max():.2f}" for v in rows.tolist()), flush=True)


def occupancy(env, H):
    """Where the balls truly are 1..H steps ahead (R, H, n, n), 1 at each ball's pixel."""
    n, R = env.size, env.runs
    pos, inside = env.ahead(torch.arange(1, H + 1, device=env.device))
    cell = pos.floor().long().clamp(0, n - 1)
    run = torch.arange(R, device=env.device)[:, None, None].expand_as(inside)
    slot = torch.arange(H, device=env.device)[None, None].expand_as(inside)
    out = torch.zeros(R, H, n, n, device=env.device)
    out[run[inside], slot[inside], cell[..., 1][inside], cell[..., 0][inside]] = 1.0
    return out


def check(env, z, sums, counts, fid):
    """The dynamics check per slot: add the slots' activity and the truth binned along the ball's line, and
    each slot's fidelity, the cosine between its activity and where the ball truly is then."""
    truth = occupancy(env, z.shape[1])
    profile(env, torch.cat([z, truth]), sums, counts)
    cos = (z * truth).sum((2, 3)) / (z.norm(dim=(2, 3)) * truth.norm(dim=(2, 3))).clamp(min=1e-9)
    has = truth.sum((2, 3)) > 0
    fid += torch.stack([(cos * has).sum(0), has.sum(0)])


def summary(sums, counts, fid):
    """Per slot: fidelity, and the center along the ball's line (px ahead of the ball) of activity and truth."""
    prof = sums / counts.clamp(min=1)
    dist = torch.tensor(list(AHEAD), device=prof.device, dtype=torch.float)
    center = (prof.clamp(min=0) * dist).sum(2) / prof.clamp(min=0).sum(2).clamp(min=1e-9)
    return dict(fidelity=(fid[0] / fid[1].clamp(min=1)).tolist(), center=center[0].tolist(),
        truth=center[1].tolist())


def frames(world, noise):
    """The world's frame in 0..1, with its training noise if `noise`."""
    x = world.frame()
    if noise:
        x = x + world.sigma[:, None, None] * torch.randn_like(x)
    return x.clamp(0, 1)


def train(med, args, head=None):
    """Run the medium on noisy frames; learn the state from L steps ago once its teacher's frames are in. A
    head (e.g. reward nodes) observes every step (keeping its own state per step) and learns from it, the
    modes and the world's signal over the same frames."""
    H, n = args.slots, args.size
    ramp, tail = template(args)
    s0 = max(0, args.tail - 2) if tail else 0  # frames kept before the state: the dip looks back
    span = s0 + H + args.ramp  # the ramp looks ahead r - 1 past slot H
    world = WORLDS[args.world](med.R, n, seed=args.seed, device=args.device)
    past, states, modes, signal, kept = (deque(maxlen=span) for _ in range(5))
    z1 = torch.zeros(med.R, med.K, n, n, device=args.device)
    for _ in range(args.steps):
        snap(world, args)
        x, mode = frames(world, args.noise), getattr(world, "mode", None)
        a = med.present(x, z1)
        past.append(x), states.append(a), modes.append(mode), signal.append(getattr(world, "reward", None))
        kept.append(head.observe(x, a, mode) if head is not None else None)
        z1 = med.sweep(a, hold(mode, args), 1)[:, 1]
        if len(past) == span:
            T = teacher(torch.stack(list(past), 1), s0, H, ramp, tail)
            seq = torch.stack(list(modes)[s0:s0 + H], 1) if args.signal != "none" else None
            out = med.sweep(states[s0], seq, T=T)
            if head is not None:
                head.learn(kept[s0], seq, torch.stack(list(signal), 1), s0)
        world.step()


def hold(mode, args, k=None):
    """The current mode held over k slots, or None without a signal."""
    return None if mode is None or args.signal == "none" else mode[:, None].expand(-1, k or args.slots)


def test(med, args):
    """Clean episodes, learning off, free running under the held mode: scores and the dynamics check."""
    H, n, hs, dev = args.slots, args.size, args.horizons, args.device
    env = WORLDS[args.world](med.R, n, seed=args.seed + 1000, device=dev)
    z1 = torch.zeros(med.R, med.K, n, n, device=dev)
    sums, counts = torch.zeros(1, len(hs), len(AHEAD), device=dev), torch.zeros(len(AHEAD), device=dev)
    slot_sums, slot_counts = torch.zeros(2, H, len(AHEAD), device=dev), torch.zeros(len(AHEAD), device=dev)
    fid, ys, ts, ms = torch.zeros(2, H, device=dev), [], [], []
    for _ in range(args.test):
        snap(env, args)
        out = med.sweep(med.present(env.frame().clamp(0, 1), z1), hold(getattr(env, "mode", None), args))
        z1, z = out[:, 1], out[:, 1:].sum(2)
        y = z.cummax(1).values[:, [h - 1 for h in hs]]
        ys.append(y), ts.append(env.targets(hs)), ms.append(near(env))
        profile(env, y, sums, counts)
        check(env, z, slot_sums, slot_counts, fid)
        env.step()
    out = score(ys, ts, ms, sums, counts, args, getattr(env, "hidden", None))
    out["slots"] = summary(slot_sums, slot_counts, fid)
    return out


def parser():
    """The command line, shared with the scripts built on the medium."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--slots", type=int, default=8, help="profile length H (layers)")
    p.add_argument("--layers", choices=["own", "shared", "base", "tied"], default="base",
        help="links per slot: own, shared by all, a base learned at slot 1 plus per-slot offsets, or the base "
        "alone (tied)")
    p.add_argument("--reach", type=int, default=1, help="neighborhood radius: (2 reach + 1)^2 move offsets")
    p.add_argument("--ramp", type=int, default=6, help="template: ramp length r (1: no ramp)")
    p.add_argument("--dip", type=float, default=0.0, help="template: dip depth after the arrival")
    p.add_argument("--tail", type=int, default=2, help="template: the dip is back to 0 at this offset")
    p.add_argument("--carry", type=float, default=0.5, help="share of the forecast kept in dark cells")
    p.add_argument("--conserve", type=int, default=0, help="each cell passes on all its activity (0 / 1)")
    p.add_argument("--threshold", type=int, default=1, help="learn a ReLU threshold per cell and slot (0 / 1)")
    p.add_argument("--theta-rate", type=float, default=0.05)
    p.add_argument("--rate", type=float, default=20.0, help="the links' learning rate")
    p.add_argument("--blend", type=float, default=0.75, help="share of the old tag kept on a move")
    p.add_argument("--inject", type=float, default=0.1, help="fresh activity where the frame is lit")
    p.add_argument("--snap", action="store_true", help="balls move 1 px a step on the 8 grid lines")
    p.add_argument("--world", choices=list(WORLDS), default="straight")
    p.add_argument("--signal", choices=["none", "bias"], default="none", help="mode offsets on links")
    p.add_argument("--modes", type=int, default=5)
    p.add_argument("--noise", type=int, default=1, help="training noise on the frames (0 / 1)")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--test", type=int, default=100)
    p.add_argument("--size", type=int, default=16)
    p.add_argument("--name", default="horizon")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


@torch.no_grad()
def main():
    args = parser().parse_args()
    assert max(args.horizons) <= args.slots, "horizons beyond the profile"
    start = time.time()
    torch.manual_seed(args.seed)
    med = Medium(args)
    train(med, args)
    med.report()
    out = test(med, args)
    slots = out["slots"]
    cells = "  ".join(f"h{h} {out[h]['near_auc']:.2f} {out[h]['contrast']:+.2f}" for h in args.horizons)
    print(f"{args.name}: {cells}   ({time.time() - start:.0f}s)", flush=True)
    print("  fidelity " + " ".join(f"{v:.2f}" for v in slots["fidelity"]), flush=True)
    print("  center   " + " ".join(f"{v:.1f}" for v in slots["center"]), flush=True)
    print("  truth    " + " ".join(f"{v:.1f}" for v in slots["truth"]), flush=True)
    path = ROOT / "results" / "grid" / f"{args.name}.json"
    path.write_text(json.dumps(dict(args=vars(args), scores=out), indent=1))


if __name__ == "__main__":
    main()
