"""Grid study, an adaptive medium: activity flows from cell to cell along learned, direction-tagged links.

Each cell holds activity in 9 channels, one per direction it arrived from (8 neighbors, or fresh; with --order 2,
81 channels, one per pair of last two moves; with --blend lam, 9 channels holding a mix that keeps lam of the
old tag on each move), and has its
own link weights W[d, e]: how much activity that arrived from direction d passes on toward neighbor e. One step:
activity propagates along W = slow + fast, then the frame gates it (activity survives only where the frame is
lit, plus a small fresh injection there), so the activity that survives is tagged with the way the ball came;
activity that stays in its cell keeps its tag, since the ball often takes more than one step per pixel.
    fast: within an episode, Hebbian on the ball's path: dF[d, e] = fast_rate * a_prev[d] * frame_now[cell + e],
          fading each step and held to a budget per (cell, d)
    slow: across episodes, the delta rule on the one-step estimate: dS[d, e] = slow_rate * a_prev[d] * error at
          cell + e, the error = frame now - activity that arrived there; mean over worlds
With --echo g, activity arriving where the frame is dark is not cut off but carries on, times g each step.
With --signal, every cell also gets the world's mode (one-hot, e.g. the joystick's action): its links become
W + B_m, B a learned offset per mode (bias, both learn), or W_m, its own links per mode (select, only the
active mode's learn). The forecast holds the current mode. A cell's estimate for horizon k: the most activity arriving at it within k propagation steps from now, with no
frame gating. Training noise on the frames, none in the test; fast learning runs in the test too (it is the
medium's dynamics), slow learning does not. Scores: near AUC per horizon and the line contrast, (ahead - behind)
/ (ahead + behind) at 2-3 px.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn.functional import pad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from functools import partial

from arlu.balls import Bounce, Brake, Joystick, Gravity, Occluded, Reverse, Straight, Wave
from grid import ROOT, auc, pack
from local import AHEAD, near, profile


WORLDS = dict(straight=Straight, bounce=Bounce, occluded=Occluded, two=partial(Straight, balls=2),
    joystick=Joystick, gravity=Gravity, wave=Wave, reverse=Reverse, brake=Brake, fast=partial(Straight, speed=(1.0, 2.0)))
MOVES = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]  # direction e: offset to the neighbor
STAY = 4  # the cell itself
VARIANTS = dict(
    diffuse=dict(fast=0, slow=0),
    fast=dict(fast=1, slow=0),
    slow=dict(fast=0, slow=1),
    both=dict(fast=1, slow=1),
)


def shift(x, dy, dx):
    """Move maps (..., H, W) by (dy, dx), zeros where nothing comes in."""
    p = pad(x, (1, 1, 1, 1))
    n = x.shape[-1]
    return p[..., 1 - dy:1 - dy + n, 1 - dx:1 - dx + n]


def send(a, w):
    """Propagate: activity a (R, 9 in, H, W) through links w (R, 9 in, 9 out, H, W), arriving tagged by direction;
    activity that stays in its cell keeps the tag it came with."""
    out = torch.einsum("rdyx,rdeyx->reyx", a, w)
    moved = torch.stack([shift(out[:, e], *MOVES[e]) for e in range(9)], 1)
    moved[:, STAY] = 0
    return moved + a * w[:, :, STAY]


def blend(a, w, lam):
    """Blended tags: activity moving toward e arrives tagged lam * its old tag mix + (1 - lam) * e; activity that
    stays keeps its tag. lam 0 is send()."""
    out = a[:, :, None] * w  # (R, d, e, H, W)
    moved = torch.stack([shift(out[:, :, e], *MOVES[e]) for e in range(9)], 2)
    moved[:, :, STAY] = 0
    return lam * moved.sum(2) + (1 - lam) * moved.sum(1) + a * w[:, :, STAY]


def send2(a, w):
    """Two-step tags: activity a (R, 81, H, W), tagged by its last two moves (d1, d2), through links w (R, 81, 9,
    H, W); a move e retags it (d2, e), and activity that stays keeps its tag."""
    R, _, n, _ = a.shape
    out = (a[:, :, None] * w).view(R, 9, 9, 9, n, n).sum(1)  # (R, d2, e, H, W), summed over d1
    moved = torch.stack([shift(out[:, :, e], *MOVES[e]) for e in range(9)], 2)  # arrives tagged (d2, e)
    moved[:, :, STAY] = 0
    return moved.reshape(R, 81, n, n) + a * w[:, :, STAY]


def back(x):
    """For every cell, the map x at each of its 9 neighbors (R, 9, H, W)."""
    return torch.stack([shift(x, -dy, -dx) for dy, dx in MOVES], 1)


def snap(world, args):
    """With --snap, every ball moves one pixel a step along one of the 8 grid directions."""
    if args.snap:
        world.vel = (world.vel / world.vel.norm(dim=-1, keepdim=True)).round()


def run(args, fast, slow, noise, record=None):
    """Train the medium on noisy frames, then test its estimates free-running on clean episodes."""
    G, W, n, dev, hs = args.seeds, args.worlds, args.size, args.device, args.horizons
    R = G * W
    C, go = (81, send2) if args.order == 2 else (9, lambda a, w: blend(a, w, args.blend))
    S = torch.full((G, C, 9, n, n), 1 / 9, device=dev)
    F = torch.zeros(R, C, 9, n, n, device=dev)
    a = torch.zeros(R, C, n, n, device=dev)
    B = torch.full((G, args.modes, C, 9, n, n), 1 / 9 if args.signal == "select" else 0.0, device=dev)
    last = {}  # the mode applied since the last step

    def links_for(mode):
        """Each world's links under its mode: shared links plus the mode's offset (bias), the mode's own links
        (select), or the shared links alone (none)."""
        if args.signal == "none" or mode is None:
            return S.repeat_interleave(W, 0) + F
        own = B.repeat_interleave(W, 0)[torch.arange(R, device=dev), mode]
        return (own if args.signal == "select" else S.repeat_interleave(W, 0) + own).clamp(min=0) + F

    def live(world, learn):
        """One world step: propagate, learn the links from the new frame, gate by the frame, estimate."""
        nonlocal a, S, F, B
        mode = getattr(world, "mode", None)
        x = world.frame()
        if learn and noise:
            x = x + world.sigma[:, None, None] * torch.randn_like(x)
        x = x.clamp(0, 1)
        links = links_for(last.get("mode", mode))
        arrived = go(a, links)
        ahead = back(x)
        if fast:
            F = (1 - args.fade) * F + args.fast_rate * a[:, :, None] * ahead[:, None]
            F = F * (args.budget / F.sum(2, keepdim=True).clamp(min=args.budget))
        if slow and learn:
            error = back(x - arrived.sum(1))
            norm = (a ** 2).sum(1, keepdim=True)[:, :, None] + 1
            grads = (a[:, :, None] * error[:, None] / norm).view(G, W, C, 9, n, n)
            if args.signal != "select":
                S = (S + args.slow_rate * grads.mean(1)).clamp(min=0)
            if args.signal != "none" and mode is not None:
                hot = torch.nn.functional.one_hot(last.get("mode", mode), args.modes).float().view(G, W, -1)
                share = hot / hot.sum(1, keepdim=True).clamp(min=1)
                B = B + args.slow_rate * torch.einsum("gwm,gwcexy->gmcexy", share, grads)
        a = x[:, None] * (arrived + args.inject / C)
        if args.unit:
            a = a / a.sum(1, keepdim=True).clamp(min=1e-9) * x[:, None]
        a = a + (1 - x[:, None]) * args.echo * arrived  # where the frame is dark, an echo carries on

        # Estimates: roll the medium forward without frames, holding the current mode
        last["mode"], links = mode, links_for(mode)
        r, best, ys = a, torch.zeros_like(x), []
        for k in range(1, max(hs) + 1):
            r = go(r, links)
            best = torch.maximum(best, r.sum(1))
            if k in hs:
                ys.append(best)
        return torch.stack(ys, 1)

    torch.manual_seed(args.seed)
    world = WORLDS[args.world](R, n, seed=args.seed, device=dev)
    for _ in range(args.steps):
        snap(world, args)
        live(world, True)
        world.step()

    if slow:
        m = S.mean((0, 3, 4)).view(-1, 9, 9).mean(0)  # (last move, next move)
        print(f"  slow links: straight-on {m.diagonal().mean():.3f}, others {(m.sum() - m.trace()) / 72:.3f}", flush=True)
    env = WORLDS[args.world](R, n, seed=args.seed + 1000, device=dev)
    a.zero_(), F.zero_(), last.clear()
    sums, counts = torch.zeros(1, len(hs), len(AHEAD), device=dev), torch.zeros(len(AHEAD), device=dev)
    ys, ts, ms = [], [], []
    frames = []
    for i in range(args.test):
        snap(env, args)
        y = live(env, False)
        ys.append(y), ts.append(env.targets(hs)), ms.append(near(env))
        profile(env, y, sums, counts)
        if i < args.record:
            frames.append((env.frame()[0].clamp(0, 1), ts[-1][0], y[0], by_move(a[0])))
        env.step()
    out = score(ys, ts, ms, sums, counts, args, getattr(env, "hidden", None))
    if frames and record:
        save(record, frames, by_move(S[0]) / (S.shape[1] // 9), env, out, args)
    return out


def by_move(a):
    """Activity or links by last move: two-step channels (81) summed over the move before."""
    return a.view(9, 9, *a.shape[1:]).sum(0) if a.shape[0] == 81 else a


def save(name, frames, links, env, out, args):
    """Save one world's test steps for the dashboard (site/assets/medium): frame, targets, estimates (scaled
    to the step's largest), channels, and the cells' slow links; and list it in index.json."""
    x, t, y, a = (torch.stack(v) for v in zip(*frames))
    y = y / y.flatten(2).amax(-1).clamp(min=1e-9)[..., None, None]
    n = args.size
    rec = dict(name=name, steps=len(frames), size=n, horizons=args.horizons, scale=100, x=pack(x, 100),
        t=pack(t, 1), y=pack(y, 100), a=pack(a.clamp(0, 1.27), 100),
        links=pack(links.permute(2, 3, 0, 1).reshape(n * n, 81).clamp(0, 1.27), 100),
        hidden=env.hidden.flatten().int().tolist() if hasattr(env, "hidden") else None)
    folder = ROOT / "site" / "assets" / "medium"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(rec))
    index = json.loads((folder / "index.json").read_text()) if (folder / "index.json").exists() else []
    entry = dict(name=name, label=f"{args.label or args.name}, {name.split('-')[-1]} links", world=args.world,
        scores=out)
    index = [e for e in index if e["name"] != name] + [entry]
    (folder / "index.json").write_text(json.dumps(index, indent=1))


def score(ys, ts, ms, sums, counts, args, hidden=None):
    """Near AUC per horizon (mean over seeds) and the ahead-behind line contrast; with an occluder, also the AUC
    of the cells it hides, where any estimate must come from the medium's memory."""
    G, W, hs = args.seeds, args.worlds, args.horizons
    y = torch.stack(ys).view(args.test, G, W, len(hs), -1).permute(1, 3, 0, 2, 4).flatten(2)
    t = torch.stack(ts).view(args.test, G, W, len(hs), -1).permute(1, 3, 0, 2, 4).flatten(2)
    m = torch.stack(ms).view(args.test, G, W, -1).transpose(0, 1).flatten(1)
    prof = sums[0] / counts.clamp(min=1)
    at = lambda k, d: prof[k, d - AHEAD.start]
    out = {}
    for k, h in enumerate(hs):
        near_auc = sum(auc(y[g, k][m[g]], t[g, k][m[g]] > 0) for g in range(G)) / G
        ahead, behind = at(k, 2) + at(k, 3), at(k, -2) + at(k, -3)
        out[h] = dict(near_auc=near_auc, contrast=((ahead - behind) / (ahead + behind).clamp(min=1e-9)).item())
        if hidden is not None:
            cells = hidden.flatten().repeat(args.test * W)
            out[h]["hidden_auc"] = sum(auc(y[g, k][cells], t[g, k][cells] > 0) for g in range(G)) / G
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument("--fast-rate", type=float, default=0.5)
    parser.add_argument("--fade", type=float, default=0.1, help="fast weights' fade per step")
    parser.add_argument("--budget", type=float, default=1.0, help="most outgoing fast weight per (cell, in)")
    parser.add_argument("--slow-rate", type=float, default=0.1)
    parser.add_argument("--inject", type=float, default=0.1, help="fresh activity where the frame is lit")
    parser.add_argument("--world", choices=list(WORLDS), default="straight")
    parser.add_argument("--signal", choices=["none", "bias", "select"], default="none",
        help="per-cell mode input: none, link offsets per mode (bias), own links per mode (select)")
    parser.add_argument("--modes", type=int, default=5, help="modes of the signal (joystick: 5)")
    parser.add_argument("--order", type=int, choices=[1, 2], default=1, help="moves in each direction tag")
    parser.add_argument("--blend", type=float, default=0.0, help="share of the old tag kept on a move (order 1)")
    parser.add_argument("--echo", type=float, default=0.0, help="share of arriving activity kept where dark")
    parser.add_argument("--snap", action="store_true", help="balls move along the 8 grid directions only")
    parser.add_argument("--unit", action="store_true", help="each lit cell holds activity 1 in all")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--name", default="medium")
    parser.add_argument("--record", type=int, default=0, help="test steps of one world to save for the dashboard")
    parser.add_argument("--label", default="", help="the recording's name on the dashboard")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    results = []
    for noise in (0, 1):
        for name in args.variants:
            start = time.time()
            record = f"{args.name}-{name}" if args.record and noise else None
            out = run(args, noise=noise, record=record, **VARIANTS[name])
            results.append(dict(variant=name, noise=noise, scores=out))
            cells = "  ".join(f"h{h} {s['near_auc']:.2f} {s['contrast']:+.2f}"
                + (f" hid {s['hidden_auc']:.2f}" if "hidden_auc" in s else "") for h, s in out.items())
            print(f"{name:8s} noise {noise}: {cells}   ({time.time() - start:.0f}s)", flush=True)
    path = ROOT / "results" / "grid" / f"{args.name}.json"
    path.write_text(json.dumps(dict(args=vars(args), runs=results), indent=1))


if __name__ == "__main__":
    main()
