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
With --squash, each cell's arriving total passes a nonlinearity every step (tanh, or coin: tanh of the total
plus its cross term, so streams that meet add superlinearly); k rollout steps then act as k layers.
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

from arlu.balls import Bounce, Brake, Dodge, Joystick, Gravity, Occluded, Paddle, Reach, Reverse, Straight, Wave
from grid import ROOT, auc, pack
from local import AHEAD, near, profile


WORLDS = dict(straight=Straight, bounce=Bounce, occluded=Occluded, two=partial(Straight, balls=2),
    joystick=Joystick, paddle=Paddle, dodge=Dodge, reach=Reach, gravity=Gravity, wave=Wave, reverse=Reverse, brake=Brake, fast=partial(Straight, speed=(1.0, 2.0)))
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


def squash(a, kind):
    """A nonlinearity on each cell's arriving total, keeping its tag mix: none, tanh, or coin, tanh of the total
    plus its cross term (total^2 - sum of squared channels: activity arriving with different tags at once)."""
    if kind == "none":
        return a
    total = a.sum(1, keepdim=True)
    cross = total ** 2 - (a ** 2).sum(1, keepdim=True) if kind == "coin" else 0
    return a * torch.tanh(total + cross) / total.clamp(min=1e-9)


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
    C, step = (81, send2) if args.order == 2 else (9, lambda a, w: blend(a, w, args.blend))
    go = lambda a, w: squash(step(a, w), args.squash)
    S = torch.full((G, C, 9, n, n), 1 / 9, device=dev)
    F = torch.zeros(R, C, 9, n, n, device=dev)
    a = torch.zeros(R, C, n, n, device=dev)
    B = torch.full((G, args.modes, C, 9, n, n), 1 / 9 if args.signal == "select" else 0.0, device=dev)
    last = {}  # the mode applied since the last step
    gain, err = torch.zeros(G, n, n, device=dev), torch.zeros(G, n, n, device=dev)  # the body map's averages

    def body():
        """Each cell's ownership (R, 1, H, W): how much knowing the mode cut its prediction error, on average."""
        own = (gain / err.clamp(min=1e-9)).clamp(0, 1)
        return own.repeat_interleave(W, 0)[:, None]

    def links_for(mode):
        """Each world's links under its mode: shared links plus the mode's offset (bias), the mode's own links
        (select), or the shared links alone (none)."""
        if args.signal == "none" or mode is None:
            return S.repeat_interleave(W, 0) + F
        own = B.repeat_interleave(W, 0)[torch.arange(R, device=dev), mode]
        return (own if args.signal == "select" else S.repeat_interleave(W, 0) + own).clamp(min=0) + F

    def rollout(r, mode, k, cross=False):
        """Activity arriving at each cell over k free steps without frames (R, k, H, W), holding a mode or
        following a list of k modes (ints, the same for every world); with cross, also each cell's cross term,
        total^2 - sum of squared channels: activity arriving with different tags at once (R, k, 2, H, W)."""
        modes, cache, out = mode if isinstance(mode, list) else [mode] * k, {}, []
        reps = r.shape[0] // R  # several activity maps per world share its links
        for m in modes:
            key = m if isinstance(m, int) else id(m)
            if key not in cache:
                links = links_for(torch.full((R,), m, device=dev) if isinstance(m, int) else m)
                cache[key] = links.repeat_interleave(reps, 0) if reps > 1 else links
            r = go(r, cache[key])
            total = r.sum(1)
            out.append(torch.stack([total, total ** 2 - (r ** 2).sum(1)], 1) if cross else total)
        return torch.stack(out, 1)

    def live(world, learn, policy=None):
        """One world step: propagate, learn the links from the new frame, gate by the frame, estimate; with a
        policy, it sets the world's next mode from the gated activity first."""
        nonlocal a, S, F, B, gain, err
        prev = last.get("mode")
        x = world.frame()
        if learn and noise:
            x = x + world.sigma[:, None, None] * torch.randn_like(x)
        x = x.clamp(0, 1)
        links = links_for(prev)
        arrived = go(a, links)
        ahead = back(x)
        if fast:
            F = (1 - args.fade) * F + args.fast_rate * a[:, :, None] * ahead[:, None]
            F = F * (args.budget / F.sum(2, keepdim=True).clamp(min=args.budget))
        if slow and learn and args.signal != "none" and prev is not None:  # the body map
            plain = torch.stack([links_for(torch.full((R,), m, device=dev)) for m in range(args.modes)]).mean(0)
            blind = (x - go(a, plain).sum(1)) ** 2
            seen = (x - arrived.sum(1)) ** 2
            if args.source:  # credit each pixel's errors to the cells whose activity arrived there, by share
                out = torch.einsum("rdyx,rdeyx->reyx", a, links)
                share = out / back(arrived.sum(1)).clamp(min=1e-9)
                blind, seen = (share * back(blind)).sum(1), (share * back(seen)).sum(1)
            gain = gain + args.body_rate * ((blind - seen).view(G, W, n, n).mean(1) - gain)
            err = err + args.body_rate * (blind.view(G, W, n, n).mean(1) - err)
        if slow and learn:
            error = back(x - arrived.sum(1))
            norm = (a ** 2).sum(1, keepdim=True)[:, :, None] + 1
            grads = (a[:, :, None] * error[:, None] / norm).view(G, W, C, 9, n, n)
            if args.signal != "select":
                S = (S + args.slow_rate * grads.mean(1)).clamp(min=0)
            if args.signal != "none" and prev is not None:
                hot = torch.nn.functional.one_hot(prev, args.modes).float().view(G, W, -1)
                share = hot / hot.sum(1, keepdim=True).clamp(min=1)
                B = B + args.slow_rate * torch.einsum("gwm,gwcexy->gmcexy", share, grads)
        a = x[:, None] * (arrived + args.inject / C)
        if args.unit:
            a = a / a.sum(1, keepdim=True).clamp(min=1e-9) * x[:, None]
        a = a + (1 - x[:, None]) * args.echo * arrived  # where the frame is dark, an echo carries on

        if policy:
            world.mode = policy(a, rollout)

        # Estimates: roll the medium forward without frames, holding the current mode
        last["mode"] = mode = getattr(world, "mode", None)
        best = rollout(a, mode, max(hs)).cummax(1).values
        return best[:, [h - 1 for h in hs]]

    torch.manual_seed(args.seed)
    world = WORLDS[args.world](R, n, seed=args.seed, device=dev)
    for _ in range(args.steps):
        snap(world, args)
        live(world, True)
        world.step()

    if slow:
        m = S.mean((0, 3, 4)).view(-1, 9, 9).mean(0)  # (last move, next move)
        print(f"  slow links: straight-on {m.diagonal().mean():.3f}, others {(m.sum() - m.trace()) / 72:.3f}", flush=True)
    if args.world == "paddle":
        return play(args, live, lambda: (a.zero_(), F.zero_(), last.clear()), links_for, body, R)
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


def play(args, live, clear, links_for, body, R):
    """Paddle: the catch rate per policy on fresh clean balls, slow links frozen (mean over seeds).
        plan: each lit cell's activity is own (the paddle) by how much its forecast --own steps ahead differs
              between modes (1: the modes send it to disjoint places); the rest is the world. Plans: a mode for
              j = 1, 2, 4, ... steps, then mode 0 (stay), over --reach steps; the plan whose own forecast (normalized each
              step) lies most under the world's forecast gives the next mode
        value-lin, -coin, -sq, -known: plans scored by a value of their forecast learned from reward (see valued)
        weigh: the same layer fed the plans' values (scaled to the best) instead of the estimates
        learned: a linear layer from the cells' estimates to mode logits, learned by REINFORCE from the catch
              (+1) or miss (-1), with a fading eligibility trace; trained --learn-steps, then tested greedy
        body (plan with own = the learned body map: per cell, how much knowing the mode cut the one-step
              prediction error, a running average over training; with --source, credited to the cells the
              activity came from), known (plan told that the bottom row is own), random, stay, chase (moves toward the ball's column, from
              the world's truth): references"""
    G, W, M, dev, hs, n = args.seeds, args.worlds, args.modes, args.device, args.horizons, args.size
    K = args.reach
    spans = [2 ** i for i in range(K.bit_length()) if 2 ** i <= K]
    plans = [[0] * K] + [[m] * j + [0] * (K - j) for m in range(1, M) for j in spans]
    first = torch.tensor([p[0] for p in plans], device=dev)

    def split(a, rollout):
        """Each cell's share of own activity, from the spread of its lone forecast across modes (R, 1, H, W)."""
        mass = a.sum(1).flatten(1)
        L = int((mass > 0).sum(1).max())
        hot = torch.nn.functional.one_hot(mass.topk(L, 1).indices, n * n).float().view(R, L, 1, n, n)
        src = (a[:, None] * hot).flatten(0, 1)  # each lit cell's activity alone (R * L, C, H, W)
        ends = torch.stack([rollout(src, m, args.own)[:, -1] for m in range(M)])
        spread = (ends - ends.mean(0)).abs().sum((0, 2, 3)) / ends.mean(0).sum((1, 2)).clamp(min=1e-9)
        share = (spread / (2 * (M - 1))).clamp(max=1).view(R, L, 1, 1, 1)
        if args.crisp:
            share = (share >= args.crisp).float()
        return (hot * share).sum(1)

    def values(a, rollout, known=False):
        """Each plan's value (R, plans): how much of the own forecast lies under the world's. Own: the lone
        rollout split, the learned body map (known "body"), or the bottom row (known True)."""
        if known == "body":
            own = body() if not args.crisp else (body() >= args.crisp).float()
        elif known:
            own = torch.zeros(R, 1, n, n, device=dev).index_fill_(2, torch.tensor([n - 1], device=dev), 1.0)
        else:
            own = split(a, rollout)
        world, out = rollout(a * (1 - own), 0, K), []
        for p in plans:
            mine = rollout(a * own, p, K)
            if args.world_plan:  # the world part follows the plan too, so leaked own activity moves along
                world = rollout(a * (1 - own), p, K)
            out.append((mine / mine.sum((2, 3), keepdim=True).clamp(min=1e-9) * world).sum((1, 2, 3)))
        return torch.stack(out, 1)

    def plan(env, known=False):
        return lambda a, rollout: first[values(a, rollout, known).argmax(1)]

    def estimates(env, a, rollout):
        """The cells' estimates under the held mode, flattened (R, horizons * H * W)."""
        return rollout(a, env.mode, max(hs)).cummax(1).values[:, [h - 1 for h in hs]].flatten(1)

    def weights(env, a, rollout):
        """The plans' values, scaled to the world's best (R, plans)."""
        v = values(a, rollout)
        return v / v.amax(1, keepdim=True).clamp(min=1e-9)

    D = {"learned": len(hs) * n * n + 1, "weigh": len(plans) + 1}

    def learned(sample, feats):
        def policy(env):
            def act(a, rollout):
                nonlocal trace
                f = torch.cat([feats(env, a, rollout), torch.ones(R, 1, device=dev)], 1)
                p = torch.softmax(torch.einsum("rd,rdm->rm", f, out_w.repeat_interleave(W, 0)), 1)
                if not sample:
                    return p.argmax(1)
                mode = torch.multinomial(p, 1)[:, 0]
                hot = torch.nn.functional.one_hot(mode, M).float()
                trace = args.trace * trace + f[:, :, None] * (hot - p)[:, None]
                return mode
            return act
        return policy

    def reward(env):
        """At each landing: move the layer along the trace by the reward above the seed's baseline."""
        nonlocal trace, out_w, base
        r = torch.where(env.caught, 1.0, -1.0) * env.landed
        gain = (r.view(G, W) - base[:, None]) * env.landed.view(G, W)
        out_w = out_w + args.policy_rate * torch.einsum("gw,gwdm->gdm", gain, trace.view(G, W, -1, M)) / W
        hits = env.landed.view(G, W).float()
        base = base + 0.01 * (r.view(G, W) - base[:, None]).mul(hits).sum(1) / hits.sum(1).clamp(min=1)
        trace = trace * ~env.landed[:, None, None]

    def inputs(a, rollout, p, kind):
        """A plan's value inputs per cell, mean over its steps: lin, the forecast total; coin, also its cross
        term; sq, also its square; known, the bottom row's forecast times the rest's (reference)."""
        if kind == "known":
            own = torch.zeros(R, 1, n, n, device=dev).index_fill_(2, torch.tensor([n - 1], device=dev), 1.0)
            return (rollout(a * own, p, K) * rollout(a * (1 - own), p, K)).mean(1).flatten(1)
        x = rollout(a, p, K, cross=True)
        t, c = x[:, :, 0], x[:, :, 1]
        parts = dict(lin=[t], coin=[t, c], sq=[t, t * t])[kind]
        return torch.cat([q.mean(1).flatten(1) for q in parts], 1)

    def valued(sample, kind):
        """Value policy: plans scored by a learned value of their inputs (one weight per cell and input, plus a
        constant); the value learns by TD(lambda) from catch (+1) and miss (-1); while learning, a random mode
        a share --explore of steps."""
        one = [0] + [plans.index([m] + [0] * (K - 1)) for m in range(1, M)]  # each mode for 1 step, then stay

        def policy(env):
            def act(a, rollout):
                nonlocal value, trace
                phi = torch.stack([inputs(a, rollout, p, kind) for p in plans], 1)
                phi = torch.cat([phi, torch.ones(R, len(plans), 1, device=dev)], 2)  # a constant input
                scores = torch.einsum("rpd,rd->rp", phi, value.repeat_interleave(W, 0))
                pick = scores.argmax(1)
                if not sample:
                    return first[pick]
                rand = torch.randint(M, (R,), device=dev)
                pick = torch.where(torch.rand(R, device=dev) < args.explore, torch.tensor(one, device=dev)[rand], pick)
                now = phi[torch.arange(R, device=dev), pick]
                v_now = (now * value.repeat_interleave(W, 0)).sum(1)
                if "phi" in memo:  # TD step for the previous choice
                    delta = memo["r"] + args.gamma * v_now * ~memo["end"] - memo["v"]
                    norm = (trace ** 2).sum(1) + 1
                    step = (delta / norm)[:, None] * trace
                    value = value + args.policy_rate * step.view(G, W, -1).mean(1)
                    trace = trace * ~memo["end"][:, None]
                trace = args.gamma * args.trace * trace + now
                memo.update(phi=now, v=v_now)
                return first[pick]
            return act
        return policy

    def landing(env):
        memo.update(r=torch.where(env.caught, 1.0, -1.0) * env.landed, end=env.landed.clone())

    def chase(env):
        def act(a, rollout):
            col = env.pos[:, 0, 0].floor().long()
            return torch.where(env.paddle > col, 1, torch.where(env.paddle < col, 2, 0))
        return act

    def episode(policy, steps, seed, update=None):
        env = Paddle(R, n, seed=seed, auto=False, device=dev)
        clear()
        act, caught, landed = policy(env), torch.zeros(G, device=dev), torch.zeros(G, device=dev)
        for _ in range(steps):
            live(env, False, act)
            env.step()
            if update:
                update(env)
            caught, landed = caught + env.caught.view(G, W).sum(1), landed + env.landed.view(G, W).sum(1)
        return (caught / landed.clamp(min=1)).mean().item()

    feats = dict(learned=estimates, weigh=weights)
    own = body()[::W, 0].mean(0)
    print("  body map by row:", " ".join(f"{v:.2f}" for v in own.mean(1).tolist()), flush=True)
    print("  bottom row:", " ".join(f"{v:.2f}" for v in own[-1].tolist()), "row 14:", " ".join(f"{v:.2f}" for v in own[-2].tolist()), flush=True)
    policies = dict(plan=plan, known=lambda env: plan(env, True), body=lambda env: plan(env, "body"), random=lambda env: lambda a, r: torch.randint(M, (R,), device=dev),
        stay=lambda env: lambda a, r: torch.zeros(R, dtype=torch.long, device=dev), chase=chase)
    out = {}
    for name in args.policies:
        if name.startswith("value"):
            kind = name.split("-")[1]
            size = (1 if kind in ("lin", "known") else 2) * n * n + 1
            value, trace, memo = torch.zeros(G, size, device=dev), torch.zeros(R, size, device=dev), {}
            episode(valued(True, kind), args.learn_steps, args.seed + 2000, landing)
            out[name] = episode(valued(False, kind), args.play, args.seed + 1000)
        elif name in feats:
            out_w = torch.zeros(G, D[name], M, device=dev)
            trace, base = torch.zeros(R, D[name], M, device=dev), torch.zeros(G, device=dev)
            episode(learned(True, feats[name]), args.learn_steps, args.seed + 2000, reward)
            out[name] = episode(learned(False, feats[name]), args.play, args.seed + 1000)
        else:
            out[name] = episode(policies[name], args.play, args.seed + 1000)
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
    parser.add_argument("--squash", choices=["none", "tanh", "coin"], default="none",
        help="nonlinearity on each cell's arriving total")
    parser.add_argument("--echo", type=float, default=0.0, help="share of arriving activity kept where dark")
    parser.add_argument("--snap", action="store_true", help="balls move along the 8 grid directions only")
    parser.add_argument("--unit", action="store_true", help="each lit cell holds activity 1 in all")
    parser.add_argument("--policies", nargs="+", default=["plan", "weigh", "learned", "random", "stay", "chase"])
    parser.add_argument("--reach", type=int, default=16, help="paddle: rollout steps of the plan")
    parser.add_argument("--crisp", type=float, nargs="?", const=0.5, default=0.0,
        help="paddle: a cell is own when its share >= this (bare flag: 0.5; 0: soft shares)")
    parser.add_argument("--source", action="store_true",
        help="paddle: credit the body map to the cells activity came from, not the pixels it reached")
    parser.add_argument("--world-plan", action="store_true", help="paddle: roll the world part out under each plan")
    parser.add_argument("--body-rate", type=float, default=0.01, help="paddle: the body map's averaging rate")
    parser.add_argument("--own", type=int, default=4, help="paddle: forecast steps that tell own activity")
    parser.add_argument("--play", type=int, default=200, help="paddle: test steps per policy")
    parser.add_argument("--learn-steps", type=int, default=1000, help="paddle: steps to learn the layer")
    parser.add_argument("--policy-rate", type=float, default=0.05, help="paddle: the layer's learning rate")
    parser.add_argument("--gamma", type=float, default=0.95, help="paddle: value discount per step")
    parser.add_argument("--explore", type=float, default=0.2, help="paddle: share of random modes while learning")
    parser.add_argument("--trace", type=float, default=0.9, help="paddle: eligibility trace kept per step")
    parser.add_argument("--noise", type=int, nargs="+", default=[0, 1], help="training noise levels to run")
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
    for noise in args.noise:
        for name in args.variants:
            start = time.time()
            record = f"{args.name}-{name}" if args.record and noise else None
            out = run(args, noise=noise, record=record, **VARIANTS[name])
            results.append(dict(variant=name, noise=noise, scores=out))
            cells = "  ".join(f"{k} {v:.2f}" for k, v in out.items()) if args.world == "paddle" else \
                "  ".join(f"h{h} {s['near_auc']:.2f} {s['contrast']:+.2f}"
                + (f" hid {s['hidden_auc']:.2f}" if "hidden_auc" in s else "") for h, s in out.items())
            print(f"{name:8s} noise {noise}: {cells}   ({time.time() - start:.0f}s)", flush=True)
    path = ROOT / "results" / "grid" / f"{args.name}.json"
    path.write_text(json.dumps(dict(args=vars(args), runs=results), indent=1))


if __name__ == "__main__":
    main()
