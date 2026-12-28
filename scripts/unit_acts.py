"""The unit acts by the rule of core.py: traces, and steps that rare inputs share more of. One node per action; it sees the frame, now and
fading away, in channels of its own. Colors: rest, good, bad, news. Usage: python unit_acts.py [--in swap cue ...] [--seeds LIVES] [--steps N]"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch

import unit
from worlds import ACTIONS, INPUTS, World

FADES = torch.tensor([0.5, 0.8])


def run(job):
    args, name = job
    torch.set_num_threads(1)
    gen, start, G, A = torch.Generator().manual_seed(args.seed), time.time(), args.seeds, ACTIONS
    world, I = World(name, G, gen), torch.arange(G)
    C = INPUTS * (1 + len(FADES))
    net = unit.Unit(args, unit.Links(torch.zeros(1, A, A)), C * A, 4)
    ink = torch.tensor([1.0, 0, 0, 0])[None, :, None].expand(G, 4, A)
    past, most, usual = torch.zeros(G, len(FADES), INPUTS), torch.full((G,), 1e-6), torch.zeros(G, A, 1 + C)
    whim, move, got = torch.zeros(G, dtype=torch.bool), torch.zeros(G, dtype=torch.long), torch.zeros(4, G)
    mem = old = None
    for t in range(args.steps):
        frame = ((world.see() if t == 0 else new) + 1).div(2).clamp(0, 1)
        past = FADES[None, :, None] * past + (1 - FADES[None, :, None]) * frame[:, None]
        x = torch.cat([frame, past.flatten(1)], 1)
        shown = torch.einsum("gc,ab->gacb", x, torch.eye(A)).flatten(1, 2)
        mem = net.start(0 * shown, ink) if mem is None else mem
        with torch.enable_grad():
            out, mem, _ = net.step(net.see(mem, shown, ink)[:-1] + (ink,))
        p = out.detach().transpose(1, 2)  # (G, A, colors)
        worth = p[..., 1] - p[..., 2] + args.curious * p[..., 3]
        best = (worth + 1e-5 * torch.rand(worth.shape, generator=gen)).argmax(1)
        begin = ~whim & (torch.rand(G, generator=gen) < args.whim * 0.3)
        move = torch.where(begin, torch.randint(0, A, (G,), generator=gen), move)
        act = torch.where(whim | begin, move, best)
        whim = (whim | begin) & (torch.rand(G, generator=gen) < 0.7)
        if old is not None:
            then, (said, phi, did) = p[I, best], old
            good = torch.stack([r.clamp(min=0), (-r).clamp(min=0)], 1)
            most = torch.maximum(most * (1 - 1e-4), good.sum(1) / (1 - args.gamma) ** 0.5)
            now = good / most[:, None]
            miss = (now + args.gamma * then[:, 1:3] - said[:, 1:3]).abs().sum(1)
            more = miss - (usual[I, did] * phi).sum(1)
            usual[I, did] += 0.1 * (more / (1 + phi.pow(2).sum(1)))[:, None] * phi
            true = torch.cat([now, more.clamp(min=0)[:, None] * (1 - args.gamma)], 1) + args.gamma * then[:, 1:]
            true = true / true.sum(1, keepdim=True).clamp(min=1)
            net.top.credit(torch.cat([1 - true.sum(1, keepdim=True), true], 1) - said)
        net.top.mark(act, args.gamma * args.lam * (act == best))
        old = p[I, act], torch.cat([torch.ones(G, 1), x], 1), act
        new, r = world.step(act)
        got[4 * t // args.steps] += r
    return dict(world=name, seconds=round(time.time() - start), score=(got / (args.steps // 4) / world.best).tolist())


def main():
    p = unit.parser()
    p.set_defaults(seeds=8, steps=10000, device="cpu", grow=0, copies=0, tally=0, rounds=1, slots=1, pace=0, floor=1e-4)
    for k, v in dict(stride=1.0, gamma=0.9, lam=0.8, whim=0.05, curious=1.0).items():
        p.add_argument("--" + k, type=float, default=v)
    p.add_argument("--in", dest="names", nargs="*", default=["walk", "trap", "cue", "swap"])
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--save", default="")
    args, rows = p.parse_args(), []
    with ProcessPoolExecutor(args.jobs) as ex:
        for row in ex.map(run, [(args, w) for w in args.names]):
            rows.append(row)
            print(f"{row['world']:7}", " ".join(f"{sum(q) / len(q):5.2f}" for q in row["score"]), f"  worst {min(row['score'][3]):5.2f}  {row['seconds']}s", flush=True)
    print("mean", round(sum(sum(r["score"][3]) / len(r["score"][3]) for r in rows) / len(rows), 3))
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(command=" ".join(sys.argv), rows=rows), f)


if __name__ == "__main__":
    main()
