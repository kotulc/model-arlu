"""Noisy matching: does the shared match of depth.py work when nodes are known by noisy, real-valued features?
The puzzle of depth.py: a chain of nexts, then the value there. Keys are now directions in --dims dimensions. Every copy
of one, as a key or as a next, carries its own noise (--noise: its size against the signal), and a next is written in
another basis than a key, so what goes with what must be learned. Identities (--ids): fixed (the same ten in every
example) or fresh (new ones in every example: nothing to memorize). --extra: further features that mean nothing.
--fold 1: a next loses the signs of its numbers (their sizes, centered), so no linear match fits it to a key exactly.
--lift F: the match compares F random ReLU features of what a node holds as well, half of them of its key and half of its
next; --teach 1: they learn too, from the same error, inside the node.
Learning is as in depth.py: local, one match for all rounds, depths 1 and 2 shown. Near: a rule that is told how nexts are
written and takes the nearest key; it doesn't know the fixed identities, so it can be beaten there.
Usage: python noisy.py [--ids ...] [--noise 0 0.5 ...] [--dims D] [--seeds N] [--save FILE]"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from math import sqrt

import torch
from torch.nn.functional import normalize, one_hot

from depth import N, VALUES


def draw(args, world, noise, R, deep, g):
    """Features (R, N + 1, C), the last node's truth and the nearest match's answers at each depth (R, deep)."""
    D, i = args.dims, torch.arange(R)
    basis, codes = world
    ids = codes[torch.rand(R, N, generator=g).argsort(1)] if codes is not None else normalize(torch.randn(R, N, D, generator=g), dim=2)
    blur = lambda v: normalize(v + noise / sqrt(D) * torch.randn(v.shape, generator=g), dim=2)
    val, nxt = torch.randint(0, VALUES, (R, N), generator=g), torch.randint(0, N, (R, N + 1), generator=g)
    keys, nexts = blur(ids), blur(ids[i[:, None], nxt])
    write = lambda v: normalize((v @ basis).abs() - (v @ basis).abs().mean(2, keepdim=True), dim=2) if args.fold else v @ basis
    x = torch.zeros(R, N + 1, 2 * D + VALUES + args.extra)
    x[:, :N, :D], x[:, :, D:2 * D], x[:, :N, 2 * D:2 * D + VALUES] = keys, write(nexts), one_hot(val, VALUES).float()
    x[:, :, 2 * D + VALUES:] = torch.randn(R, N + 1, args.extra, generator=g) / sqrt(max(args.extra, 1))
    near = (write(nexts) @ write(keys).transpose(1, 2)).argmax(2)
    at, guess, Y, near_by = nxt[:, N], near[:, N], [], []
    for _ in range(deep):
        Y.append(val[i, at])
        near_by.append(val[i, guess])
        at, guess = nxt[i, at], near[i, guess]
    return x, torch.stack(Y, 1), torch.stack(near_by, 1)


def answers(look, take, x, rounds, lift):
    """What every node says after each round (shares); no error passes back. The match also compares features by lift."""
    said, out = x.new_zeros(*x.shape[:2], VALUES), []
    z = torch.cat([x, normalize(torch.relu(x @ lift), dim=2)], 2) if lift.shape[1] else x
    share = (z @ look @ z[:, :N].transpose(1, 2)).softmax(2)
    for _ in range(rounds):
        p = share @ (torch.cat([x, said], 2)[:, :N] @ take).softmax(2)
        out.append(p)
        said = p.detach()
    return out


def run(job):
    """Learn on fresh examples; returns the share right on 2000 others at each depth, ours and the nearest key's."""
    args, ids, noise, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(args.dims, args.dims, generator=g))[0]
    world = basis, normalize(torch.randn(N, args.dims, generator=g), dim=1) if ids == "fixed" else None
    C = 2 * args.dims + VALUES + args.extra
    lift = torch.zeros(C, args.lift)
    lift[:args.dims, ::2] = torch.randn(args.dims, (args.lift + 1) // 2, generator=g)
    lift[args.dims:2 * args.dims, 1::2] = torch.randn(args.dims, args.lift // 2, generator=g)
    lift = torch.nn.Parameter(lift, requires_grad=bool(args.teach and args.lift))
    look, take = torch.nn.Parameter(0.01 * torch.randn(C + args.lift, C + args.lift)), torch.nn.Parameter(0.01 * torch.randn(C + VALUES, VALUES))
    for t in range(args.steps):
        k = 1 + t % 2  # depths 1 and 2 in turn
        x, Y, _ = draw(args, world, noise, args.runs, k, g)
        p = answers(look, take, x, k, lift)[-1][:, N]
        (-torch.log(p.gather(1, Y[:, -1:]) + 1e-6).mean()).backward()
        with torch.no_grad():
            for v in (look, take, lift)[:3 if lift.requires_grad else 2]:
                v -= args.lr * v.grad
                v.grad = None
    with torch.no_grad():
        x, Y, near_by = draw(args, world, noise, 2000, args.deep, g)
        ours = torch.stack([p[:, N].argmax(1) for p in answers(look, take, x, args.deep, lift)], 1)
        return [[round(v, 3) for v in (a == Y).float().mean(0).tolist()] for a in (ours, near_by)]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ids", nargs="*", default=["fixed", "fresh"], choices=["fixed", "fresh"])
    p.add_argument("--noise", nargs="*", type=float, default=[0, 0.5, 1])
    p.add_argument("--dims", type=int, default=16)
    p.add_argument("--extra", type=int, default=0)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--lift", type=int, default=0)
    p.add_argument("--teach", type=int, default=0)
    p.add_argument("--deep", type=int, default=6, help="deepest question in tests")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--first", type=int, default=0, help="the first seed")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--runs", type=int, default=16, help="examples a step")
    p.add_argument("--lr", type=float, default=2.0)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--save", default="")
    args = p.parse_args()
    keys = [(i, n) for i in args.ids for n in args.noise]
    jobs = [(args, *k, args.first + s) for k in keys for s in range(args.seeds)]
    with ProcessPoolExecutor(args.jobs) as ex:
        out = list(ex.map(run, jobs))
    rows = [dict(ids=i, noise=n, seed=s, ours=a, near=b) for (_, i, n, s), (a, b) in zip(jobs, out)]
    for i, n in keys:
        for who in ("ours", "near"):
            c = [v[who] for v in rows if (v["ids"], v["noise"]) == (i, n)]
            print(f"{i} noise {n:<4} {who}" + "".join(f"{sum(v) / len(c):6.2f}" for v in zip(*c))
                + f"   depth 2 by seed: {' '.join(f'{v[1]:.2f}' for v in c)}", flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(options={k: v for k, v in vars(args).items() if k not in ("jobs", "save")}, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
