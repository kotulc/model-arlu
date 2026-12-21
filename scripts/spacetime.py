"""Grid study, the space-time medium: every cell keeps a memory of its last P input slots and routes what it
reads there to its neighbors, learning to send toward the cells that receive input next step.

Input per slot: the frame x (with --frame) and its change, ON = relu(x - x_prev) and OFF = relu(x_prev - x), so static texture
drops out of the change channels; with --recur, also the cell's last estimate (depth through recurrence).
A cell's state is C channels read from its 3x3 x P space-time patch (fixed random filters + ReLU, or the raw
patch). Routing: each state channel goes to each of the 9 neighbors (many-to-many) with weights
W[c, e, o], o = the ON / OFF estimate; a cell's estimate of its next change is the sum of what its neighbors
sent. Learning: the delta rule against the next input's change, normalized by the receiver's input energy.
Weights (--weights): shared (one map for the grid, a convolution), cell (each cell its own), or offset (shared
+ a per-cell offset that takes only what the shared map misses and decays toward 0).
Test: clean episodes on a new texture, learning off: the one-step explained share of the change, and free
rollouts (the estimate fed back as the next input), scored by the cosine of the change since the start.
"""
import argparse
import json
import time
from collections import deque

import torch
from torch.nn.functional import conv2d, max_pool2d, relu, unfold

from grid import ROOT
from medium import MOVES, WORLDS, snap


def shift(x, dy, dx):
    """Move x's last two dims by (dy, dx), zero filled: the value at (i, j) lands at (i + dy, j + dx)."""
    n, out = x.shape[-1], torch.zeros_like(x)
    out[..., max(dy, 0):n + min(dy, 0), max(dx, 0):n + min(dx, 0)] = \
        x[..., max(-dy, 0):n + min(-dy, 0), max(-dx, 0):n + min(-dx, 0)]
    return out


class Texture:
    """A static noise background per run (amplitude --texture), rolled one pixel a step with --scroll."""

    def __init__(self, runs, args, seed):
        gen = torch.Generator(args.device).manual_seed(seed)
        n, dev = args.size, args.device
        self.tex = args.texture * torch.rand(runs, n, n, generator=gen, device=dev)
        way = torch.randint(8, (runs,), generator=gen, device=dev)
        self.way = torch.where(way >= 4, way + 1, way)  # skip the stay move
        self.scroll = args.scroll

    def frame(self, world):
        """The world's ball (1) over the texture, in 0..1."""
        return torch.maximum(world.frame().clamp(0, 1), self.tex)

    def step(self):
        """Roll each run's texture one pixel its way (wrapping)."""
        if self.scroll:
            rolled = [torch.roll(self.tex, (dy, dx), (1, 2)) for dy, dx in MOVES]
            self.tex = torch.stack(rolled, 1)[torch.arange(len(self.way)), self.way]


class Medium:
    """Fixed space-time filters, learned routing W = shared + offset per cell; G seed groups of W worlds."""

    def __init__(self, args):
        G, n, P = args.seeds, args.size, args.past
        self.args, self.G, self.R = args, G, G * args.worlds
        self.I = 2 + args.frame + 2 * args.recur
        gen = torch.Generator(args.device).manual_seed(args.seed)
        fan = self.I * P * 9
        self.C = fan if args.filters == "raw" else args.channels
        self.F = torch.randn(self.C, self.I * P, 3, 3, generator=gen, device=args.device) / fan ** 0.5
        self.shared = torch.zeros(G, self.C, 9, 2, 1, 1, device=args.device)
        self.offset = torch.zeros(G, self.C, 9, 2, n, n, device=args.device)

    def state(self, memory):
        """The C state channels of every cell from its space-time patch (R, C, n, n)."""
        stack = torch.cat(list(memory), 1)
        if self.args.filters == "raw":
            return unfold(stack, 3, padding=1).view(stack.shape[0], self.C, *stack.shape[2:])
        return relu(conv2d(stack, self.F, padding=1))

    def route(self, s):
        """Each cell's estimate of its next ON / OFF change: the sum of what its neighbors send (R, 2, n, n)."""
        W, s = self.shared + self.offset, s.view(self.G, -1, *s.shape[1:])
        out = sum(shift(torch.einsum("gwcij,gcoij->gwoij", s, W[:, :, e]), dy, dx)
            for e, (dy, dx) in enumerate(MOVES))
        return out.flatten(0, 1)

    def learn(self, s, err):
        """The delta rule per cell and direction, split into the shared map and the cells' offsets."""
        a, G = self.args, self.G
        q = sum(shift(s.pow(2).sum(1), dy, dx) for dy, dx in MOVES) + 1  # receiver's input energy
        e_n = (err / q[:, None]).view(G, -1, *err.shape[1:])
        sv = s.view(G, -1, *s.shape[1:])
        step = a.rate * torch.stack([torch.einsum("gwcij,gwoij->gcoij", sv, shift(e_n, -dy, -dx))
            for dy, dx in MOVES], 2) / sv.shape[1]

        # Senders that reached an active receiver, per world: their share of the shared step
        act = (err.abs().sum(1, keepdim=True) > 1e-3).float()
        m = max_pool2d(act, 3, 1, 1).view(G, -1, *act.shape[2:]).mean(1)[:, None, None, None]
        if a.weights == "cell":
            self.offset += step
            return
        common = step.sum((-2, -1), keepdim=True) / m.sum((-2, -1), keepdim=True).clamp(min=1e-6)
        self.shared += common
        if a.weights == "offset":
            self.offset += step - m * common
            self.offset *= 1 - a.decay


def change(x, x_prev):
    """The ON and OFF change channels (R, 2, n, n)."""
    return torch.stack([relu(x - x_prev), relu(x_prev - x)], 1)


def slot(x, x_prev, est, args):
    """One memory slot: the frame, its change and, with --recur, the estimate made for it."""
    parts = ([x[:, None]] if args.frame else []) + [change(x, x_prev)] + ([est] if args.recur else [])
    return torch.cat(parts, 1)


def run(med, args, seed, learn):
    """Step through noisy (training) or clean (test) frames; returns the frames and memories per step."""
    world = WORLDS[args.world](med.R, args.size, seed=seed, device=args.device)
    tex, dev = Texture(med.R, args, seed), args.device
    x_prev = tex.frame(world)
    est = torch.zeros(med.R, 2, args.size, args.size, device=dev)
    empty = torch.zeros(med.R, med.I, args.size, args.size, device=dev)
    memory = deque([empty] * args.past, maxlen=args.past)
    xs, mems, err2, y2 = [], [], 0.0, 0.0
    for _ in range(args.steps if learn else args.test):
        snap(world, args)
        x = tex.frame(world)
        if learn and args.noise:
            x = (x + world.sigma[:, None, None] * torch.randn_like(x)).clamp(0, 1)
        memory.append(slot(x, x_prev, est, args))
        xs.append(x), mems.append(list(memory))
        s = med.state(memory)
        new = med.route(s)
        if len(xs) > 1:  # the estimate made last step meets this step's change
            err = change(x, x_prev) - est
            err2, y2 = err2 + err.pow(2).sum(), y2 + change(x, x_prev).pow(2).sum()
            if learn:
                med.learn(s_prev, err)
        s_prev, est, x_prev = s, new, x
        world.step(), tex.step()
    return xs, mems, (1 - err2 / y2).item()


def roll(med, args, memory, x, k):
    """Free rollout of k steps: each estimate becomes the next input; returns the k estimated frames."""
    memory, out = deque(memory, maxlen=args.past), []
    for _ in range(k):
        est = med.route(med.state(memory))
        x_new = (x + est[:, 0] - est[:, 1]).clamp(0, 1)
        memory.append(slot(x_new, x, est, args))
        out.append(x_new)
        x = x_new
    return out


def rollouts(med, args, xs, mems):
    """Cosine between the estimated and true change since the start, per rollout step (mean over starts)."""
    K = max(args.horizons)
    cos, count = torch.zeros(2, K), torch.zeros(K)
    cosine = lambda a, b: (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp(min=1e-9)
    for t in range(args.past, len(xs) - K, 4):
        erase = -(xs[t] >= 1).float().flatten(1)  # baseline: the ball vanishes, nothing appears
        for k, x_hat in enumerate(roll(med, args, mems[t], xs[t], K)):
            true, hat = (xs[t + k + 1] - xs[t]).flatten(1), (x_hat - xs[t]).flatten(1)
            has = true.norm(dim=1) > 0
            cos[0, k] += cosine(true, hat)[has].sum().item()
            cos[1, k] += cosine(true, erase)[has].sum().item()
            count[k] += has.sum().item()
    cos = cos / count.clamp(min=1)
    return {h: cos[0, h - 1].item() for h in args.horizons}, {h: cos[1, h - 1].item() for h in args.horizons}


def parser():
    """The command line."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--past", type=int, default=4, help="memory slots P")
    p.add_argument("--filters", choices=["random", "raw"], default="raw", help="state from the patch")
    p.add_argument("--channels", type=int, default=64, help="state channels C (random filters)")
    p.add_argument("--frame", type=int, default=0, help="the frame itself is part of the input (0 / 1)")
    p.add_argument("--recur", type=int, default=0, help="the last estimate is part of the input (0 / 1)")
    p.add_argument("--weights", choices=["shared", "cell", "offset"], default="offset")
    p.add_argument("--decay", type=float, default=0.01, help="offsets' decay toward 0 per step")
    p.add_argument("--rate", type=float, default=2.0, help="learning rate (normalized)")
    p.add_argument("--texture", type=float, default=0.5, help="background noise amplitude")
    p.add_argument("--scroll", type=int, default=0, help="the texture moves one pixel a step (0 / 1)")
    p.add_argument("--snap", action="store_true", help="balls move 1 px a step on the 8 grid lines")
    p.add_argument("--world", choices=list(WORLDS), default="straight")
    p.add_argument("--noise", type=int, default=0, help="training noise on the frames (0 / 1)")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--test", type=int, default=100)
    p.add_argument("--size", type=int, default=16)
    p.add_argument("--name", default="spacetime")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


@torch.no_grad()
def main():
    args = parser().parse_args()
    start = time.time()
    med = Medium(args)
    _, _, fit = run(med, args, args.seed, learn=True)
    xs, mems, one = run(med, args, args.seed + 1000, learn=False)
    cos, erase = rollouts(med, args, xs, mems)
    cells = "  ".join(f"k{h} {c:+.2f}/{erase[h]:+.2f}" for h, c in cos.items())
    print(f"{args.name}: train {fit:+.2f}  test {one:+.2f}  rollout {cells}  ({time.time() - start:.0f}s)",
        flush=True)
    path = ROOT / "results" / "grid" / f"{args.name}.json"
    path.write_text(json.dumps(dict(args=vars(args), train=fit, test=one, rollout=cos, erase=erase), indent=1))


if __name__ == "__main__":
    main()
