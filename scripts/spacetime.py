"""Grid study, the space-time medium: every cell keeps a memory of its last P input slots and routes what it
reads there to its neighbors, learning to send toward the cells that receive input next step.

Input per slot: the frame x (with --frame) and its change, ON = relu(x - x_prev) and OFF = relu(x_prev - x), so static texture
drops out of the change channels; with --recur, also the cell's last estimate (depth through recurrence).
A cell's state is C channels read from its 3x3 x P space-time patch (fixed random filters + ReLU, or the raw
patch). With --control, the
world's mode joins the state: as constant channels (bias) or also gating the patch channels (filters, one
filter set per mode). All maps are shared by every cell (convolutions).
Routing (--conserve, class Flow): transport, each cell sends its frame value to its 9 moves in shares summing
to 1 (a softmax of its state), so mass is neither made nor lost; plus, with --source, a source term for what
appears or vanishes: each state channel sends ON / OFF change to the 9 neighbors (the linear routing, class
Medium, which alone is --conserve 0). Learning: the frame error, through the softmax for transport and by the
delta rule for the source. With --layers 2 (class Layers), each cell holds a background and an object layer,
each with its own transport. With --carry, the routing state (the shares) moves with the mass and joins the
state of the cell it arrives at: motion persists beyond the memory slots. With --agree, before moving, cells
run K rounds averaging their routing logits with their neighbors', weighted by a learned affinity (a shared
map of pair features), learned toward whether the two actually made the same move (grouping).
Test: clean episodes on a new texture, learning off: the one-step explained share of the change, and free
rollouts (the estimate fed back as the next input), scored by the cosine of the change since the start.
"""
import argparse
import json
import time
from collections import deque
from functools import partial

import torch
from torch.nn.functional import conv2d, max_pool2d, one_hot, relu, unfold

from grid import ROOT, auc
from arlu.balls import Bounce, Joystick
from medium import MOVES, WORLDS, snap

NEAR = [m for m in MOVES if m != (0, 0)]  # the 8 neighbors


def shift(x, dy, dx):
    """Move x's last two dims by (dy, dx), zero filled: the value at (i, j) lands at (i + dy, j + dx)."""
    n, out = x.shape[-1], torch.zeros_like(x)
    out[..., max(dy, 0):n + min(dy, 0), max(dx, 0):n + min(dx, 0)] = \
        x[..., max(-dy, 0):n + min(-dy, 0), max(-dx, 0):n + min(-dx, 0)]
    return out


class Blocks(Bounce):
    """Bounce with a fixed bar of blocked cells (the same in every run, value `shade` in the frame): a ball
    that would enter it reflects on the axis it crossed and keeps its cell for that step."""

    def __init__(self, *args, shade=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        n, self.shade = self.size, shade
        self.blocks = torch.zeros(n, n, dtype=torch.bool, device=self.device)
        self.blocks[n // 4:n - n // 4, n // 2 - 1:n // 2 + 1] = True
        self.reset(self.blocked(self.pos))  # no ball starts inside the bar

    def blocked(self, pos):
        """Whether each position (x, y) is in a block."""
        cell = pos.floor().long().clamp(0, self.size - 1)
        return self.blocks[cell[..., 1], cell[..., 0]]

    def frame(self):
        return torch.where(self.blocks, self.shade, super().frame())

    def step(self):
        """Bounce off the walls, then off the bar."""
        old, left = self.pos, self.left
        super().step()
        hit = self.blocked(self.pos) & (self.left < left)  # new episodes (life reset) start elsewhere
        flip_x = self.blocked(torch.stack([self.pos[..., 0], old[..., 1]], -1))
        flip_y = self.blocked(torch.stack([old[..., 0], self.pos[..., 1]], -1))
        corner = ~flip_x & ~flip_y
        sign = torch.stack([torch.where(flip_x | corner, -1.0, 1.0), torch.where(flip_y | corner, -1.0, 1.0)], -1)
        self.vel = torch.where(hit[..., None], self.vel * sign, self.vel)
        self.pos = torch.where(hit[..., None], old, self.pos)


class Shapes:
    """Rigid shapes (random 3x3 masks, center on) moving 1 px a step in one of 8 directions and bouncing off
    the walls; each lives a drawn number of steps, then a new one starts. `labels` gives each pixel's object."""

    def __init__(self, runs, size=16, objects=2, life=(30, 60), seed=0, device="cpu"):
        self.runs, self.size, self.objects, self.life, self.device = runs, size, objects, life, device
        self.gen = torch.Generator(device).manual_seed(seed)
        self.sigma = torch.zeros(runs, device=device)
        self.mask = torch.zeros(runs, objects, 3, 3, dtype=torch.bool, device=device)
        self.pos = torch.zeros(runs, objects, 2, dtype=torch.long, device=device)
        self.vel, self.left = torch.zeros_like(self.pos), torch.zeros(runs, objects, device=device)
        self.reset(torch.ones(runs, objects, dtype=torch.bool, device=device))

    def reset(self, m):
        """New shapes for the masked objects: mask, position, direction and life."""
        shape, dev, g = (self.runs, self.objects), self.device, self.gen
        mask = torch.rand(*shape, 3, 3, generator=g, device=dev) < 0.6
        mask[..., 1, 1] = True
        pos = torch.randint(0, self.size - 2, (*shape, 2), generator=g, device=dev)
        way = torch.randint(8, shape, generator=g, device=dev)
        way = torch.where(way >= 4, way + 1, way)
        vel = torch.stack([way // 3 - 1, way % 3 - 1], -1)
        left = torch.randint(*self.life, shape, generator=g, device=dev).float()
        self.mask = torch.where(m[..., None, None], mask, self.mask)
        self.pos = torch.where(m[..., None], pos, self.pos)
        self.vel = torch.where(m[..., None], vel, self.vel)
        self.left = torch.where(m, left, self.left)

    def paint(self, values):
        """(runs, n, n): each object's value at its pixels (later objects on top)."""
        n, out = self.size, torch.zeros(self.runs, self.size, self.size, device=self.device)
        run = torch.arange(self.runs, device=self.device)
        for k in range(self.objects):
            for dy in range(3):
                for dx in range(3):
                    on = self.mask[:, k, dy, dx]
                    y, x = self.pos[:, k, 0] + dy, self.pos[:, k, 1] + dx
                    out[run[on], y[on], x[on]] = values[k]
        return out

    def frame(self):
        return self.paint([1.0] * self.objects)

    def labels(self):
        """Each pixel's object (1..objects), 0 for the background."""
        return self.paint([float(k + 1) for k in range(self.objects)]).long()

    def step(self):
        """Move every shape, bouncing off the walls; shapes whose life is over start anew."""
        new = self.pos + self.vel
        out = (new < 0) | (new > self.size - 3)
        self.vel = torch.where(out, -self.vel, self.vel)
        self.pos, self.left = self.pos + self.vel, self.left - 1
        self.reset(self.left <= 0)


WORLDS = dict(WORLDS, blocks=Blocks, steer=partial(Joystick, speed=(1.0, 1.0)), shapes=Shapes)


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
    """Fixed space-time filters plus the control signal as state; a shared linear routing of ON / OFF change
    (a convolution), the source term of Flow; G seed groups of W worlds."""

    def __init__(self, args):
        G, P = args.seeds, args.past
        self.args, self.G, self.R = args, G, G * args.worlds
        self.I = 2 + args.frame + 2 * args.recur + 2 * (args.conserve and args.layers == 2)
        gen = torch.Generator(args.device).manual_seed(args.seed)
        fan = self.I * P * 9
        self.B = fan if args.filters == "raw" else args.channels  # channels read from the patch
        self.F = torch.randn(self.B, self.I * P, 3, 3, generator=gen, device=args.device) / fan ** 0.5
        M = args.modes
        self.C = self.B + dict(none=0, bias=M, filters=M + self.B * M)[args.control]
        self.C += 9 if args.conserve and args.carry else 0  # the carried routing state
        self.S = torch.zeros(G, self.C, 9, 2, device=args.device)

    def state(self, memory, mode=None):
        """Every cell's state (R, C, n, n): channels from its space-time patch, then the mode as constant
        channels (bias) and, with filters, the patch channels gated by the mode (one filter set per mode)."""
        stack = torch.cat(list(memory), 1)
        if self.args.filters == "raw":
            s = unfold(stack, 3, padding=1).view(stack.shape[0], self.B, *stack.shape[2:])
        else:
            s = relu(conv2d(stack, self.F, padding=1))
        if self.args.control != "none":
            s = self.control(s, mode)
        return self.extend(s)

    def control(self, s, mode):
        """The mode as constant channels and, with filters, gating the patch channels."""
        m = one_hot(mode, self.args.modes).float()[:, :, None, None].expand(-1, -1, *s.shape[2:])
        parts = [s, m] + ([(s[:, None] * m[:, :, None]).flatten(1, 2)] if self.args.control == "filters" else [])
        return torch.cat(parts, 1)

    def extend(self, s):
        """Extra state channels (none here)."""
        return s

    def estimate(self, s, x):
        """The next ON / OFF change of every cell (R, 2, n, n)."""
        return self.route(s)

    def see(self, x):
        """Take in the frame; returns extra memory channels (none here)."""
        return None

    def snapshot(self):
        """Hidden state a rollout must restore (none here)."""
        return None

    def restore(self, snap):
        pass

    def route(self, s):
        """Each cell's estimate of its next ON / OFF change: the sum of what its neighbors send (R, 2, n, n)."""
        s = s.view(self.G, -1, *s.shape[1:])
        out = sum(shift(torch.einsum("gwcij,gco->gwoij", s, self.S[:, :, e]), dy, dx)
            for e, (dy, dx) in enumerate(MOVES))
        return out.flatten(0, 1)

    def learn(self, s, err, x_prev, x):
        self.learn_route(s, err, self.args.rate)

    def learn_route(self, s, err, rate):
        """The delta rule per sender and direction, normalized by the receiver's input energy; the shared map
        takes the mean step over the senders that reached an active receiver."""
        G = self.G
        q = sum(shift(s.pow(2).sum(1), dy, dx) for dy, dx in MOVES) + 1
        e_n = (err / q[:, None]).view(G, -1, *err.shape[1:])
        sv = s.view(G, -1, *s.shape[1:])
        step = torch.stack([torch.einsum("gwcij,gwoij->gco", sv, shift(e_n, -dy, -dx)) for dy, dx in MOVES], 2)
        act = max_pool2d((err.abs().sum(1, keepdim=True) > 1e-3).float(), 3, 1, 1)
        self.S += rate * step / act.view(G, -1).sum(1).clamp(min=1)[:, None, None, None]


class Flow(Medium):
    """Transport + source: each cell sends its whole frame value to its 9 moves (stay included) in shares that
    sum to 1, a softmax of a shared linear map of its state (a convolution); with --source, a non-conserving
    term adds what appears or vanishes (the linear routing of Medium)."""

    def __init__(self, args):
        super().__init__(args)
        self.W = torch.zeros(self.G, self.C + 1, 9, device=args.device)
        self.W[:, -1, 4] = args.stay  # start static: most of each cell's value stays
        self.c = self.aff = None
        self.U = torch.zeros(self.G, self.C + 10, device=args.device)  # affinity from pair features
        self.U[:, -1] = args.closed  # start nearly closed: cells listen only once it helps

    def extend(self, s):
        """With --carry, the routing state that arrived with the mass (zero before the first move)."""
        if not self.args.carry:
            return s
        c = torch.zeros_like(s[:, :9]) if self.c is None else self.c
        return torch.cat([s, c], 1)

    def carried(self, mass, P):
        """The routing state (the shares) moved along with the mass, as a mass-weighted mean per cell."""
        z = P
        num = sum(shift((P[:, e] * mass)[:, None] * z, dy, dx) for e, (dy, dx) in enumerate(MOVES))
        den = self.move(mass, P)[:, None]
        return torch.where(den > 1e-3, num / den.clamp(min=1e-3), torch.zeros_like(num))

    def snapshot(self):
        return self.c

    def restore(self, snap):
        self.c = snap

    def logits(self, s, W):
        """Each cell's own routing logits (R, 9, n, n), from its state plus a constant."""
        s = torch.cat([s, torch.ones_like(s[:, :1])], 1).view(self.G, -1, self.C + 1, *s.shape[2:])
        return torch.einsum("gwcij,gce->gweij", s, W).flatten(0, 1)

    def shares(self, s, W=None):
        """Each cell's shares over its 9 moves (R, 9, n, n); with --agree, after the agreement rounds."""
        z = self.logits(s, self.W if W is None else W)
        if self.args.agree != "none" and W is None:
            self.aff = self.affinity(s, z.softmax(1))
            z = self.rounds(z, self.aff)
        return z.softmax(1)

    def pairs(self, s, P, dy, dx):
        """Pair features of each cell and its neighbor (dy, dx): products of their states and shares, 1."""
        near = lambda v: shift(v, -dy, -dx)  # the neighbor's value, brought to the cell
        return torch.cat([s * near(s), P * near(P), torch.ones_like(s[:, :1])], 1)

    def affinity(self, s, P):
        """How much each cell listens to each of its 8 neighbors (R, 8, n, n), 0..1; 0 off the grid."""
        inside = lambda dy, dx: shift(torch.ones_like(s[:, 0]), -dy, -dx)
        if self.args.agree == "fixed":
            return torch.stack([inside(dy, dx) for dy, dx in NEAR], 1)
        out = []
        for dy, dx in NEAR:
            f = self.pairs(s, P, dy, dx).view(self.G, -1, self.C + 10, *s.shape[2:])
            out.append(torch.einsum("gwcij,gc->gwij", f, self.U).flatten(0, 1).sigmoid() * inside(dy, dx))
        return torch.stack(out, 1)

    def rounds(self, z, a):
        """K agreement rounds: each cell's logits become the affinity-weighted mean of its own and its
        neighbors' current logits."""
        out = z
        for _ in range(self.args.rounds):
            near = sum(a[:, k:k + 1] * shift(out, -dy, -dx) for k, (dy, dx) in enumerate(NEAR))
            out = (z + near) / (1 + a.sum(1, keepdim=True))
        return out

    def learn_agree(self, s, x_prev, x):
        """Affinity learns from the cell's own share of the joint frame error: listen more to a neighbor whose
        logits lean the way that would have lowered my error, d err / d a = (my gradient) . (z_neighbor - z_mine)
        / (1 + my affinities), exact for one round, local (no chain through the rounds). --agree shuffled
        permutes this signal over cells (control)."""
        z = self.logits(s, self.W)
        a = self.affinity(s, z.softmax(1))
        zf = self.rounds(z, a)
        P = zf.softmax(1)
        e = x - self.move(x_prev, P)
        g = torch.stack([x_prev * shift(e, -dy, -dx) for dy, dx in MOVES], 1)
        d = P * (g - (P * g).sum(1, keepdim=True))
        step = torch.zeros_like(self.U)
        for k, (dy, dx) in enumerate(NEAR):
            ga = (d * (shift(zf, -dy, -dx) - zf)).sum(1) / (1 + a.sum(1))
            if self.args.agree == "shuffled":
                ga = ga.flatten()[torch.randperm(ga.numel(), device=ga.device)].view_as(ga)
            f = self.pairs(s, z.softmax(1), dy, dx)
            ga = ga * a[:, k] * (1 - a[:, k]) / (f.pow(2).sum(1) + 1)
            step += torch.einsum("gwcij,gwij->gc", f.view(self.G, -1, *f.shape[1:]),
                ga.view(self.G, -1, *ga.shape[1:]))
        self.U += self.args.agree_rate * step / self.args.worlds

    def move(self, x, P):
        """The frame after every cell sent its value along its shares."""
        return sum(shift(P[:, e] * x, dy, dx) for e, (dy, dx) in enumerate(MOVES))

    def next(self, s, x):
        """The next frame: what is moved, plus the source (ON - OFF of the linear routing)."""
        out = self.move(x, self.shares(s))
        if self.args.source:
            src = self.route(s)
            out = out + src[:, 0] - src[:, 1]
        return out

    def estimate(self, s, x):
        if self.args.carry:
            self.c = self.carried(x, self.shares(s))
        return change(self.next(s, x).clamp(0, 1), x)

    def learn(self, s, err, x_prev, x):
        """Both terms learn from the frame error: transport by its gradient through each sender's softmax (a
        sender sees only the errors at the neighbors it sends to; the shared map sums the senders' steps, mean
        over worlds), the source by the delta rule."""
        e = x - self.next(s, x_prev)
        self.W += self.flow_step(s, self.W, x_prev, self.move(x_prev, self.shares(s)) + e)
        if self.args.source:
            self.learn_route(s, torch.stack([e, -e], 1), self.args.source_rate)
        if self.args.agree in ("learned", "shuffled"):
            self.learn_agree(s, x_prev, x)

    def flow_step(self, s, W, mass, target):
        """The step on W from the error of moving `mass` toward `target`, through each sender's softmax."""
        P = self.shares(s, W)
        e = target - self.move(mass, P)
        g = torch.stack([mass * shift(e, -dy, -dx) for dy, dx in MOVES], 1)
        d = P * (g - (P * g).sum(1, keepdim=True))
        if self.args.agree != "none" and W is self.W:  # a cell's own logits weigh 1 / (1 + its affinities)
            d = d / (1 + self.aff.sum(1, keepdim=True))
        s1 = torch.cat([s, torch.ones_like(s[:, :1])], 1)
        d = d / (s1.pow(2).sum(1, keepdim=True) + 1)
        step = torch.einsum("gwcij,gweij->gce", s1.view(self.G, -1, *s1.shape[1:]),
            d.view(self.G, -1, *d.shape[1:]))
        return self.args.rate * step / self.args.worlds


class Layers(Flow):
    """Two layers per cell, background b and object (ownership a, value o), each moved by its own transport
    (shares from the same state); the cell shows a o + (1 - a) b. Observing a frame assigns each pixel to the
    layer that predicted it better, or to the object if neither did (something appeared); the background keeps
    its memory under the object and absorbs a static object at --absorb per step."""

    def __init__(self, args):
        super().__init__(args)
        self.Wo = self.W.clone()
        self.post = self.pred = self.prev = None
        self.free = False

    def snapshot(self):
        return self.post, self.pred, self.c

    def restore(self, snap):
        self.post, self.pred, self.c = snap

    def observe(self, x):
        """The layers after seeing x, given the prediction made for it."""
        if self.pred is None:
            return x, torch.zeros_like(x), torch.zeros_like(x)
        b, a, o = self.pred
        like = lambda v: torch.exp(-(x - v).pow(2) / (2 * self.args.sigma ** 2))
        obj = a * like(o) + self.args.appear
        own = obj / (obj + (1 - a) * like(b))
        gain = 1 - own + self.args.absorb * own  # the background learns where it shows, slowly under objects
        return b + gain * (x - b), own, x

    def predict(self, s, post):
        """Each layer moved by its own shares: (b, a, o) for the next step."""
        b, a, o = post
        Pb, Po = self.shares(s), self.shares(s, self.Wo)
        if self.args.carry:  # the object's routing state travels with the object
            self.c = self.carried(a * o, Po)
        a_next = self.move(a, Po).clamp(0, 1)
        o_next = self.move(a * o, Po) / a_next.clamp(min=1e-6)
        return self.move(b, Pb), a_next, o_next

    def see(self, x):
        """Observe x (in rollouts, take the prediction as is); the ownership's change joins the memory."""
        post = self.pred if self.free else self.observe(x)
        self.prev, self.post = self.post, post
        return change(post[1], self.prev[1] if self.prev is not None else torch.zeros_like(x))

    def estimate(self, s, x):
        self.pred = self.predict(s, self.post)
        b, a, o = self.pred
        return change((a * o + (1 - a) * b).clamp(0, 1), x)

    def learn(self, s, err, x_prev, x):
        """Each layer's transport learns from its own mass: the background b, the object a o."""
        (b0, a0, o0), (b1, a1, o1) = self.prev, self.post
        self.W += self.flow_step(s, self.W, b0, b1)
        self.Wo += self.flow_step(s, self.Wo, a0 * o0, a1 * o1)


def change(x, x_prev):
    """The ON and OFF change channels (R, 2, n, n)."""
    return torch.stack([relu(x - x_prev), relu(x_prev - x)], 1)


def slot(x, x_prev, est, args, extra=None):
    """One memory slot: the frame, its change, with --recur the estimate made for it, and the medium's extra
    channels (the layers' ownership change)."""
    parts = ([x[:, None]] if args.frame else []) + [change(x, x_prev)] + ([est] if args.recur else [])
    parts += [extra] if extra is not None else []
    return torch.cat(parts, 1)


def run(med, args, seed, learn):
    """Step through noisy (training) or clean (test) frames; returns the frames, memories and modes per step
    and the one-step explained share of the change (all cells, cells near blocks)."""
    world = WORLDS[args.world](med.R, args.size, seed=seed, device=args.device)
    tex, dev = Texture(med.R, args, seed), args.device
    x_prev = tex.frame(world)
    est = torch.zeros(med.R, 2, args.size, args.size, device=dev)
    empty = torch.zeros(med.R, med.I, args.size, args.size, device=dev)
    memory = deque([empty] * args.past, maxlen=args.past)
    xs, mems, modes, err2, y2 = [], [], [], torch.zeros(2), torch.zeros(2)
    same, diff = [], []  # affinities of neighbor pairs on the same object / across an object's edge
    blocks = getattr(world, "blocks", torch.zeros(args.size, args.size, dtype=torch.bool, device=dev))
    near = max_pool2d(blocks[None, None].float(), 5, 1, 2)[0, 0] > 0  # within 2 cells of a block
    for _ in range(args.steps if learn else args.test):
        snap(world, args)
        x, mode = tex.frame(world), getattr(world, "mode", None)
        if learn and args.noise:
            x = (x + world.sigma[:, None, None] * torch.randn_like(x)).clamp(0, 1)
        memory.append(slot(x, x_prev, est, args, med.see(x)))
        xs.append(x), mems.append((list(memory), med.snapshot())), modes.append(mode)
        s = med.state(memory, mode)
        new = med.estimate(s, x)
        if len(xs) > 1:  # the estimate made last step meets this step's change
            err = change(x, x_prev) - est
            e, y = err.pow(2).sum(1), change(x, x_prev).pow(2).sum(1)
            err2 += torch.stack([e.sum(), (e * near).sum()]).cpu()
            y2 += torch.stack([y.sum(), (y * near).sum()]).cpu()
            if learn:
                med.learn(s_prev, err, x_prev, x)
        if not learn and med.aff is not None and hasattr(world, "labels"):
            pairs(med.aff, world.labels(), same, diff)
        s_prev, est, x_prev = s, new, x
        world.step(), tex.step()
    split = None
    if same and diff:
        a, b = torch.cat(same), torch.cat(diff)
        split = auc(torch.cat([a, b]), torch.cat([torch.ones_like(a), torch.zeros_like(b)]).bool())
    return xs, mems, modes, (1 - err2 / y2.clamp(min=1e-9)).tolist() + [split]


def pairs(aff, labels, same, diff):
    """Collect affinities from object pixels to their in-grid neighbors: same object, or not."""
    for k, (dy, dx) in enumerate(NEAR):
        other = shift(labels, -dy, -dx)
        inside = shift(torch.ones_like(labels), -dy, -dx) > 0
        on = (labels > 0) & inside
        same.append(aff[:, k][on & (other == labels)].cpu())
        diff.append(aff[:, k][on & (other != labels)].cpu())


def roll(med, args, mem, x, modes):
    """Free rollout under the given modes: each estimate becomes the next input; returns the estimated frames."""
    memory, out = deque(mem[0], maxlen=args.past), []
    med.restore(mem[1])
    med.free = True
    for mode in modes:
        est = med.estimate(med.state(memory, mode), x)
        x_new = (x + est[:, 0] - est[:, 1]).clamp(0, 1)
        memory.append(slot(x_new, x, est, args, med.see(x_new)))
        out.append(x_new)
        x = x_new
    med.free = False
    return out


def rollouts(med, args, xs, mems, modes):
    """Cosine between the estimated and true change since the start, per rollout step (mean over starts)."""
    K = max(args.horizons)
    cos, count = torch.zeros(2, K), torch.zeros(K)
    cosine = lambda a, b: (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp(min=1e-9)
    for t in range(args.past, len(xs) - K, 4):
        erase = -(xs[t] >= 1).float().flatten(1)  # baseline: the ball vanishes, nothing appears
        for k, x_hat in enumerate(roll(med, args, mems[t], xs[t], modes[t:t + K])):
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
    p.add_argument("--control", choices=["none", "bias", "filters"], default="none", help="mode in the state")
    p.add_argument("--modes", type=int, default=5)
    p.add_argument("--conserve", type=int, default=1, help="conserving routing of the frame (0 / 1)")
    p.add_argument("--stay", type=float, default=6.0, help="conserving: the stay logit at the start")
    p.add_argument("--carry", type=int, default=0, help="conserving: routing state moves with the mass (0 / 1)")
    p.add_argument("--agree", choices=["none", "fixed", "learned", "shuffled"], default="none",
        help="conserving: agreement rounds on the routing logits, with affinity 1, learned, or learned from "
        "shuffled targets")
    p.add_argument("--rounds", type=int, default=2, help="agreement rounds K per step")
    p.add_argument("--agree-rate", type=float, default=10.0)
    p.add_argument("--closed", type=float, default=-3.0, help="agreement: affinity logit at the start")
    p.add_argument("--layers", type=int, choices=[1, 2], default=1, help="conserving: 2 = object + background")
    p.add_argument("--sigma", type=float, default=0.1, help="layers: how close a layer must predict a pixel")
    p.add_argument("--appear", type=float, default=0.01, help="layers: prior for a new object")
    p.add_argument("--absorb", type=float, default=0.1, help="layers: background absorbs static objects")
    p.add_argument("--source", type=int, default=0, help="conserving: add a source term (0 / 1)")
    p.add_argument("--source-rate", type=float, default=2.0)
    p.add_argument("--rate", type=float, default=5.0, help="learning rate (normalized)")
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
    med = (Layers if args.layers == 2 else Flow)(args) if args.conserve else Medium(args)
    *_, (fit, _, _) = run(med, args, args.seed, learn=True)
    xs, mems, modes, (one, near, split) = run(med, args, args.seed + 1000, learn=False)
    cos, erase = rollouts(med, args, xs, mems, modes)
    cells = "  ".join(f"k{h} {c:+.2f}/{erase[h]:+.2f}" for h, c in cos.items())
    took = time.time() - start
    near_text = f"near {near:+.2f}  " if args.world == "blocks" else ""
    near_text += f"split {split:.2f}  " if split is not None else ""
    print(f"{args.name}: train {fit:+.2f}  test {one:+.2f}  {near_text}rollout {cells}  ({took:.0f}s)")
    path = ROOT / "results" / "grid" / f"{args.name}.json"
    out = dict(args=vars(args), train=fit, test=one, near=near, split=split, rollout=cos, erase=erase)
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
