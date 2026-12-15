"""Many populations of arlu/circuit.py at once on frames, as one torch batch: for the GPU.

The same circuits and rules: only answering and learning are written again here, as convolutions,
and scripts/parity.py checks that both versions agree. Circuits are drawn, renewed, and replaced by
the populations themselves. Not here: kept copies and shared answers.

Maps are (circuits, channels, H, W); a convolution with a group per circuit is every cell's sum.
"""
import numpy as np
import torch
from torch.nn.functional import conv2d, max_pool2d, pad

from arlu.circuit import (FAINT, FAR, GOOD, PASSES, PAST, QUICK, R, RENEW, SELECT, SIZE, SLOW,
    JUMP, TOL, TRUST, USE)


ROW = ("w", "b", "mask", "ear", "delay", "born", "use", "split", "after", "quick", "slow", "tol",
    "eta")  # per circuit: what a population may change when it renews or replaces one


class Grids:
    """Populations of one shape, stepped together; every run has its own frames and actions."""

    def __init__(self, populations, device="cuda"):
        self.runs, self.device, p = populations, device, populations[0]
        if p.share or p.room:
            raise ValueError("kept copies and shared answers run only in arlu/circuit.py")
        self.shape, self.Q, self.M, self.C, self.wrap = p.shape, p.Q, p.M, p.own, p.wrap
        self.B, self.N, self.time = len(populations), len(populations) * p.M, 0
        self.side = round(p.c.near.shape[1] ** 0.5)
        for i in range(self.B):
            self.send(i)
        self.who, self.every = self.put(p.who), torch.arange(self.N, device=device)
        self.run = torch.arange(self.B, device=device).repeat_interleave(self.M)
        self.cells = torch.arange(SIZE, device=device)

        # The council: what each population's answers (one cell per question) make of their circuits
        self.trust = self.put(np.stack([q.trust for q in populations]))
        self.bias = self.put(np.stack([q.bias for q in populations]))
        self.jump, self.truth = self.put(np.stack([q.jump for q in populations])), None
        self.mine = (self.who == torch.arange(self.Q, device=device)[:, None]).float()

        # Per remembered step: what was read (with its edge), 1 + its power per cell, the outputs
        (H, W), edge = self.shape[1:], self.side - 1
        zeros = lambda *size: torch.zeros(size, device=device)
        self.read = zeros(PAST, self.N, 2 * self.C + 2 * SIZE, H + edge, W + edge)
        self.z = zeros(PAST, self.N, SIZE, H, W)
        self.power = self.z + 1
        self.last, self.did = zeros(self.B, self.C, H, W), zeros(PAST, self.B).long()

    def put(self, v):
        """An array as a tensor on the device: whole numbers, or single precision."""
        v = torch.as_tensor(v, device=self.device)
        return v.float() if v.is_floating_point() or v.dtype == torch.bool else v

    def framed(self, v, off=-1.0):
        """Maps v with the pixels past their edges: from the other side, or `off`."""
        size = [self.side // 2] * 4
        return pad(v, size, mode="circular") if self.wrap else pad(v, size, value=off)

    def sums(self, v, w):
        """Every cell's weighted sum, for framed maps v and weights w (circuits, cells, reads)."""
        n, cells = w.shape[:2]
        w = w.reshape(n * cells, -1, self.side, self.side)
        return conv2d(v.flatten(0, 1)[None], w, groups=n).reshape(n, cells, *self.shape[1:])

    def settle(self, x, last, memory, a):
        """Outputs of all circuits for channels x, the last ones, a memory, and the actions a of the
        runs; and the framed maps they read."""
        w, b = (v[self.every, a[self.run] * self.split] for v in (self.w, self.b))
        early = self.framed(torch.cat([x[self.run], last[self.run], memory], 1))
        K = w.shape[2] - SIZE * self.side ** 2
        still, z = self.sums(early, w[..., :K]) + b[..., None, None], torch.zeros_like(memory)
        for _ in range(PASSES):
            now = self.framed(z)
            z = R * torch.tanh((still + self.sums(now, w[..., K:])) / R)
        return z, torch.cat([early, now], 1)

    def step(self, x, a):
        """Answers (runs, questions, H, W) to frames x (runs, C, H, W) under actions a (runs,)."""
        x, a, h = self.put(x).float(), self.put(a).long(), self.time % PAST
        self.z[h], self.read[h] = self.settle(x, self.last, self.after, a)
        self.power[h] = 1 + self.sums(self.read[h] ** 2, self.mask)
        self.did[h], self.last, self.after = a, x, self.z[h].clone()
        self.time, self.born = self.time + 1, self.born + 1

        # How much the answer uses each cell
        size = self.heed(a).abs().sum(-1).sum(1)
        self.use += USE * (size * self.after.abs().mean((2, 3)) - self.use)
        self.said = self.council(self.after[:, 0])
        return self.said

    def council(self, z):
        """Answers (runs, questions, H, W) of cells that read the circuits' answers z."""
        z = z.reshape(self.B, self.M, *self.shape[1:])
        out = torch.einsum("bm,qm,bmhw->bqhw", self.trust, self.mine, z)
        return R * torch.tanh((out + self.bias[..., None, None]) / R)

    def heed(self, a):
        """The answer's weights on every cell (circuits, last and now, cells, patch)."""
        w = self.w[self.every, a[self.run] * self.split, 0]
        return w.reshape(self.N, -1, self.side ** 2)[:, 2 * self.C:].unflatten(1, (2, SIZE))

    def leaders(self):
        """The circuit with the least recent error (runs, questions)."""
        error = self.quick.mean(1).reshape(self.B, 1, self.M)
        return error.where(self.mine > 0, torch.inf).argmin(-1)

    def imagine(self, x, actions):
        """Answers (steps, runs, questions, H, W) if the actions (steps, runs) followed frames x,
        every answer being the next frame (one question per channel). Changes nothing."""
        out, x, last, memory = [], self.put(x).float(), self.last, self.after
        for a in self.put(actions).long():
            memory, _ = self.settle(x, last, memory, a)
            x, last = self.council(memory[:, 0]), x
            out.append(x)
        return torch.stack(out)

    def correct(self, truth):
        """Every circuit learns what the last answers should have been (runs, questions, H, W)."""
        t = self.time - 1
        a, truth = self.did[t % PAST], self.put(truth).float()
        if self.truth is not None:  # the typical jump of each question's truth, where it changes
            jump = (truth - self.truth).abs().amax((2, 3))
            self.jump += JUMP * (jump > 0) * (jump - self.jump)
        self.truth = truth
        self.learn_council(truth - self.said, TOL * self.jump)
        truth = truth[:, self.who].flatten(0, 1)
        e = truth - self.after[:, 0]
        tol = self.tol * self.jump[self.run, self.who.repeat(self.B)]
        mean, wrong = (e * e).mean((1, 2)), e.abs() >= tol[:, None, None]
        for error, rate in ((self.quick, QUICK), (self.slow, SLOW)):
            at = (self.every, a[self.run])
            error[at] += rate * (mean - error[at])
        e, heed = e * wrong, self.heed(a).flip(-1)  # seen from the cells: mirrored
        near = max_pool2d(self.framed(wrong[:, None].float(), 0.0), self.side, 1)  # exact zeros

        # Every cell corrects what it does now, then what it did `delay` steps ago
        for late in (torch.zeros_like(self.delay), self.delay):
            first, one = late is not self.delay, (late < 2)[..., None]
            use = heed[:, 1] if first else heed[:, 0]
            hear = torch.where(one & (use.abs() > FAINT), use.sign(), self.ear)
            z = self.z[(t - late) % PAST, self.every[:, None], self.cells]
            push = self.sums(self.framed(e[:, None], 0.0), hear) * near * (1 - (z / R) ** 2)
            push[:, 0] = e * first
            self.teach(push * (self.born > late)[..., None, None], t, late)
        self.after[:, 0] = torch.where(wrong, truth, self.after[:, 0])
        if self.time % RENEW == 0 or self.time % SELECT == 0:
            self.select()

    def learn_council(self, e, tol):
        """Correct the councils by their errors e, where above tol (runs, questions): normalized
        LMS, the mean over the pixels."""
        e = e * (e.abs() >= tol[..., None, None])
        z = self.after[:, 0].reshape(self.B, self.M, *self.shape[1:])
        power = 1 + torch.einsum("qm,bmhw->bqhw", self.mine, z * z)
        push = TRUST * e / power / (e != 0).sum((2, 3), keepdim=True).clamp(min=1)
        self.bias += push.sum((2, 3))
        self.trust += torch.einsum("bqhw,qm,bmhw->bm", push, self.mine, z)

    def teach(self, push, t, late):
        """Move the weights by `push` (circuits, cells, H, W) for what was read `late` steps
        (circuits, cells) before step t: normalized LMS, the mean over the pixels that learn."""
        at, rows = (t - late) % PAST, self.every[:, None]
        count = (push != 0).sum((2, 3)).clamp(min=1)
        push = push * self.eta[:, None, None, None] / self.power[at, rows, self.cells]
        push = push / count[..., None, None]

        # Push times what was read, summed over the pixels: each cell counts only at its own step
        ago = torch.arange(1, FAR + 1, device=self.device) if late.any() else late[0, :1]
        sent = push * (late == ago[:, None, None])[..., None, None]
        w = self.mask.reshape(self.N * SIZE, -1, self.side, self.side)
        step = torch.ops.aten.convolution_backward(sent.flatten(1, 2),
            self.read[(t - ago) % PAST].flatten(1, 2), w, None, [1, 1], [0, 0], [1, 1], False,
            [0, 0], self.N, [False, True, False])[1]
        sets = self.did[at, self.run[:, None]] * self.split[:, None]
        self.w[rows, sets, self.cells] += (step * w).reshape(self.N, SIZE, -1)
        self.b[rows, sets, self.cells] += push.sum((2, 3))

    def select(self):
        """Populations with a circuit that is still wrong renew and replace, by their own rules."""
        wrong = (self.quick.mean(1) > GOOD).reshape(self.B, self.M).any(1)
        for i in torch.nonzero(wrong).flatten().tolist():
            self.fetch(i).select()
            self.send(i)

    def fetch(self, i):
        """Run i as a population, up to date but for the steps it remembers."""
        p, at = self.runs[i], slice(i * self.M, (i + 1) * self.M)
        p.time, p.lead = self.time, self.leaders()[i].cpu().numpy()
        p.trust[:], p.bias[:] = self.trust[i].cpu(), self.bias[i].cpu()
        p.jump[:] = self.jump[i].cpu()
        for name in ROW:
            v = getattr(p.c, name)
            v[:] = getattr(self, name)[at].reshape(v.shape).cpu()
        return p

    def send(self, i):
        """Copy run i from its population to the device."""
        for name in ROW:
            v = self.put(getattr(self.runs[i].c, name))
            v = v.unflatten(-1, self.shape[1:]) if name == "after" else v
            if not hasattr(self, name):
                setattr(self, name, v.new_zeros(self.N, *v.shape[1:]))
            getattr(self, name)[i * self.M:(i + 1) * self.M] = v
