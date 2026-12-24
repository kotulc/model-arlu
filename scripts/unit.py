"""One unit for moving scenes and puzzles. Every node reads its neighborhood through fixed looks (one per number that
describes a link) and one learned look, by content. From that and its memory it decides, each round, where its value goes
and what it turns into, and what to make itself: its own answer mixed with what the match suggests.
One local error, per node and round: truth * log(forecast) - forecast. No error passes between nodes, rounds or steps."""
import argparse
import json
import time

import torch
from torch.nn.functional import pad, relu

import flow as fl
from scenes import MODES, test


class Step(torch.autograd.Function):
    """x (G, M, C) @ w (G, C, D). Its lesson: each example's step divided by the size of its input, each input's by its
    use ** even * mean use ** (1 - even): 1 lets rare inputs learn as fast as common ones, 0 treats all inputs alike."""
    even = 0.5

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return x @ w

    @staticmethod
    def backward(ctx, d):
        x, w = ctx.saved_tensors
        size = x.pow(2).sum(2, keepdim=True) + 1
        use = (x.pow(2) / size).sum(1)[:, :, None]
        use = use ** Step.even * use.mean(1, keepdim=True) ** (1 - Step.even)
        return d @ w.transpose(1, 2), x.transpose(1, 2) @ (d / size) / (use + 1)


class Unit:
    """The unit on graph g, for G seed groups: frames (R, Z, N) or (R, Z, n, n)."""

    def __init__(self, args, g):
        self.args, self.g, self.G, self.Z, self.n, self.top = args, g, args.seeds, args.colors, None, None
        Z, B = self.Z, g.score.shape[1]
        self.B, H = B, 3 + Z
        self.D = Z * (2 + args.copies)  # what the match compares: value, last forecast, copies
        C = B * (2 * Z * args.slots + Z * (args.copies + 1) + H) + 2 * B + 1 + (self.D if args.match else 0)
        gen = torch.Generator(args.device).manual_seed(args.seed + g.N)
        draw = lambda *s: torch.randn(self.G, *s, generator=gen, device=args.device)
        self.F = draw(C, args.mix) / C ** 0.5
        self.W = torch.zeros(self.G, C + args.mix, B + Z * Z, device=args.device)
        odds = lambda k: torch.log(torch.tensor(max(k - 1.0, 1.0))).item()
        self.W[:, C - 1, :B] = odds(len(g.src) / g.N) * torch.linalg.pinv(g.score, rtol=1e-4) @ g.own
        self.W[:, C - 1, B:B + Z * Z:Z + 1] = odds(Z)
        self.maps = [self.F, self.W]
        if args.make:  # amount made, own colors, how much to trust the match
            self.O = torch.zeros(self.G, C + args.mix, 2 + Z, device=args.device)
            self.O[:, C - 1, 0] = -args.shy
            self.maps.append(self.O)
        if args.match:
            self.look, self.take = 0.01 * draw(self.D, self.D), 0.01 * draw(self.D, Z)
            self.maps += [self.look, self.take]
        for w in self.maps:
            w.requires_grad_()

    def use(self, s, w):
        """s w per seed group: (R, C, N) x (G, C, D) -> (R, D, N)."""
        R, C, N = s.shape
        return Step.apply(s.transpose(1, 2).reshape(self.G, -1, C), w).view(R, N, -1).transpose(1, 2)

    def flat(self, x):
        if x.dim() == 4:
            self.n, x = x.shape[-1], x.flatten(2)
        return x

    def start(self, x):
        x = self.flat(x)
        blank = lambda *s: x.new_zeros(len(x), *s, self.g.N)
        return blank(2 * self.Z * self.args.slots), x, blank(2 * self.B), x, blank(self.args.copies, self.Z), x

    def see(self, mem, x):
        (past, said, carry, last, copies, _), x = mem, self.flat(x)
        change = torch.cat([relu(x - last), relu(last - x)], 1)
        if self.args.copies:
            source = torch.cat([last[:, None], copies[:, :-1]], 1)
            copies = torch.where(source.amax(2, keepdim=True) > 0, source, copies)
        return torch.cat([past[:, 2 * self.Z:], change], 1), x, carry, x, copies, said

    def step(self, mem, mode=None):
        """Forecast the next frame; the tape holds every round's forecast."""
        g, args, Z, B, (past, x, carry, last, copies, said) = self.g, self.args, self.Z, self.B, mem
        R, act = len(x), g.over(past.amax(1)[:, g.dst]) > 0
        base = [g.moments(past)] + ([g.moments(copies.flatten(1, 2))] if args.copies else []) + [g.moments(said), carry]
        found = None
        if args.match:  # one linked node, by all that both hold
            holds = torch.cat([x, said, copies.flatten(1, 2)], 1)
            mine = self.use(holds, self.look)
            score = (mine[:, :, g.src] * holds[:, :, g.dst]).sum(1)
            share, _ = g.softmax(score)
            read = g.over(share.detach()[:, None] * holds[:, :, g.dst])
            base.append(read)
            idea = self.use(holds, self.take).softmax(1)
            found = g.over(share[:, None] * idea[:, :, g.dst])
        base, heard, tape = torch.cat(base, 1), x.new_zeros(R, 3 + Z, g.N), []
        for _ in range(args.rounds + 1):
            s = torch.cat([base, g.moments(heard), torch.ones_like(x[:, :1])], 1)
            e = torch.cat([s, relu(self.use(s, self.F))], 1)
            a = self.use(e, self.W)
            P, _ = g.softmax((a[:, :B, g.src] * g.score.T).sum(1))
            Q = a[:, B:].view(R, Z, Z, g.N).softmax(2)
            P = torch.where(act[:, g.src], P, g.own)
            Q = torch.where(act[:, None, None], Q, torch.eye(Z, device=x.device)[None, :, :, None])
            out = g.into((x[:, :, None] * Q).sum(1)[:, :, g.src] * P[:, None])
            if args.make:
                o = self.use(e, self.O)
                own, trust = o[:, 2:].softmax(1), o[:, 1:2].sigmoid()
                out = out + o[:, :1].sigmoid() * (own if found is None else trust * found + (1 - trust) * own)
            heard = self.intent(P, Q, x).detach()
            tape.append(out)
        P, Q, out = P.detach(), Q.detach(), out.detach()
        flow = (x[:, :, None] * Q).sum((1, 2))[:, g.src] * P
        shape = g.over(P[:, None] * g.score.T[None])[:, :, g.src]
        carry = torch.cat([g.into(flow[:, None] * shape), g.into(flow[:, None] * g.score.T[None])], 1)
        carry = carry / (out.sum(1, keepdim=True) + 1e-3)
        return (out.view(R, Z, self.n, self.n) if self.n else out), (past, out, carry, last, copies, said), tape

    def intent(self, P, Q, x):
        g = self.g
        where = torch.stack([g.over(P * g.rel[:, 0]), g.over(P * g.rel[:, 1]), g.over(P * g.own)], 1)
        return torch.cat([where, (x[:, :, None] * Q).sum(1) / (x.sum(1, keepdim=True) + 1e-3)], 1)

    def learn(self, tape, value, true):
        true = self.flat(true)
        known = ~true.isnan()
        good = sum(((true.nan_to_num(0.0) * (out + 1e-2).log() - out) * known).sum() for out in tape) / len(tape)
        steps = torch.autograd.grad(good, self.maps, allow_unused=True)
        with torch.no_grad():
            for w, d in zip(self.maps, steps):
                if d is not None:
                    w += self.args.rate * d

    def grown(self):
        return {}


def parser():
    p = fl.parser()
    p.set_defaults(levels=1, copies=0, grow=0)
    p.add_argument("--make", type=int, default=0)
    p.add_argument("--match", type=int, default=0)
    p.add_argument("--even", type=float, default=0.5, help="how far each input's step is divided by its own use (0 to 1)")
    p.add_argument("--shy", type=float, default=5.0, help="how little a node makes at first (log odds)")
    return p


def main():
    args = parser().parse_args()
    Step.even, start = args.even, time.time()
    net = Unit(args, fl.grid(args.size, args.device))
    fl.train(net, args)
    took = time.time() - start
    with torch.no_grad():
        out = test(net, args).mean(1)
    print(json.dumps(dict({f"k{k}": round(out[k - 1].item(), 3) for k in (1, 4, 8)}, train=round(took))), flush=True)


if __name__ == "__main__":
    main()
