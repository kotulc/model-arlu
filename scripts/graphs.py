"""Flow on random graphs: discs move over a random geometric graph (nodes read the discs at their positions);
predict the next frame. The flow medium (local rules) vs a backprop message-passing net (MPNN) trained online
on the same stream. Usage: python graphs.py unit|flow|mpnn [--steps S] [--nodes N] ... ; prints overlap k1..k8."""
import json
import time

import torch

import flow as fl
import unit
from scenes import overlap


def geometric(n, nodes, radius, seed, device):
    """A random geometric graph on the square [0, n)^2: edges to nodes within radius, self loops included."""
    gen = torch.Generator().manual_seed(seed)
    pos = (torch.rand(nodes, 2, generator=gen) * n).to(device)
    src, dst = (torch.cdist(pos, pos) <= radius).nonzero(as_tuple=True)
    return fl.Graph(pos, src, dst)


class Discs:
    """R runs of discs moving at constant speed over the square, bouncing off its walls."""

    def __init__(self, R, g, n, args, seed):
        self.gen = torch.Generator(g.pos.device).manual_seed(seed)
        self.g, self.n, self.R, self.mode = g, n, R, None
        rand = lambda *s: torch.rand(*s, generator=self.gen, device=g.pos.device)
        self.p = rand(R, args.objects, 2) * (n - 6) + 3
        ang = rand(R, args.objects) * 6.2832
        speed = args.speed[0] + rand(R, args.objects) * (args.speed[1] - args.speed[0])
        self.v = torch.stack([ang.sin(), ang.cos()], -1) * speed[..., None]
        self.r = args.sides[0] / 2 + rand(R, args.objects) * (args.sides[1] - args.sides[0]) / 2

    def frame(self):
        d = torch.cdist(self.p, self.g.pos[None].expand(self.R, -1, -1))  # (R, k, N)
        return (d <= self.r[..., None]).float().amax(1, keepdim=True)  # (R, 1, N)

    def step(self):
        self.p = self.p + self.v
        out = (self.p < self.r[..., None]) | (self.p > self.n - self.r[..., None])
        self.v = torch.where(out, -self.v, self.v)
        self.p = self.p.clamp(self.r[..., None], self.n - self.r[..., None])


class Mpnn(torch.nn.Module):
    """Backprop baseline: 3 message-passing layers on [value, changes] with edge offsets, predicting the next
    frame; one Adam step per frame. Same start / see / step interface as the medium."""

    def __init__(self, g, args, layers=3, width=64):
        super().__init__()
        self.g, self.slots = g, args.slots
        self.inp = torch.nn.Linear(1 + 2 * args.slots, width)
        self.msg = torch.nn.ModuleList(torch.nn.Linear(2 * width + 2, width) for _ in range(layers))
        self.upd = torch.nn.ModuleList(torch.nn.Linear(2 * width, width) for _ in range(layers))
        self.out = torch.nn.Linear(width, 1)
        self.to(g.pos.device)
        self.opt = torch.optim.Adam(self.parameters(), lr=args.lr)

    def start(self, x):
        return x.new_zeros(x.shape[0], 2 * self.slots, x.shape[-1]), x, x

    def see(self, mem, x):
        past, _, last = mem
        change = torch.cat([(x - last).relu(), (last - x).relu()], 1)
        return torch.cat([past[:, 2:], change], 1), x, x

    def forward(self, mem):
        past, x, _ = mem
        g = self.g
        h = torch.relu(self.inp(torch.cat([x, past], 1).transpose(1, 2)))  # (R, N, W)
        deg = g.over(torch.ones_like(g.own))[:, None]
        for msg, upd in zip(self.msg, self.upd):
            e = torch.cat([h[:, g.src], h[:, g.dst], g.rel[None].expand(h.shape[0], -1, -1)], -1)
            agg = torch.zeros_like(h).index_add_(1, g.src, torch.relu(msg(e))) / deg
            h = h + torch.relu(upd(torch.cat([h, agg], -1)))
        return self.out(h).transpose(1, 2)  # (R, 1, N)

    def step(self, mem, mode=None):
        with torch.no_grad():
            out = self(mem).clamp(0, 1)
        return out, (mem[0], out, mem[2]), mem

    def learn(self, tape, value, true):
        with torch.enable_grad():
            loss = (self(tape) - true).pow(2).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()


@torch.no_grad()
def test(net, g, args, K=8):
    """Overlap after 1..K blind rollout steps, mean over windows, per seed group (K, G)."""
    world = Discs(args.seeds * args.worlds, g, args.size, args, args.seed + 1000)
    mem, log = net.start(world.frame()), []
    for _ in range(args.test):
        x = world.frame()
        mem = net.see(mem, x)
        world.step()
        log.append((x, mem))
        _, mem, _ = net.step(mem)
    hit, count = torch.zeros(2, K, args.seeds, device=g.pos.device)
    for t in range(args.slots, args.test - K, 4):
        start, mem = log[t]
        for k in range(K):
            x, mem, _ = net.step(mem)
            mem = net.see(mem, x.clamp(0, 1))
            both, moved = overlap(x.clamp(0, 1), log[t + k + 1][0], start)
            hit[k] += (both * moved).view(args.seeds, -1).sum(1)
            count[k] += moved.view(args.seeds, -1).sum(1)
    return hit / count


def parser():
    p = (unit if unit.chosen() else fl).parser()
    p.add_argument("kind", choices=["unit", "flow", "mpnn"])
    p.add_argument("--nodes", type=int, default=400)
    p.add_argument("--radius", type=float, default=1.6)
    p.add_argument("--lr", type=float, default=3e-4, help="MPNN step size")
    return p


def main():
    args = parser().parse_args()
    start = time.time()
    g = geometric(args.size, args.nodes, args.radius, args.seed, args.device)
    if args.kind == "mpnn":
        args.seeds, net = 1, Mpnn(g, args)
    else:
        net = (unit.Unit if args.kind == "unit" else fl.Medium)(args, g)
    world = Discs(args.seeds * args.worlds, g, args.size, args, args.seed)
    with torch.set_grad_enabled(args.kind == "unit"):
        fl.train(net, args, world)
    out = test(net, g, args).mean(1)
    print(json.dumps(dict(domain="graphs", kind=args.kind, k1=round(out[0].item(), 3), k4=round(out[3].item(), 3),
        k8=round(out[7].item(), 3), **(dict(grown=net.grown()) if args.kind != "mpnn" else {}), seconds=round(time.time() - start))), flush=True)


if __name__ == "__main__":
    main()
