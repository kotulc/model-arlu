"""Study: two levels. Usage: python scripts/levels.py one|hear|two [routing options]

Two levels: coarse cells (2x2 pixels) run the same model on the mean-pooled frame and learn from its next
pooled frame; fine cells hear their parent's shares and have a 10th move, 'go with my parent', which carries
that share of their value by the parent's shares, 2 px. One color, no memory."""
import sys, copy, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import torch
from torch.nn.functional import avg_pool2d, pad, relu, unfold
import routing as rt
from routing import gather, send
from medium import MOVES


def gather2(v):
    """v at each cell's 9 jumps of 2 px: (R, 9 C, n, n)."""
    return unfold(v, 3, dilation=2, padding=2).view(v.shape[0], -1, *v.shape[2:])


def send2(m):
    """Like send, with moves of 2 px."""
    n, m = m.shape[-1], pad(m, (2, 2, 2, 2))
    return sum(m[..., e, 2 - 2 * dy:2 - 2 * dy + n, 2 - 2 * dx:2 - 2 * dx + n] for e, (dy, dx) in enumerate(MOVES))


pool = lambda x: avg_pool2d(x, 2)
up = lambda P: P.repeat_interleave(2, -1).repeat_interleave(2, -2)


class Fine(rt.Router):
    def __init__(self, args):
        super().__init__(args)
        self.fixed = self.C - 82
        self.C += 9 * PARENT
        g = torch.Generator(args.device).manual_seed(args.seed + 3)
        self.F = torch.randn(self.G, self.C, args.mix, generator=g, device=args.device) / self.C ** 0.5
        self.W = torch.zeros(self.G, self.C + args.mix, 10, device=args.device)
        self.W[:, self.fixed, 4] = 6.0
        self.W[:, self.fixed, 9] = 0.0 if JUMP else -60.0

    def route(self, mem, mode, Pc):
        past, x, carry, _ = mem
        R, _, n, _ = x.shape
        fixed = torch.cat([gather(past), carry, torch.ones_like(x[:, :1])], 1)
        act = (gather(past).amax(1, keepdim=True) > 0)
        stay = torch.eye(10, device=x.device)[4].view(1, 10, 1, 1)
        P, tape = torch.zeros(R, 10, n, n, device=x.device), []
        for _ in range(self.args.rounds + 1):
            s = torch.cat([fixed, gather(P[:, :9])] + ([Pc] if PARENT else []), 1)
            h = relu(self.read(s, self.F))
            P = torch.where(act, self.read(torch.cat([s, h], 1), self.W).softmax(1), stay)
            tape.append((s, h, P))
        return tape

    def forecast(self, x, P, Pc):
        return send(P[:, :9] * x) + send2(P[:, 9:] * x * Pc)

    def step(self, mem, mode, Pc):
        past, x, _, last = mem
        tape = self.route(mem, mode, Pc)
        P = tape[-1][-1]
        flow = P[:, :9] * x
        out = self.forecast(x, P, Pc)
        carry = torch.stack([send(flow * P[:, k:k + 1]) for k in range(9)], 1) / (out[:, None] + 1e-3)
        return out[:, None], (past, out[:, None], carry, last), tape

    def learn(self, tape, x, true, Pc):
        dW, dF = 0, 0
        for s, h, P in tape:
            ratio = true / (self.forecast(x, P, Pc)[:, None] + 1e-2)
            g = torch.cat([x * gather(ratio), x * (Pc * gather2(ratio)).sum(1, keepdim=True)], 1)
            d = P * (g - (P * g).sum(1, keepdim=True))
            dW = dW + self.write(torch.cat([s, h], 1), d)
            dF = dF + self.write(s, (h > 0) * self.read(d, self.W[:, self.C:].transpose(1, 2)))
        self.W += dW / len(tape)
        self.F += dF / len(tape)


class Two:
    def __init__(self, args):
        self.fine, self.coarse = Fine(args), rt.Router(args)

    def start(self, x):
        return self.fine.start(x), self.coarse.start(pool(x))

    def see(self, mem, x):
        return self.fine.see(mem[0], x), self.coarse.see(mem[1], pool(x))

    def step(self, mem, mode=None):
        cvalue = mem[1][1]
        _, cmem, ctape = self.coarse.step(mem[1], mode)
        Pc = up(ctape[-1][2][:, 0])
        out, fmem, ftape = self.fine.step(mem[0], mode, Pc)
        return out, (fmem, cmem), (ftape, ctape, Pc, cvalue)

    def learn(self, tape, x, true):
        ftape, ctape, Pc, cvalue = tape
        self.coarse.learn(ctape, cvalue, pool(true))
        self.fine.learn(ftape, x, true, Pc)


def train(net, args):
    world = rt.Scene(args.seeds * args.worlds, args, args.seed)
    x = world.frame()
    mem = net.start(x)
    for _ in range(args.steps):
        mem = net.see(mem, x)
        value = mem[0][1] if isinstance(net, Two) else mem[1]
        _, mem, tape = net.step(mem, world.mode)
        world.step()
        x = world.frame()
        net.learn(tape, value, x)


kind = sys.argv[1]
PARENT, JUMP = kind in ("hear", "two"), kind == "two"
args = rt.parser().parse_args(["--steps", "800", "--test", "60"] + sys.argv[2:])
t = time.time()
with torch.no_grad():
    net = rt.Router(args) if kind == "one" else Two(args)
    train(net, args)
    out = rt.test(net, args)
print(f"{kind:5} {' '.join(sys.argv[2:]):28}", "  ".join(f"k{k} {out[k-1].mean():.2f}" for k in (1, 2, 4, 8)), f"({time.time()-t:.0f}s)", flush=True)
