"""Space-time medium, distilled: cells that pass their value to their neighbors by learned shares.

A cell's state is the change (ON / OFF) in its 3x3 surroundings over the last --slots steps, the shares that
brought its value here (carry), the control signal, a constant, and what its neighbors intend: their shares of
the last round (all zero in the first). Two maps, shared by all cells: F turns the state into --mix features
(relu), W turns state and features into scores for the 9 moves. A softmax turns scores into shares that sum
to 1. The same goes for color: shares over the --colors channels say what a value turns into. Cells repeat
this --rounds times, hearing each other's new move shares, then every value moves and turns by its shares.
A cell that sees no change around it keeps its value: still regions neither decide nor learn.
Learning, every round, from the next frame only: each cell compares truth / forecast at the places it sent to
(the likelihood's gradient for conserved mass) and corrects its scores (W) and features (F). Nothing travels
back between cells, rounds or steps.
Score: overlap of what arrives with what truly arrives, 0..1, k steps ahead on the model's own output, in
clean, unseen scenes and windows where no object is replaced.
"""
import argparse
import base64
import json
import time

import torch
from torch.nn.functional import one_hot, pad, relu, unfold

from grid import ROOT
from medium import MOVES
from scenes import MODES, Scene


def change(x, last):
    """ON and OFF change (R, 2 Z, n, n) of the seen channels."""
    return torch.cat([relu(x - last), relu(last - x)], 1)


def gather(v):
    """v (R, C, n, n) at each cell's 9 moves: (R, 9 C, n, n), zero off the grid."""
    return unfold(v, 3, padding=1).view(v.shape[0], -1, *v.shape[2:])


def send(m):
    """m (..., 9, n, n), what each cell sends along each move: the total that arrives per cell (..., n, n)."""
    n, m = m.shape[-1], pad(m, (1, 1, 1, 1))
    return sum(m[..., e, 1 - dy:1 - dy + n, 1 - dx:1 - dx + n] for e, (dy, dx) in enumerate(MOVES))


class Router:
    """The two shared maps, for G seed groups of --worlds runs, and the rules that use and teach them.
    Z colors, in L layers (seen, and with --hidden the cells' memory): K = L Z channels."""

    def __init__(self, args):
        self.args, self.G = args, args.seeds
        self.Z, self.L = args.colors, 1 + args.hidden
        self.K = self.Z * self.L
        fixed = 18 * args.slots * self.Z + 9 * self.L + MODES * args.steer
        fixed += 9 * (self.Z + 1) * args.sight + 9 * self.Z * args.hidden
        self.C, self.out = fixed + 1 + 81 * self.L, 9 * self.L + self.K ** 2
        gen = torch.Generator(args.device).manual_seed(args.seed)
        self.F = torch.randn(self.G, self.C, args.mix, generator=gen, device=args.device) / self.C ** 0.5
        self.W = torch.zeros(self.G, self.C + args.mix, self.out, device=args.device)
        self.W[:, fixed, 4:9 * self.L:9] = 6.0  # the constant speaks for staying
        self.W[:, fixed, 9 * self.L::self.K + 1] = args.keep  # and for remaining what it is

    def start(self, x):
        """A blank memory: (past changes, value of all channels, carried shares, last frame)."""
        R, _, n, _ = x.shape
        value = torch.cat([x, x.new_zeros(R, self.K - self.Z, n, n)], 1)
        return x.new_zeros(R, 2 * self.Z * self.args.slots, n, n), value, x.new_zeros(R, 9 * self.L, n, n), x

    def see(self, mem, x):
        """Take in a frame: the newest change enters memory, the oldest leaves. The hidden channels keep what
        was last seen here while the cell was quiet."""
        past, value, carry, last = mem
        past = torch.cat([past[:, 2 * self.Z:], change(x, last)], 1)
        if self.args.hidden:
            quiet = past.amax(1, keepdim=True) < 0.05
            x = torch.cat([x, torch.where(quiet, x, value[:, self.Z:])], 1)
        return past, x, carry, x[:, :self.Z]

    def read(self, s, W):
        """s W per seed group: (R, C, n, n) x (G, C, D) -> (R, D, n, n)."""
        R, C, n, _ = s.shape
        flat = s.view(self.G, -1, C, n * n).transpose(2, 3).flatten(1, 2)
        return (flat @ W).view(self.G, R // self.G, n * n, -1).transpose(2, 3).reshape(R, -1, n, n)

    def write(self, s, d):
        """The delta rule s^T d, normalized by each cell's |s|^2 + 1. Every input's step is divided by its
        activity over the grid, so busy and rare inputs, small and large grids all learn alike."""
        size = s.pow(2).sum(1, keepdim=True) + 1
        a, b, size = (v.view(self.G, -1, v.shape[1], v.shape[-1] ** 2).transpose(2, 3).flatten(1, 2)
            for v in (s, d, size))
        use = (a.pow(2) / size).sum(1)[:, :, None]
        return self.args.rate * a.transpose(1, 2) @ (b / size) / (use + 1)

    def route(self, mem, mode=None):
        """Every round: state, features, shares over moves P (R, L, 9) and over channels Q (R, K, K)."""
        past, x, carry, _ = mem
        R, _, n, _ = x.shape
        parts = [gather(past), carry]
        if mode is not None:
            parts.append(one_hot(mode, MODES).float()[:, :, None, None].expand(-1, -1, n, n))
        if self.args.sight:
            parts.append(gather(torch.cat([x[:, :self.Z], torch.ones_like(x[:, :1])], 1)))  # and the grid's edge
        if self.args.hidden:
            parts.append(gather(x[:, self.Z:]))
        fixed = torch.cat(parts + [torch.ones_like(x[:, :1])], 1)
        P, tape = torch.zeros_like(carry), []
        # A cell that sees no change around it keeps its value: it neither decides nor learns
        act = (gather(past).amax(1, keepdim=True) > 0)[:, None]
        stay = torch.eye(9, device=x.device)[4].view(1, 1, 9, 1, 1)
        keep = torch.eye(self.K, device=x.device).view(1, self.K, self.K, 1, 1)
        for _ in range(self.args.rounds + 1):
            s = torch.cat([fixed, gather(P.reshape(R, -1, n, n))], 1)
            h = relu(self.read(s, self.F))
            where, what = self.read(torch.cat([s, h], 1), self.W).split([9 * self.L, self.K ** 2], 1)
            P = where.view(R, self.L, 9, n, n).softmax(2)
            Q = what.view(R, self.K, self.K, n, n).softmax(2)
            P, Q = torch.where(act, P, stay), torch.where(act, Q, keep)
            tape.append((s, h, P, Q))
        return tape

    def flow(self, x, P, Q):
        """What each cell sends (R, L from, K to, 9, n, n): value x moves by P and turns by Q."""
        turned = (x[:, :, None] * Q).unflatten(1, (self.L, self.Z)).sum(2)
        return turned[:, :, :, None] * P[:, :, None]

    def step(self, mem, mode=None):
        """Move and turn every value by its shares; the shares travel along (carry)."""
        past, x, _, last = mem
        tape = self.route(mem, mode)
        P, Q = tape[-1][2:]
        flow = self.flow(x, P, Q)
        out = send(flow.sum(1))
        into = flow.unflatten(2, (self.L, self.Z)).sum(3)  # (R, L from, L to, 9, n, n)
        carry = torch.stack([send((into * P[:, :, None, k:k + 1]).sum(1)) for k in range(9)], 2)
        carry = carry / (out.unflatten(1, (self.L, self.Z)).sum(2)[:, :, None] + 1e-3)
        return out, (past, torch.cat([out[:, :self.Z], x[:, self.Z:]], 1), carry.flatten(1, 2), last), tape

    def learn(self, tape, x, true):
        """Teach every round with the next frame."""
        dW, dF = 0, 0
        for s, h, P, Q in tape:
            ratio = true / (send(self.flow(x, P, Q).sum(1))[:, :self.Z] + 1e-2)  # > 1: more should have come
            ratio = torch.cat([ratio, torch.ones_like(x[:, self.Z:])], 1)  # nothing is known of the hidden
            ratio = gather(ratio).unflatten(1, (self.K, 9))
            # the worth of each move, and of each turn, to the value that takes it
            move = (x[:, :, None, None] * Q[:, :, :, None] * ratio[:, None]).sum(2)
            move = move.unflatten(1, (self.L, self.Z)).sum(2)
            turn = x[:, :, None] * (P.repeat_interleave(self.Z, 1)[:, :, None] * ratio[:, None]).sum(3)
            d = torch.cat([(S * (g - (S * g).sum(2, keepdim=True))).flatten(1, 2)
                for S, g in ((P, move), (Q, turn))], 1)
            dW = dW + self.write(torch.cat([s, h], 1), d)
            dF = dF + self.write(s, (h > 0) * self.read(d, self.W[:, self.C:].transpose(1, 2)))
        self.W += dW / len(tape)
        self.F += dF / len(tape)


def train(net, args):
    """One pass over a stream of scenes, each frame used once."""
    world = Scene(args.seeds * args.worlds, args, args.seed)
    x = world.frame()
    mem = net.start(x)
    for _ in range(args.steps):
        mem = net.see(mem, x)
        value = mem[1]
        _, mem, tape = net.step(mem, world.mode)
        world.step()
        x = world.frame()
        net.learn(tape, value, x)


def overlap(hat, true, start):
    """How much of the value arriving since `start` lands where it should (R,), and whether anything moved."""
    a, b = relu(hat - start).flatten(1), relu(true - start).flatten(1)
    return 2 * torch.minimum(a, b).sum(1) / (a.sum(1) + b.sum(1)).clamp(min=1e-6), b.sum(1) > 0.1


def test(net, args, K=8):
    """Overlap after 1..K steps of rollout per seed group (K, G), mean over windows."""
    world = Scene(args.seeds * args.worlds, args, args.seed + 1000)
    mem, log = net.start(world.frame()), []
    for _ in range(args.test):
        x, mode = world.frame(), world.mode
        mem = net.see(mem, x)
        world.step()
        log.append((x, mode, mem, world.fresh, world.turned(), world.labels()[:, None]))
        _, mem, _ = net.step(mem, mode)
    hit, count = torch.zeros(2, K + 2, args.seeds, device=args.device)
    for t in range(args.slots, args.test - K, 4):
        start, _, mem, *_ = log[t]
        whole = torch.ones_like(world.fresh)
        for k in range(K):
            x, mem, _ = net.step(mem, log[t + k][1])
            x = x[:, :args.colors].clamp(0, 1)
            mem = net.see(mem, x)
            whole = whole & ~log[t + k][3]
            both, moved = overlap(x, log[t + k + 1][0], start)
            use = whole & moved
            hit[k] += (both * use).view(args.seeds, -1).sum(1)
            count[k] += use.view(args.seeds, -1).sum(1)
    for t in range(args.slots, args.test - 1):  # one step ahead, on objects that switch color
        start, mode, mem, fresh, spot, now = log[t]
        x = net.step(mem, mode)[0][:, :args.colors].clamp(0, 1)
        both, moved = overlap(x * spot, log[t + 1][0] * spot, start)
        use = moved & ~fresh
        hit[K] += (both * use).view(args.seeds, -1).sum(1)
        count[K] += use.view(args.seeds, -1).sum(1)
        true, bare = log[t + 1][0], (log[t - 1][-1] > 0) & (now == 0) & ~fresh[:, None, None, None]
        hit[K + 1] += ((true - (x - true).abs()) * bare).view(args.seeds, -1).sum(1)  # behind a leaving object
        count[K + 1] += (true * bare).view(args.seeds, -1).sum(1)
    return hit / count


def export(net, args, out):
    """Save the first seed group's weights and test scores for the dashboard (site/assets/spacetime)."""
    pack = lambda a: base64.b64encode(a[0].float().cpu().numpy().tobytes()).decode()
    keys = ("slots", "mix", "rounds", "colors", "sight", "hidden", "keep", "steps")
    data = dict({k: getattr(args, k) for k in keys}, C=net.C, out=net.out, F=pack(net.F), W=pack(net.W),
        scores=[None if v != v else round(v, 3) for v in out.mean(1).tolist()])
    path = ROOT / "site" / "assets" / "spacetime" / f"{args.export}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def parser():
    """The command line."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--slots", type=int, default=4, help="steps of change in memory")
    p.add_argument("--mix", type=int, default=64, help="features per cell")
    p.add_argument("--rounds", type=int, default=2, help="times the cells hear each other before moving")
    p.add_argument("--rate", type=float, default=2.0, help="step size")
    p.add_argument("--objects", type=int, default=2)
    p.add_argument("--sides", type=int, nargs=2, default=[2, 5], help="smallest and largest object side")
    p.add_argument("--fill", type=float, default=0.9, help="share of an object's box that is filled")
    p.add_argument("--skin", type=float, default=0.5, help="pattern strength on objects")
    p.add_argument("--speed", type=float, nargs=2, default=[1.0, 1.0], help="pixels a step, slowest and fastest")
    p.add_argument("--blocks", type=int, default=2, help="fixed obstacles")
    p.add_argument("--texture", type=float, default=0.3, help="background pattern strength")
    p.add_argument("--scroll", type=int, default=0, help="the background moves right 1 px a step (0 / 1)")
    p.add_argument("--steer", type=int, default=0, help="a control signal steers the first object (0 / 1)")
    p.add_argument("--colors", type=int, default=1, help="channels of a frame")
    p.add_argument("--switch", choices=["none", "hit", "always"], default="none",
        help="when an object takes the next color")
    p.add_argument("--keep", type=float, default=4.0, help="starting score for keeping the color")
    p.add_argument("--sight", type=int, default=0, help="the frame and the grid's edge join the state (0 / 1)")
    p.add_argument("--hidden", type=int, default=0, help="cells remember what they saw when quiet (0 / 1)")
    p.add_argument("--size", type=int, default=20)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--test", type=int, default=100)
    p.add_argument("--name", default="", help="save the scores to results/grid/route-<name>.json")
    p.add_argument("--export", default="", help="save weights for the dashboard: site/assets/spacetime/<name>.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


@torch.no_grad()
def main():
    args = parser().parse_args()
    start, net = time.time(), Router(args)
    train(net, args)
    out = test(net, args)
    row = "  ".join(f"k{k} {out[k - 1].mean():.2f}±{out[k - 1].std():.2f}" for k in (1, 2, 4, 8))
    row += f"  switch {out[-2].mean():.2f}" if args.switch != "none" else ""
    row += f"  behind {out[-1].mean():.2f}±{out[-1].std():.2f}"
    print(f"{row}  ({time.time() - start:.0f}s)", flush=True)
    if args.name:
        path = ROOT / "results" / "grid" / f"route-{args.name}.json"
        path.write_text(json.dumps(dict(args=vars(args), overlap=out.tolist()), indent=1))
    if args.export:
        export(net, args, out)


if __name__ == "__main__":
    main()
