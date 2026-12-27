"""Moving MNIST: two digits bounce on a 64 x 64 canvas (train digits to learn, test digits to score).
The flow medium (local, online, one pass) vs ConvLSTM (backprop through time on 20-frame clips), copying the
last frame and a blank frame. Score: after 10 seen frames, roll out 10 blind; per-frame squared error (sum
over pixels) and overlap. Usage: python video.py unit|flow|convlstm|copy|blank [--steps S] [--updates U] ..."""
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

import flow as fl
import unit
from scenes import overlap

DATA = Path(__file__).resolve().parents[1] / "downloads" / "mnist"


def digits(split, device):
    """MNIST images (n, 28, 28) in 0..1."""
    name = "train" if split == "train" else "t10k"
    with gzip.open(DATA / f"{name}-images-idx3-ubyte.gz") as f:
        raw = np.frombuffer(f.read(), np.uint8, offset=16)
    return torch.tensor(raw.reshape(-1, 28, 28), device=device).float() / 255


class Moving:
    """R runs of k digits moving at --mspeed px a step in a random direction, bouncing off the walls."""

    def __init__(self, R, pool, args, seed, k=2, n=64):
        self.gen = torch.Generator(pool.device).manual_seed(seed)
        self.R, self.k, self.n, self.mode = R, k, n, None
        rand = lambda *s: torch.rand(*s, generator=self.gen, device=pool.device)
        self.img = pool[torch.randint(len(pool), (R, k), generator=self.gen, device=pool.device)]
        self.p = rand(R, k, 2) * (n - 28)
        ang = rand(R, k) * 6.2832
        self.v = torch.stack([ang.sin(), ang.cos()], -1) * args.mspeed

    def frame(self):
        out = torch.zeros(self.R, self.n, self.n, device=self.p.device)
        for r, j in np.ndindex(self.R, self.k):
            y, x = self.p[r, j].round().long().tolist()
            out[r, y:y + 28, x:x + 28] = torch.maximum(out[r, y:y + 28, x:x + 28], self.img[r, j])
        return out[:, None]

    def step(self):
        self.p = self.p + self.v
        self.v = torch.where((self.p < 0) | (self.p > self.n - 28), -self.v, self.v)
        self.p = self.p.clamp(0, self.n - 28)


class ConvLstm(torch.nn.Module):
    """Two ConvLSTM layers (5 x 5) and a 1 x 1 readout of the next frame; start / see / step interface."""

    def __init__(self, width=32):
        super().__init__()
        self.w = width
        self.cells = torch.nn.ModuleList([torch.nn.Conv2d(1 + width, 4 * width, 5, padding=2),
            torch.nn.Conv2d(2 * width, 4 * width, 5, padding=2)])
        self.out = torch.nn.Conv2d(2 * width, 1, 1)

    def forward(self, x, state):
        new, inp = [], x
        for cell, (h, c) in zip(self.cells, state):
            i, f, o, g = cell(torch.cat([inp, h], 1)).chunk(4, 1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            new.append((h, c))
            inp = h
        return torch.sigmoid(self.out(torch.cat([s[0] for s in new], 1))), new

    def start(self, x):
        z = x.new_zeros(x.shape[0], self.w, *x.shape[2:])
        return None, [(z, z), (z, z)]

    def see(self, mem, x):
        return x, mem[1]

    def step(self, mem, mode=None):
        out, state = self(*mem)
        return out, (out, state), None


class Copy:
    """Predicts that nothing moves (or, blank, that everything vanishes)."""

    def __init__(self, blank=False):
        self.blank = blank

    def start(self, x):
        return x

    def see(self, mem, x):
        return x

    def step(self, mem, mode=None):
        out = mem * 0 if self.blank else mem
        return out, out, None


def clips(world, T):
    """T frames of a world (T, R, 1, n, n)."""
    out = []
    for _ in range(T):
        out.append(world.frame())
        world.step()
    return torch.stack(out)


def train_lstm(args, pool):
    """Backprop through time on 20-frame clips: 10 seen, 10 predicted from its own output."""
    net = ConvLstm().to(args.device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for u in range(args.updates):
        x = clips(Moving(16, pool, args, args.seed + u), 20)
        mem, loss = net.start(x[0]), 0
        for t in range(19):
            out, mem, _ = net.step(net.see(mem, x[t] if t < 10 else mem[0]))
            loss = loss + (torch.nn.functional.binary_cross_entropy(out, x[t + 1]) if t >= 9 else 0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def score(net, args, pool, warm=10, K=10, windows=3):
    """Per-frame squared error and overlap after 1..K blind steps, after `warm` seen frames (K,)."""
    world = Moving(args.seeds * args.worlds, pool, args, args.seed + 10 ** 6)
    err, hit = torch.zeros(2, K, device=args.device)
    for _ in range(windows):
        x = clips(world, warm + K)
        mem = net.start(x[0])
        for t in range(warm):
            mem = net.see(mem, x[t])
            if t < warm - 1:
                _, mem, _ = net.step(mem)
        for k in range(K):
            y, mem, _ = net.step(mem)
            y = y.clamp(0, 1)
            mem = net.see(mem, y)
            err[k] += (y - x[warm + k]).pow(2).sum((1, 2, 3)).mean() / windows
            hit[k] += overlap(y, x[warm + k], x[warm - 1])[0].mean() / windows
    return err, hit


def parser():
    p = (unit if unit.chosen() else fl).parser()
    p.set_defaults(worlds=8, steps=300)
    p.add_argument("kind", choices=["unit", "flow", "convlstm", "copy", "blank"])
    p.add_argument("--mspeed", type=float, default=2.0, help="pixels a step")
    p.add_argument("--updates", type=int, default=300, help="ConvLSTM clips")
    return p


def main():
    args = parser().parse_args()
    start = time.time()
    train, test = digits("train", args.device), digits("test", args.device)
    if args.kind in ("copy", "blank"):
        net = Copy(args.kind == "blank")
    elif args.kind == "convlstm":
        net = train_lstm(args, train)
    else:
        net = (unit.Unit if args.kind == "unit" else fl.Medium)(args, fl.grid(64, args.device))
        with torch.set_grad_enabled(args.kind == "unit"):
            fl.train(net, args, Moving(args.seeds * args.worlds, train, args, args.seed))
    err, hit = score(net, args, test)
    row = {f"mse{k}": round(err[k - 1].item()) for k in (1, 5, 10)}
    row.update({f"hit{k}": round(hit[k - 1].item(), 3) for k in (1, 5, 10)})
    row.update(dict(grown=net.grown()) if args.kind in ("unit", "flow") else {})
    print(json.dumps(dict(domain="video", kind=args.kind, **row, seconds=round(time.time() - start))), flush=True)


if __name__ == "__main__":
    main()
