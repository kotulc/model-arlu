"""Spoken digits for reader.py: a line of frequency bands hears a clip one step at a time (data: fsdd.py).
Baselines (backprop): a GRU over the steps; logistic regression and an MLP that see the whole clip at once.
Usage: python sound.py gru|logistic|mlp [--passes P] ... ; prints the test accuracy."""
import json
import time

import numpy as np
import torch

import flow as fl
from fsdd import DATA


HIDDEN, LR = 128, 3e-3  # baselines: cells, Adam's rate


def load(device):
    """(clips (n, steps, bands), labels) for training and for testing."""
    with np.load(DATA / "bands.npz") as d:
        x, y, test = (torch.tensor(d[k], device=device) for k in ("x", "label", "test"))
    return (x[~test], y[~test].long()), (x[test], y[test].long())


def batches(count, args, seed):
    """Clip numbers for each update: --passes times through the training set, in a fresh order each time."""
    gen = torch.Generator().manual_seed(seed)
    order = torch.cat([torch.randperm(count, generator=gen) for _ in range(args.passes)])
    return order[:len(order) // args.worlds * args.worlds].view(-1, args.worlds)


def line(n, device):
    """n nodes in a row, linked to the nodes beside them."""
    pos = torch.stack([torch.arange(n), torch.zeros(n)], 1).float().to(device)
    src, dst = (torch.cdist(pos, pos) <= 1).nonzero(as_tuple=True)
    return fl.Graph(pos, src, dst)


class Gru(torch.nn.Module):
    """A GRU over the steps; the class is read from its mean state."""

    def __init__(self, bands):
        super().__init__()
        self.gru, self.out = torch.nn.GRU(bands, HIDDEN, batch_first=True), torch.nn.Linear(HIDDEN, 10)

    def forward(self, x):
        return self.out(self.gru(x)[0].mean(1))


def run_backprop(kind, args, train, test):
    """The same clips in batches of --worlds, Adam; accuracy per seed."""
    acc, size = [], train[0].shape[1] * train[0].shape[2]
    for seed in range(args.seed, args.seed + args.seeds):
        torch.manual_seed(seed)
        flat, last = torch.nn.Flatten(), torch.nn.Linear(HIDDEN, 10)
        net = dict(gru=lambda: Gru(train[0].shape[2]),
            logistic=lambda: torch.nn.Sequential(flat, torch.nn.Linear(size, 10)),
            mlp=lambda: torch.nn.Sequential(flat, torch.nn.Linear(size, HIDDEN), torch.nn.ReLU(), last))[kind]()
        opt = torch.optim.Adam(net.to(args.device).parameters(), LR)
        for i in batches(len(train[0]), args, seed).to(args.device):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(train[0][i]), train[1][i]).backward()
            opt.step()
        with torch.no_grad():
            acc.append((net(test[0]).argmax(1) == test[1]).float().mean())
    return torch.stack(acc)


def main():
    p = fl.parser()
    p.add_argument("kind", choices=["gru", "logistic", "mlp"])
    p.add_argument("--passes", type=int, default=1, help="times through the training clips")
    args = p.parse_args()
    start, (train, test) = time.time(), load(args.device)
    acc = run_backprop(args.kind, args, train, test)
    print(json.dumps(dict(domain="sound", kind=args.kind, acc=round(acc.mean().item(), 3),
        std=round(acc.std().item(), 3) if len(acc) > 1 else 0.0, clips=args.passes * len(train[0]),
        seconds=round(time.time() - start))), flush=True)


if __name__ == "__main__":
    main()
