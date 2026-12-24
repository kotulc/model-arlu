"""MNIST for reader.py, and its baselines: logistic regression and an MLP (backprop), one pass over the same images.
Usage: python digits.py logistic|mlp [--steps S] [--tests T] ... ; prints the test accuracy."""
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

import flow as fl

DATA = Path(__file__).resolve().parents[1] / "downloads" / "mnist"


def mnist(split, device):
    """Images (n, 784) in 0..1 and labels (n,)."""
    name = "train" if split == "train" else "t10k"
    with gzip.open(DATA / f"{name}-images-idx3-ubyte.gz") as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)
    with gzip.open(DATA / f"{name}-labels-idx1-ubyte.gz") as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    return torch.tensor(x, device=device).float() / 255, torch.tensor(y, device=device).long()


def run_backprop(kind, args, train, test):
    """One pass with as many images per model as the medium sees (batch --worlds), Adam."""
    torch.manual_seed(args.seed)
    net = torch.nn.Linear(784, 10) if kind == "logistic" else torch.nn.Sequential(
        torch.nn.Linear(784, 256), torch.nn.ReLU(), torch.nn.Linear(256, 10))
    net, B = net.to(args.device), args.worlds
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for t in range(args.steps):
        i = torch.arange(t * B, (t + 1) * B) % len(train[0])
        loss = torch.nn.functional.cross_entropy(net(train[0][i]), train[1][i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (net(test[0][:args.tests]).argmax(1) == test[1][:args.tests]).float().mean()[None]


def parser():
    p = fl.parser()
    p.set_defaults(steps=500)
    p.add_argument("kind", choices=["logistic", "mlp"])
    p.add_argument("--tests", type=int, default=10000, help="test images scored")
    return p


def main():
    args = parser().parse_args()
    start = time.time()
    train, test = mnist("train", args.device), mnist("test", args.device)
    acc = run_backprop(args.kind, args, train, test)
    std = acc.std().item() if len(acc) > 1 else 0.0
    print(json.dumps(dict(domain="digits", kind=args.kind, acc=round(acc.mean().item(), 3), std=round(std, 3),
        images=args.steps * args.worlds, seconds=round(time.time() - start))), flush=True)


if __name__ == "__main__":
    main()
