"""MNIST as coloring ink: the medium sees a digit as ink in channel 0; the next frame holds the same ink in
the channel of its class. Pixels decide what their ink turns into from their neighborhood, their neighbors'
intentions and their clusters' (5 levels); the class is the color that takes the most ink.
Baselines: logistic regression and an MLP (backprop), one pass over the same images.
Usage: python digits.py flow|logistic|mlp [--steps S] [--tests T] ... ; prints the test accuracy."""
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


def paint(img, lab=None):
    """The digit as ink in channel 0 (R, 11, 784); with labels, the frame where it has its class's color."""
    x = img.new_zeros(len(img), 11, 784)
    x[torch.arange(len(img)), 0 if lab is None else 1 + lab] = img
    return x


def color(net, img):
    """The class whose color the ink takes most, and the tape for learning."""
    x = paint(img)
    out, _, tape = net.step(net.see(net.start(torch.zeros_like(x)), x))
    return out[:, 1:].sum(2).argmax(1), tape


def run_flow(args, train, test):
    """Test accuracy per seed group. Groups are independent models, trained one after another: all at once
    fill the GPU's memory and run several times slower. Each sees its own share of the images."""
    args.colors, groups, args.seeds, B = 11, args.seeds, 1, args.worlds
    acc = []
    for g in range(groups):
        torch.manual_seed(args.seed)
        net = fl.Medium(args, fl.grid(28, args.device))
        for t in range(args.steps):
            i = torch.arange((t * groups + g) * B, (t * groups + g + 1) * B) % len(train[0])
            _, tape = color(net, train[0][i])
            net.learn(tape, None, paint(train[0][i], train[1][i]))
        hits = [color(net, x)[0] == y for x, y in zip(test[0][:args.tests].split(B), test[1][:args.tests].split(B))]
        acc.append(torch.cat(hits).float().mean())
        args.seed += 1
    return torch.stack(acc)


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
    p.set_defaults(levels=5, steps=500)
    p.add_argument("kind", choices=["flow", "logistic", "mlp"])
    p.add_argument("--tests", type=int, default=10000, help="test images scored")
    return p


def main():
    args = parser().parse_args()
    start = time.time()
    train, test = mnist("train", args.device), mnist("test", args.device)
    if args.kind == "flow":
        with torch.no_grad():
            acc = run_flow(args, train, test)
    else:
        acc = run_backprop(args.kind, args, train, test)
    std = acc.std().item() if len(acc) > 1 else 0.0
    print(json.dumps(dict(domain="digits", kind=args.kind, acc=round(acc.mean().item(), 3), std=round(std, 3),
        images=args.steps * args.worlds, seconds=round(time.time() - start))), flush=True)


if __name__ == "__main__":
    main()
