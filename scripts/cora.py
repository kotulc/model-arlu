"""Cora node classification (2708 papers, 7 topics, citation links; 20 labeled papers per topic) for match.py. Baselines on
the same split: GCN and MLP (backprop) and label propagation.
Usage: python cora.py gcn|mlp|prop [--split S] ... ; prints the test accuracy."""
import json
import time
from pathlib import Path

import torch

import flow as fl

DATA = Path(__file__).resolve().parents[1] / "downloads" / "cora"


def load(device):
    """Words (N, 1433), topics (N,), undirected links (2, E) without self loops."""
    rows = [line.split("\t") for line in (DATA / "cora.content").read_text().splitlines()]
    ids = {r[0]: i for i, r in enumerate(rows)}
    names = sorted({r[-1] for r in rows})
    words = torch.tensor([[float(v) for v in r[1:-1]] for r in rows])
    topic = torch.tensor([names.index(r[-1]) for r in rows])
    pairs = [line.split("\t") for line in (DATA / "cora.cites").read_text().splitlines()]
    link = torch.tensor([[ids[a], ids[b]] for a, b in pairs if a in ids and b in ids]).T
    link = torch.unique(torch.cat([link, link.flip(0)], 1), dim=1)
    link = link[:, link[0] != link[1]]
    return words.to(device), topic.to(device), link.to(device)


def split(topic, seed, per=20, test=1000):
    """20 labeled papers per topic; 1000 test papers from the rest."""
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(topic), generator=gen).to(topic.device)
    train = torch.cat([order[topic[order] == c][:per] for c in range(int(topic.max()) + 1)])
    rest = order[~torch.isin(order, train)]
    return train, rest[:test]


def run_backprop(kind, args, words, topic, link, train, test):
    """GCN (2 layers, 16 hidden) or MLP, dropout 0.5, Adam 0.01, weight decay 5e-4, 200 epochs."""
    torch.manual_seed(args.seed)
    N, K = len(topic), int(topic.max()) + 1
    A = torch.eye(N, device=args.device)
    A[link[0], link[1]] = 1
    d = A.sum(1) ** -0.5
    A = d[:, None] * A * d[None] if kind == "gcn" else torch.eye(N, device=args.device)
    x = words / words.sum(1, keepdim=True).clamp(min=1)
    l1, l2 = torch.nn.Linear(x.shape[1], 16).to(args.device), torch.nn.Linear(16, K).to(args.device)
    params = list(l1.parameters()) + list(l2.parameters())
    opt = torch.optim.Adam(params, lr=0.01, weight_decay=5e-4)
    drop = torch.nn.functional.dropout
    for _ in range(200):
        out = A @ l2(drop(torch.relu(A @ l1(drop(x, 0.5))), 0.5))
        loss = torch.nn.functional.cross_entropy(out[train], topic[train])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = A @ l2(torch.relu(A @ l1(x)))
    return (out[test].argmax(1) == topic[test]).float().mean()[None]


def run_prop(args, topic, link, train, test, steps=50):
    """Label propagation: labeled papers spread their topic over the normalized links."""
    N, K = len(topic), int(topic.max()) + 1
    A = torch.zeros(N, N, device=args.device)
    A[link[0], link[1]] = 1
    A = A / A.sum(1, keepdim=True).clamp(min=1)
    y = torch.zeros(N, K, device=args.device)
    y[train, topic[train]] = 1
    f = y.clone()
    for _ in range(steps):
        f = A @ f
        f[train] = y[train]
    return (f[test].argmax(1) == topic[test]).float().mean()[None]


def parser():
    """The command line shared with the medium."""
    p = fl.parser()
    p.add_argument("kind", choices=["gcn", "mlp", "prop"])
    p.add_argument("--split", type=int, default=0, help="seed of the labeled / test split")
    return p


def main():
    args = parser().parse_args()
    start = time.time()
    words, topic, link = load(args.device)
    train, test = split(topic, args.split)
    if args.kind == "prop":
        acc = run_prop(args, topic, link, train, test)
    else:
        acc = run_backprop(args.kind, args, words, topic, link, train, test)
    std = acc.std().item() if len(acc) > 1 else 0.0
    print(json.dumps(dict(domain="cora", kind=args.kind, acc=round(acc.mean().item(), 3), std=round(std, 3),
        seconds=round(time.time() - start))), flush=True)


if __name__ == "__main__":
    main()
