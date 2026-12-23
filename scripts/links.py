"""Links that mislead: does matching by content pay when some neighbors are irrelevant?
Cora (cora.py) with random links added: --wrong times as many as it has. Papers name their topic by the rule of match.py:
each round, a node weighs what its neighbors (and itself) hold and last said; 20 labeled papers per topic teach it.
How a node weighs them (--ways):
 even    all the same
 like    by how many words they share (nothing learned)
 label   by a learned match, taught by the labeled papers only
 words   by a learned match, taught without labels: from half of its own words, a node chooses the neighbors whose words
         forecast its other half (the credit rule of match.py)
 alone   no neighbors at all
 gcn     two-layer network, backprop
Prints the test accuracy, and the share of a node's weight on neighbors that falls on true links.
Usage: python links.py [--ways ...] [--wrong 0 2 ...] [--splits N] [--save FILE]"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import torch
from torch.nn.functional import normalize, one_hot

import cora


WAYS, BLUR = ("alone", "even", "like", "label", "words", "gcn"), 0.2


def spread(score, src, N):
    """Softmax of the edges' scores over each node's edges."""
    top = score.new_full((N,), -1e9).scatter_reduce(0, src, score, "amax")
    e = (score - top[src]).exp()
    return e / e.new_zeros(N).index_add_(0, src, e)[src]


def learn_words(args, words, link, g):
    """A match (D, D) learned from forecasting: which neighbors' words fit the half of my words that I don't show?"""
    N, D = words.shape
    look, plain = torch.zeros(D, D), words / words.sum(1, keepdim=True).clamp(min=1)
    common, x = plain.mean(0), normalize(words, dim=1)
    linked = torch.unique(link[0])
    for _ in range(args.steps):
        i = linked[torch.randperm(len(linked), generator=g)[:64]]
        place = torch.full((N,), -1).index_put_((i,), torch.arange(64))
        edge = (place[link[0]] >= 0).nonzero()[:, 0]
        src, dst = place[link[0][edge]], link[1][edge]
        hide = torch.rand(64, D, generator=g) < 0.5
        mine, goal = normalize(words[i] * ~hide, dim=1), words[i] * hide
        goal = goal / goal.sum(1, keepdim=True).clamp(min=1)
        share = spread(((mine @ look)[src] * x[dst]).sum(1), src, 64)
        tips = (1 - BLUR) * plain[dst] + BLUR * common
        said = torch.zeros(64, D).index_add_(0, src, share[:, None] * tips)
        credit = share * (tips * (goal / (said + 1e-9))[src]).sum(1)
        credit = credit - share * goal.sum(1)[src]  # nothing to learn where no word is hidden
        look += args.pace / 64 * mine.T @ torch.zeros(64, D).index_add_(0, src, credit[:, None] * x[dst])
    return look


def name(args, words, topic, link, train, test, way, look, g):
    """Learn topics from the labeled papers; returns the test accuracy and the shares of all edges."""
    N, D, Y = *words.shape, int(topic.max()) + 1
    x, loops = normalize(words, dim=1), torch.arange(N).expand(2, -1)
    src, dst = torch.cat([link, loops], 1) if way != "alone" else loops
    take = 0.01 * torch.randn(D + Y, Y, generator=g)
    slot, held = x.topk(int((words > 0).sum(1).max()), 1).indices, None  # each paper's words, for quick scores
    held = x.gather(1, slot)
    weigh = lambda: spread(((x @ look)[src[:, None], slot[dst]] * held[dst]).sum(1), src, N)
    share = weigh() if look is not None else spread(torch.zeros(len(src)), src, N)

    def say(rounds):
        said = torch.zeros(N, Y)
        for _ in range(rounds):
            heard, tips = said, (x @ take[:D] + said @ take[D:]).softmax(1)
            said = torch.zeros(N, Y).index_add_(0, src, share[:, None] * tips[dst])
        return said, heard, tips

    for _ in range(args.passes):
        for i in train[torch.randperm(len(train), generator=g)].split(8):
            said, heard, tips = say(1 + torch.randint(args.rounds, (1,), generator=g).item())
            edge = torch.isin(src, i).nonzero()[:, 0]
            s, d = src[edge], dst[edge]
            credit = share[edge] * tips[d, topic[s]] / (said[s, topic[s]] + 1e-6) / len(i)
            miss = torch.zeros(N, Y).index_add_(0, d, credit[:, None] * (one_hot(topic[s], Y) - tips[d]))
            take += args.rate * torch.cat([x.T @ miss, heard.T @ miss])
            if way == "label":
                back = torch.zeros(N, D).index_add_(0, s, (credit - share[edge] / len(i))[:, None] * x[d])
                look += args.rate * x[i].T @ back[i]
                share = weigh()
    return (say(args.rounds)[0].argmax(1) == topic)[test].float().mean().item(), share


def run(job):
    """One way on one split; returns the accuracy and the share of neighbors' weight on true links."""
    args, way, wrong, seed = job
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    words, topic, link = cora.load("cpu")
    train, test = cora.split(topic, seed)
    N, true = len(words), link.shape[1]
    more = torch.randint(0, N, (2, int(wrong * true / 2)), generator=g)
    more = more[:, more[0] != more[1]]
    link = torch.cat([link, more, more.flip(0)], 1)
    if way == "gcn":
        return cora.run_backprop("gcn", argparse.Namespace(seed=seed, device="cpu"), words, topic, link, train, test).item(), 0
    D = words.shape[1]
    look = dict(like=lambda: args.sharp * torch.eye(D), label=lambda: torch.zeros(D, D),
        words=lambda: learn_words(args, words, link, g)).get(way, lambda: None)()
    acc, share = name(args, words, topic, link, train, test, way, look, g)
    on = share[:true].sum() / share[:link.shape[1]].sum() if way != "alone" else torch.zeros(())
    return acc, on.item()


@torch.no_grad()
def quiet(job):
    with torch.set_grad_enabled(job[1] == "gcn"):
        return run(job)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ways", nargs="*", default=WAYS, choices=WAYS)
    p.add_argument("--wrong", nargs="*", type=float, default=[0, 2], help="random links per true one")
    p.add_argument("--splits", type=int, default=2)
    p.add_argument("--first", type=int, default=0, help="the first split; also the seed")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--rate", type=float, default=2.0)
    p.add_argument("--passes", type=int, default=12, help="times through the labeled papers")
    p.add_argument("--steps", type=int, default=600, help="words: batches of 64 papers")
    p.add_argument("--pace", type=float, default=50.0, help="words: the match's step size")
    p.add_argument("--sharp", type=float, default=10.0, help="like: how much shared words count")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--save", default="")
    args = p.parse_args()
    jobs = [(args, w, r, args.first + s) for w in args.ways for r in args.wrong for s in range(args.splits)]
    with ProcessPoolExecutor(args.jobs) as ex:
        out = list(ex.map(quiet, jobs))
    rows = [dict(way=w, wrong=r, split=s, acc=round(a, 3), true=round(t, 3)) for (_, w, r, s), (a, t) in zip(jobs, out)]
    print("accuracy (weight on true links)" + "".join(f"{r:>10g}" for r in args.wrong))
    for w in args.ways:
        cells = [[v for v in rows if (v["way"], v["wrong"]) == (w, r)] for r in args.wrong]
        print(f"{w:26}" + "".join(f"{sum(v['acc'] for v in c) / len(c):8.3f} ({sum(v['true'] for v in c) / len(c):.2f})" for c in cells)
            + "   " + " | ".join(" ".join(f"{v['acc']:.2f}" for v in c) for c in cells), flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(options={k: v for k, v in vars(args).items() if k not in ("jobs", "save")}, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
