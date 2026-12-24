"""Random questions: can nodes find by themselves the one-step question that a two-step lookup needs?
Six nodes hold a key, a value and the key of a next node; a last node names a key. It is asked what the next of that
key's holder holds: its value (puzzle value) or its own next (puzzle next). Every node also has --heads extra questions,
the same for all nodes, drawn from one pool: find the node whose field A equals my field B, and say its field C. That is
3 x 3 x 3 = 27 questions, of which one serves each puzzle. Questions are answered by the truth, where one node fits.
Each head and the last node's answer is one content match, taught by its own error only; none passes between them.
Rules: none (the heads are never taught), keep (drawn once), turn (every --turn steps, heads the last node doesn't read
draw a question they don't have yet; with --fresh 1 the last node starts over at
each turn, so that its habits don't hide a useful draw); drawing ends once its error is under --floor, all (the whole pool at once), hand (the one that serves, the rest random).
Usage: python ask.py [--puzzles ...] [--rules ...] [--seeds N] [--save FILE]"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import torch
from torch.nn.functional import one_hot


N, W, FIELDS = 6, 6, 3  # holders, width of a field, fields: key, value, next
PUZZLES, RULES = dict(value=1, next=2), ("none", "keep", "turn", "all", "hand")


def draw(R, say, g):
    """Fields (R, N + 1, FIELDS), -1 where blank, and the last node's truth: field `say` of the next of the key it names."""
    F, i = torch.full((R, N + 1, FIELDS), -1), torch.arange(R)
    F[:, :N, 0] = torch.rand(R, N, generator=g).argsort(1)
    F[:, :N, 1], F[:, :N, 2] = torch.randint(0, 4, (R, N), generator=g), torch.randint(0, N, (R, N), generator=g)
    F[:, N, 2] = torch.randint(0, N, (R,), generator=g)
    place = F[:, :N, 0].argsort(1)
    return F, F[i, place[i, F[i, place[i, F[:, N, 2]], 2]], say]


def truth(F, asks):
    """The answers (R, N + 1, M) to questions (A, B, C); -1 where not exactly one node fits."""
    out = []
    for a, b, c in asks:
        fits = (F[:, None, :, a] == F[:, :, None, b]) & (F[:, None, :, a] >= 0)
        out.append(F[:, :, c].gather(1, fits.long().argmax(2)).masked_fill(fits.sum(2) != 1, -1))
    return torch.stack(out, 2)


class Match(torch.nn.Module):
    """M matches: each looks at one node, chosen by content, and turns what it finds there into an answer."""

    def __init__(self, M, extra=0):
        super().__init__()
        self.look = torch.nn.Parameter(torch.zeros(M, FIELDS * W, FIELDS * W))
        self.take = torch.nn.Parameter(torch.zeros(M, FIELDS * W + extra, W))

    def forward(self, asker, x, source):
        """Shares (R, asking nodes, M, W)."""
        look = torch.einsum("ria,mab,rjb->rmij", asker, self.look, x).softmax(3)
        return torch.einsum("rmij,rjmz->rimz", look, torch.einsum("rjc,mcz->rjmz", source, self.take).softmax(3))


def run(job):
    """Learn on fresh examples, then score 1000 others. Returns (share right, step at which the useful one came, or -1)."""
    args, puzzle, rule, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    say, M = PUZZLES[puzzle], 27 if rule == "all" else args.heads
    pool = [(a, b, c) for a in range(FIELDS) for b in range(FIELDS) for c in range(FIELDS)]
    pick = lambda n: [pool[i] for i in torch.randperm(27, generator=g)[:n]]
    asks, useful = pick(M), (0, 2, say)
    if rule == "hand":
        asks = [useful] + [q for q in asks if q != useful][:M - 1]
    heads, last, worth = Match(M), Match(1, M * W), torch.zeros(M)
    params = [*heads.parameters(), *last.parameters()]
    opt = torch.optim.Adam(params, args.lr) if args.adam else torch.optim.SGD(params, args.lr)
    for v in heads.parameters():
        torch.nn.init.normal_(v, 0, 1 if rule == "none" else 0.01)
    found, loss_last = 0 if useful in asks else -1, 0.0

    def answer(F, drop=None):
        x = one_hot(F + 1, W + 1)[..., 1:].float().flatten(2)
        said = heads(x, x, x)
        told = said.detach()
        final = lambda t: last(x[:, N:], x, torch.cat([x, t.flatten(2)], 2))[:, 0, 0]
        without = [final(told * (torch.arange(M) != m)[:, None]) for m in range(M)] if drop else []
        return said, final(told), without

    def redraw(parts):
        """Start these weights over, and Adam's memory of them."""
        for v, at in parts:
            v.data[at] = 0.01 * torch.randn_like(v.data[at])
            for k in ("exp_avg", "exp_avg_sq"):
                if k in opt.state[v]:
                    opt.state[v][k][at] = 0

    cost = lambda p, y: -torch.log(p.gather(-1, y[..., None])[..., 0] + 1e-6)
    for t in range(1, args.steps + 1):
        F, y = draw(args.runs, say, g)
        judge = rule == "turn" and (t - 1) % args.turn >= args.turn - 20  # the last steps before a turn
        said, p, without = answer(F, judge)
        loss, Y = cost(p, y).mean(), truth(F, asks)
        if judge:
            worth += torch.stack([cost(q, y).mean() for q in without]).detach() - loss.detach()
        if rule != "none":
            known = Y >= 0
            loss = loss + (cost(said, Y.clamp(min=0)) * known).sum((0, 1)).div(known.sum((0, 1)).clamp(min=1)).sum()
        loss_last = 0.9 * loss_last + 0.1 * cost(p, y).mean().item()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if rule == "turn" and t % args.turn == 0 and t <= args.steps - args.turn and loss_last > args.floor:
            for m in (worth / 20 < args.worth).nonzero()[:, 0].tolist():
                asks[m] = next(q for q in pick(27) if args.twins or q not in asks)
                spot = FIELDS * W + m * W
                redraw([(v, m) for v in heads.parameters()] + [(last.take, (0, slice(spot, spot + W)))])
            if args.fresh:
                redraw([(v, 0) for v in last.parameters()])
            worth.zero_()
            found = t if found < 0 and useful in asks else found
    with torch.no_grad():
        F, y = draw(1000, say, g)
        return (answer(F)[1].argmax(1) == y).float().mean().item(), found


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--puzzles", nargs="*", default=list(PUZZLES), choices=list(PUZZLES))
    p.add_argument("--rules", nargs="*", default=RULES, choices=RULES)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--first", type=int, default=0, help="the first seed")
    p.add_argument("--heads", type=int, default=4, help="extra questions per node")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--turn", type=int, default=400, help="steps between draws")
    p.add_argument("--fresh", type=int, default=0, help="1: the last node starts over at each turn")
    p.add_argument("--floor", type=float, default=0.05, help="solved: no more draws")
    p.add_argument("--twins", type=int, default=0, help="1: a question may be drawn while a node still has it")
    p.add_argument("--runs", type=int, default=32, help="examples a step")
    p.add_argument("--worth", type=float, default=0.01, help="read: the loss rises by this much without it")
    p.add_argument("--adam", type=int, default=1, help="0: plain gradient steps")
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--save", default="")
    args = p.parse_args()
    jobs = [(args, q, r, args.first + s) for r in args.rules for q in args.puzzles for s in range(args.seeds)]
    with ProcessPoolExecutor(args.jobs) as pool:
        out = list(pool.map(run, jobs))
    rows = [dict(rule=r, puzzle=q, seed=s, score=round(a, 3), found=f) for (_, q, r, s), (a, f) in zip(jobs, out)]
    for r in args.rules:
        for q in args.puzzles:
            c = [v for v in rows if (v["rule"], v["puzzle"]) == (r, q)]
            print(f"{r:5}{q:6}{sum(v['score'] for v in c) / len(c):5.2f}  {sum(v['score'] >= 0.95 for v in c)}/{len(c)}  "
                + " ".join(f"{v['score']:.2f}@{v['found']}" for v in c), flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(options={k: v for k, v in vars(args).items() if k not in ("jobs", "save")}, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
