"""Depth: does a rule learned on short chains answer longer ones?
Ten nodes hold a key, a value and the key of a next node; a last node names a key. A question of depth k asks for the
value k - 1 nexts after that key's holder. One content match is applied by all nodes, k rounds for depth k: each round it
reads what a node holds and what that node said a round ago. Only the last node's answer, after round k, is ever seen.
Rules: shared (one match for all rounds), apart (one match per round; rounds beyond the seen ones stay untrained).
Learning: local (no error passes from one round to the one before), bp (backprop through all rounds).
Shown (--seen): the depths asked while learning, e.g. 12 for one and two, 4 for four only. Scored at depths 1 to --deep.
Usage: python depth.py [--rules ...] [--learn ...] [--seen 1 12 ...] [--flip P] [--seeds N] [--save FILE]"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import torch
from torch.nn.functional import one_hot


N, VALUES = 10, 4


def draw(R, deep, g):
    """What the nodes hold (R, N + 1, 2 * N + VALUES), and the last node's truth at depths 1 to deep (R, deep)."""
    key, i = torch.rand(R, N, generator=g).argsort(1), torch.arange(R)
    val, nxt = torch.randint(0, VALUES, (R, N), generator=g), torch.randint(0, N, (R, N), generator=g)
    q, place, Y = torch.randint(0, N, (R,), generator=g), key.argsort(1), []
    x = torch.zeros(R, N + 1, 2 * N + VALUES)
    x[:, :N] = torch.cat([one_hot(key, N), one_hot(nxt, N), one_hot(val, VALUES)], 2).float()
    x[i, N, N + q] = 1
    for _ in range(deep):
        at = place[i, q]
        q = nxt[i, at]
        Y.append(val[i, at])
    return x, torch.stack(Y, 1)


def answers(look, take, x, rounds, cut):
    """What every node says after each round: a list of shares (R, N + 1, VALUES). look, take: one per round, or one."""
    said, out = x.new_zeros(*x.shape[:2], VALUES), []
    for r in range(rounds):
        m = min(r, len(look) - 1)
        share = (x @ look[m] @ x.transpose(1, 2)).softmax(2)
        p = share @ (torch.cat([x, said], 2) @ take[m]).softmax(2)
        out.append(p)
        said = p.detach() if cut else p
    return out


def run(job):
    """Learn on fresh examples, then the share right on 1000 others at each depth."""
    args, rule, learn, seen, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g, depths = torch.Generator().manual_seed(seed), [int(c) for c in seen]
    M, C = args.deep if rule == "apart" else 1, 2 * N + VALUES
    look = torch.nn.Parameter(0.01 * torch.randn(M, C, C))
    take = torch.nn.Parameter(0.01 * torch.randn(M, C + VALUES, VALUES))
    for _ in range(args.steps):
        k = depths[torch.randint(0, len(depths), (1,), generator=g).item()]  # one depth a step
        x, Y = draw(args.runs, k, g)
        y = torch.where(torch.rand(args.runs, generator=g) < args.flip, torch.randint(0, VALUES, (args.runs,), generator=g), Y[:, -1])
        p = answers(look, take, x, k, learn == "local")[-1][:, N]
        (-torch.log(p.gather(1, y[:, None]) + 1e-6).mean()).backward()
        with torch.no_grad():
            for v in (look, take):
                v -= args.lr * v.grad
                v.grad = None
    with torch.no_grad():
        x, Y = draw(1000, args.deep, g)
        said = answers(look, take, x, args.deep, True)
        return [round((p[:, N].argmax(1) == Y[:, d]).float().mean().item(), 3) for d, p in enumerate(said)]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rules", nargs="*", default=["shared"], choices=["shared", "apart"])
    p.add_argument("--learn", nargs="*", default=["local"], choices=["local", "bp"])
    p.add_argument("--seen", nargs="*", default=["1", "12", "123"], help="sets of depths shown, one digit each")
    p.add_argument("--deep", type=int, default=8, help="deepest question in tests")
    p.add_argument("--flip", type=float, default=0.0, help="share of shown answers replaced by random ones while learning")
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--first", type=int, default=0, help="the first seed")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--runs", type=int, default=16, help="examples a step")
    p.add_argument("--lr", type=float, default=2.0)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--save", default="")
    args = p.parse_args()
    keys = [(r, m, s) for r in args.rules for m in args.learn for s in args.seen]
    jobs = [(args, *k, args.first + s) for k in keys for s in range(args.seeds)]
    with ProcessPoolExecutor(args.jobs) as ex:
        out = list(ex.map(run, jobs))
    rows = [dict(rule=r, learn=m, seen=s, seed=e, scores=v) for (_, r, m, s, e), v in zip(jobs, out)]
    for r, m, s in keys:
        c = [v["scores"] for v in rows if (v["rule"], v["learn"], v["seen"]) == (r, m, s)]
        print(f"{r:7}{m:6}seen {s:5}" + "".join(f"{sum(v) / len(c):6.2f}" for v in zip(*c))
            + f"   all depths at 0.95: {sum(min(v) >= 0.95 for v in c)}/{len(c)}", flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(options={k: v for k, v in vars(args).items() if k not in ("jobs", "save")}, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
