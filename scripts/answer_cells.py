"""Cells that find an answer together: puzzles on graphs (survey.py) where no cell sees enough by itself. All cells share one mind (mind.py).
In every round each cell says yes, no or "don't know yet", from what it shows, what it said last, and how many of its neighbors show and said each thing.
Right is +1, wrong is minus --cost, "don't know yet" is 0, but counts as wrong in the last round. So it pays to wait until one is sure.
The test: new examples, nothing learned; with --bigger also on larger ones than it was taught.
Usage: python answer_cells.py [--in reach rule majority] [--seeds LIVES] [--steps N] [--bigger SIDE ...] [--save FILE], and every trait of live.py"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch

import live
import survey
from mind import Mind

YES, NO, WAIT, MANY, TESTS = 0, 1, 2, 5, 200  # what a cell can say; it counts its neighbors up to four; examples in a test


def draw(name, side, count, gen):
    """Links (K, N, N), what each cell shows (count, N, C) and the right answers, YES or NO, -1 where none is asked."""
    A, X, Y = survey.PROBLEMS[name](SimpleNamespace(side=side), count, gen)[:3]
    return A.numpy().astype(int), X[0].numpy() > 0, np.where(Y[0].numpy() < 0, -1, 1 - Y[0].numpy())


def hear(A, x, said, last):
    """The inputs of every cell: what it shows, what it said, whether this is the last round; then of each kind of link how many show and said each thing."""
    what = np.concatenate([x, np.eye(3, dtype=bool)[said]], 1)
    (K, N, _), F = A.shape, what.shape[1]
    many = np.minimum(np.einsum("knm,mf->nkf", A, what.astype(int)), MANY - 1).reshape(N, -1)
    far = 2 + F + np.arange(K * F) * MANY + many
    return [np.concatenate([[0], 1 + np.flatnonzero(what[n]), [1 + F][:last], far[n]]).astype(np.int32) for n in range(N)]


def solve(A, x, asked, rounds, say):
    """All rounds of one example; say(n, inputs, last) answers for cell n. Cells hear each other's answers a round later."""
    said = np.full(len(x), WAIT)
    for k in range(rounds):
        inputs, new = hear(A, x, said, k == rounds - 1), said.copy()
        for n in asked:
            new[n] = say(n, inputs[n], k == rounds - 1)
        said = new
    return said


def test(life, name, side, rounds, gen):
    """The share right, yes and no counting the same, and the share of examples with every cell right."""
    A, X, Y = draw(name, side, TESTS, gen)
    said = np.stack([solve(A, x, np.flatnonzero(y >= 0), rounds, lambda n, idx, last: life.test(idx)) for x, y in zip(X, Y)])
    right = said == Y
    return float(np.mean([right[Y == c].mean() for c in (YES, NO)])), float((right | (Y < 0)).all(1).mean())


def run(job):
    args, name, seed = job
    torch.set_num_threads(1)
    gen, start, order = torch.Generator().manual_seed(seed), time.time(), np.random.default_rng(seed)
    A, X, _ = draw(name, args.side, 1, gen)
    life, left, examples = Mind(args, 2 + (X.shape[2] + 3) * (1 + len(A) * MANY), 3, seed), args.steps, 0
    r = 0.0
    while left >= args.rounds * A.shape[1]:
        _, X, Y = draw(name, args.side, 1, gen)

        def say(n, idx, last):
            nonlocal r, left
            act, left = life.step(idx, r), left - 1
            r = 1.0 if act == Y[0, n] else 0.0 if act == WAIT and not last else -args.cost
            return act

        solve(A, X[0], order.permutation(np.flatnonzero(Y[0] >= 0)), args.rounds, say)
        examples += 1
    sizes = {str(side): test(life, name, side, args.rounds * side // args.side, gen) for side in [args.side] + args.bigger}
    return dict(world=name, seed=seed, sizes=sizes, grown=len(life.grown), examples=examples, seconds=round(time.time() - start, 1))


def main():
    p = live.parser()
    p.add_argument("--side", type=int, default=5)
    p.add_argument("--cost", type=float, default=10)
    p.add_argument("--bigger", type=int, nargs="*", default=[])
    p.set_defaults(names=["reach"], rounds=8, steps=30000, seeds=6, gammas=[0], curious=0, whim=0, slow=1000, guess=0, clear=20)
    args = p.parse_args()
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(run, [(args, n, args.seed + s) for n in args.names for s in range(args.seeds)]))
    for name in args.names:
        mine = [r for r in rows if r["world"] == name]
        for side in mine[0]["sizes"]:
            score = np.array([r["sizes"][side] for r in mine])
            print(f"{name:9} side {side:3} right {score[:, 0].mean():.3f}, lives {np.sort(score[:, 0]).round(2).tolist()}, whole examples {score[:, 1].mean():.2f}")
        print(f"{'':9} {mine[0]['examples']} examples, grown {np.mean([r['grown'] for r in mine]):.0f}, slowest life {max(r['seconds'] for r in mine)}s")
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(command=" ".join(sys.argv), rows=rows), f)


if __name__ == "__main__":
    main()
