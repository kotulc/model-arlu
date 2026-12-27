"""The merged unit (unit.py) on the 14 puzzles of whole.py: same examples, same grading. It learns after every step in time.
Usage: python riddles.py [--puzzles ...] [--seeds N] [--save FILE], and every option of unit.py."""
import json
import time
from concurrent.futures import ProcessPoolExecutor

import torch
from torch.nn.functional import one_hot

import unit
import whole


class Solver:
    """Units that answer puzzles, one per seed, side by side; a unit's value is its last answer, or the truth once shown."""

    def __init__(self, args, net, Z):
        self.args, self.net, self.Z = args, net, Z
        self.seen = torch.zeros(2, net.G, Z, device=args.device)  # per true answer: questions of lessons with nothing hidden, and those answered right

    def play(self, X, Y=None, full=None):
        """All steps of the examples X (T, R, N, C), with a lesson after each if truths Y (T, R, N) are given.
        full (R,): the examples with nothing hidden, None: all.
        Returns every round's answers, doubt last (T, rounds, R, N, Z + 1)."""
        net, X, out = self.net, X.to(self.args.device).transpose(2, 3), []
        value = X.new_zeros(X.shape[1], self.Z, X.shape[3])
        mem = net.start(0 * X[0], value)
        if Y is not None:  # parts can be on trial from the first step
            net.use(len(value))
            Y, asked = Y.to(self.args.device), (Y >= 0).flatten(1).any(1).tolist()
        for t, x in enumerate(X):
            mem = net.see(mem, x, value)
            with torch.set_grad_enabled(Y is not None and asked[t]):
                _, mem, tape = net.step(mem[:-1] + (value,))
            value = unit.lead(net.stop(tape)[0])
            if Y is None:
                out.append(torch.stack([torch.cat([p, d], 1) for p, d in tape]).transpose(2, 3))
                continue
            if not asked[t]:  # nothing to learn
                net.use(len(value))
                continue
            known = (Y[t] >= 0)[:, None]
            count = known[:, 0] if full is None else known[:, 0] & full.to(known.device)[:, None]
            true = one_hot(Y[t].clamp(min=0), self.Z).transpose(1, 2).float()
            right = value.argmax(1) == Y[t]
            self.seen += torch.stack([(true * v[:, None]).sum(2).view(net.G, -1, self.Z).sum(1) for v in (count, count & right)])
            net.learn(tape, None, torch.where(known, true, torch.nan))
            value = torch.where(known, true, value)
        return torch.stack(out).cpu() if out else None

    def __call__(self, A, X):
        """Every round's answers, for grading."""
        return self.play(X), 0

    def solved(self, share):
        """For each unit: was this share of every kind of answer right since the last look? A rare one can't hide behind the others."""
        (asked, right), self.seen = self.seen.cpu(), torch.zeros_like(self.seen)
        return (right >= share * asked).all(1)

    def stop(self, P):
        """The round at which a node stops: once it is out of doubt."""
        done = P[..., -1] < self.args.sure
        done[-1] = True
        return done.long().argmax(0)


def hide(X, share, g, nodes=0.3):
    """In a share of the examples X (T, R, N, C), some nodes are shown nothing, so that doubt meets questions out of reach.
    Returns also which examples are left as they were (R,)."""
    gone = (torch.rand(X.shape[1], 1, generator=g) < share) & (torch.rand(X.shape[1:3], generator=g) < nodes)
    return X.masked_fill(gone[:, :, None], 0.0), ~gone.any(1)


def run(job):
    """Learn one puzzle with all seeds side by side, each on its own examples; a unit stops once it has solved it. Then a test each."""
    args, name = job
    torch.set_num_threads(1)
    seeds, start = [args.first + i for i in range(args.seeds)], time.time()
    gens, blind = ([torch.Generator().manual_seed(s + k) for s in seeds] for k in (0, 1))
    A, X, _ = whole.draw(args, name, 2, gens[0])
    for g in gens[1:]:
        whole.draw(args, name, 2, g)
    args.seed, args.doubt, Z = args.first, args.sure, whole.ANSWERS.get(name, 2)
    net = Solver(args, unit.Unit(args, unit.Links(A.to(args.device)), X.shape[3], Z), Z)
    good, steps = torch.zeros(len(seeds)), torch.full((len(seeds),), args.steps)  # looks in a row with practically every answer right
    for step in range(1, args.steps + 1):
        lessons = []
        for g, b in zip(gens, blind):
            _, X, Y = whole.draw(args, name, args.runs, g)
            lessons.append((*(hide(X, args.hide, b) if args.hide else (X, torch.ones(args.runs, dtype=torch.bool))), Y))
        X, full, Y = (torch.cat(v, d) for v, d in zip(zip(*lessons), (1, 0, 1)))
        with torch.enable_grad():
            net.play(X, Y, full)
        if args.done and step % args.check == 0:
            good = (good + 1) * net.solved(args.done)
            for i in ((good == 2) & (steps == args.steps)).nonzero()[:, 0].tolist():
                net.net.finish(i)
                steps[i] = step
            if net.net.pace.done.all():
                break
    took, rows = round(time.time() - start), []
    for i, seed in enumerate(seeds):
        score, rounds, made_up = whole.grade(args, Solver(args, net.net.only(i, slow=True), Z), name, gens[i])
        rows.append(dict(seed=seed, puzzle=name, score=score, rounds=rounds, made_up=made_up, steps=steps[i].item(),
            rate=net.net.pace.rate[i].item(), grown=net.net.only(i).grown(), seconds=took))
    return rows


def main():
    p = unit.parser()
    p.set_defaults(seeds=2, steps=3000)
    for name, value in dict(first=0, runs=16, side=5, wait=11, delay=6, jobs=2).items():
        p.add_argument("--" + name, type=int, default=value)
    p.add_argument("--hide", type=float, default=0.25, help="share of the lessons in which some nodes are shown nothing")
    p.add_argument("--done", type=float, default=0.998, help="stop once this share of answers was right, twice in a row (0: never)")
    p.add_argument("--check", type=int, default=50, help="steps between two looks at that share")
    p.add_argument("--puzzles", nargs="*", default=whole.PUZZLES, choices=(*whole.PUZZLES, "tree"))
    p.add_argument("--save", default="")
    args, rows = p.parse_args(), []
    with ProcessPoolExecutor(args.jobs) as ex:  # puzzles at once
        for mine in ex.map(run, [(args, q) for q in args.puzzles]):
            rows += mine
            col = lambda k: [r[k] for r in mine]
            print(f"{mine[0]['puzzle']:10}{sum(col('score')) / len(mine):.3f}  rounds {sum(col('rounds')) / len(mine):.1f} ",
                " ".join(f"{s:.2f}" for s in col("score")), f"  ({mine[0]['seconds']}s, steps {col('steps')}, grown {[''.join(k[0] * (v > 0) for k, v in g.items()) for g in col('grown')]})",
                *([f"made up {col('made_up')}"] if mine[0]["puzzle"] == "far" else []), flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(options=vars(args), rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
