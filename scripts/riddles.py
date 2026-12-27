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
    """A unit that answers puzzles; its value is its last answer, or the truth once shown."""

    def __init__(self, args, A, C, Z):
        self.Z, self.net = Z, unit.Unit(args, unit.Links(A), C, Z)
        self.seen = torch.zeros(2, Z)  # per true answer: questions of lessons with nothing hidden, and those answered right

    def play(self, X, Y=None, full=None):
        """All steps of the examples X (T, R, N, C), with a lesson after each if truths Y (T, R, N) are given.
        full (R,): the examples with nothing hidden, None: all.
        Returns every round's answers, doubt last (T, rounds, R, N, Z + 1)."""
        net, X, out = self.net, X.transpose(2, 3), []
        value = X.new_zeros(X.shape[1], self.Z, X.shape[3])
        mem = net.start(0 * X[0], value)
        if Y is not None:  # parts can be on trial from the first step
            net.use(len(value))
        for t, x in enumerate(X):
            mem = net.see(mem, x, value)
            _, mem, tape = net.step(mem[:-1] + (value,))
            value = unit.lead(net.stop(tape)[0])
            if Y is None:
                out.append(torch.stack([torch.cat([p, d], 1) for p, d in tape]).transpose(2, 3))
                continue
            known = (Y[t] >= 0)[:, None]
            count = known[:, 0] if full is None else known[:, 0] & full[:, None]
            true = Y[t].clamp(min=0)
            for k, hit in enumerate((count, count & (value.argmax(1) == true))):
                self.seen[k] += torch.bincount(true[hit], minlength=self.Z)
            true = one_hot(true, self.Z).transpose(1, 2).float()
            net.learn(tape, None, torch.where(known, true, torch.nan))
            value = torch.where(known, true, value)
        return torch.stack(out) if out else None

    def __call__(self, A, X):
        """Answer with the averaged maps, and all rounds: a node stops once it is out of doubt."""
        top = self.net.top
        kept, top.maps, top.rounds = (top.maps, top.rounds), top.slow, top.args.rounds
        out = self.play(X)
        top.maps, top.rounds = kept
        return out, 0

    def solved(self, share):
        """Was this share of every kind of answer right since the last look? A rare one can't hide behind the others."""
        (asked, right), self.seen = self.seen, torch.zeros_like(self.seen)
        return bool((right >= share * asked).all())

    def finish(self):
        """Stopping early: the averaged maps, which answer tests, are still behind; they take over what is learned."""
        for level in self.net.levels():
            for k, w in level.maps.items():
                level.slow[k].copy_(w.detach())

    def stop(self, P):
        done = P[..., -1] < self.net.args.sure
        done[-1] = True
        return done.long().argmax(0)


def hide(X, share, g, nodes=0.3):
    """In a share of the examples X (T, R, N, C), some nodes are shown nothing, so that doubt meets questions out of reach.
    Returns also which examples are left as they were (R,)."""
    gone = (torch.rand(X.shape[1], 1, generator=g) < share) & (torch.rand(X.shape[1:3], generator=g) < nodes)
    return X.masked_fill(gone[:, :, None], 0.0), ~gone.any(1)


def run(job):
    args, name, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    args.seed, args.doubt = seed, args.sure
    g, blind, start = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 1), time.time()
    A, X, _ = whole.draw(args, name, 2, g)
    net = Solver(args, A, X.shape[3], whole.ANSWERS.get(name, 2))
    good = 0  # checks in a row with practically every answer right
    for step in range(1, args.steps + 1):
        _, X, Y = whole.draw(args, name, args.runs, g)
        X, full = hide(X, args.hide, blind) if args.hide else (X, None)
        net.play(X, Y, full)
        if args.done and step % args.check == 0:
            good = good + 1 if net.solved(args.done) else 0
            if good == 2:
                net.finish()
                break
    return *whole.grade(args, net, name, g), round(time.time() - start), step, net.net.pace.rate, dict(net.net.grown(), rounds=net.net.top.rounds)


def main():
    p = unit.parser()
    p.set_defaults(seeds=2, steps=3000, device="cpu", deepen=0, tally=1)  # what puzzles need; scenes do without
    for name, value in dict(first=0, runs=16, side=5, wait=11, delay=6, jobs=8).items():
        p.add_argument("--" + name, type=int, default=value)
    p.add_argument("--hide", type=float, default=0.25, help="share of the lessons in which some nodes are shown nothing")
    p.add_argument("--done", type=float, default=0.998, help="stop once this share of answers was right, twice in a row (0: never)")
    p.add_argument("--check", type=int, default=50, help="steps between two looks at that share")
    p.add_argument("--puzzles", nargs="*", default=whole.PUZZLES, choices=(*whole.PUZZLES, "tree"))
    p.add_argument("--save", default="")
    args = p.parse_args()
    seeds, args.seeds, rows = range(args.first, args.first + args.seeds), 1, []
    jobs = [(args, q, s) for q in args.puzzles for s in seeds]
    with ProcessPoolExecutor(args.jobs) as ex:
        for (_, q, s), (score, used, made_up, took, steps, rate, grown) in zip(jobs, ex.map(run, jobs)):
            rows.append(dict(puzzle=q, seed=s, score=score, rounds=used, made_up=made_up, seconds=took, steps=steps, rate=rate, grown=grown))
            if s == seeds[-1]:
                c = [v for v in rows if v["puzzle"] == q]
                mean = lambda k: sum(v[k] for v in c) / len(c)
                print(f"{q:9}{mean('score'):5.2f}  rounds {mean('rounds'):3.1f}  " + " ".join(f"{v['score']:.2f}" for v in c)
                    + f"   ({max(v['seconds'] for v in c)}s, steps {[v['steps'] for v in c]}, rate {[round(v['rate'], 3) for v in c]}, grown {[v['grown'] for v in c]})"
                    + (f"  made up: {[v['made_up'] for v in c]}" if q == "far" else ""), flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(options={k: v for k, v in vars(args).items() if k not in ("jobs", "save")}, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
