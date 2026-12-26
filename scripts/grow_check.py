"""How soon does the unit grow what a memory stream needs, with few runs? Every seed is a model of its own.
Ways: on (nothing grown, all copies and making from the start), today (each run against its usual error), same (each
step with and without the part), wide (the same, all parts at once).
Usage: python scripts/grow_check.py [--runs 1] [--seeds N] [--steps N] [--tasks recall delay5]
[--ways on today same wide] [--jobs J] [--save FILE]. Prints solved seeds (0.95 on a fresh stream), parts kept, and when the last came."""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch

import streams

WAYS = dict(on=["--grow", "0"], today=["--same", "0"], same=["--same", "1"], wide=["--same", "2"])


def run(job):
    task, way, seed, runs, steps = job
    torch.set_num_threads(1)
    sys.argv = ["streams.py", "unit", "--task", task, "--worlds", str(runs), "--seeds", "1", "--seed", str(seed),
        "--steps", str(steps), "--test", "1000", *WAYS[way]]
    args, start = streams.parser().parse_args(), time.time()
    model = streams.Flow(args)
    net, when = model.net, {}
    learn = net.learn

    def watch(*a):
        learn(*a)
        watch.t += 1
        for kind, n in net.grown().items():
            if n and when.get(kind, (0, 0))[0] != n:
                when[kind] = (n, watch.t)
    watch.t, net.learn = 0, watch
    X, T, _ = streams.draw(task, steps, args, seed)
    model.run(X, T)
    acc = streams.score(model, task, args).item()
    return dict(task=task, way=way, seed=seed, runs=runs, acc=round(acc, 3), grown=when, seconds=round(time.time() - start))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--seeds", type=int, default=6)
    p.add_argument("--first", type=int, default=3000)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--tasks", nargs="*", default=["recall", "delay5"])
    p.add_argument("--ways", nargs="*", default=list(WAYS), choices=list(WAYS))
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--save", default="")
    args = p.parse_args()
    seeds, rows = range(args.first, args.first + args.seeds), []
    jobs = [(t, w, s, args.runs, args.steps) for t in args.tasks for w in args.ways for s in seeds]
    with ProcessPoolExecutor(args.jobs) as ex:
        for row in ex.map(run, jobs):
            rows.append(row)
            mine = [r for r in rows if (r["task"], r["way"]) == (row["task"], row["way"])]
            if len(mine) == args.seeds:
                print(f"{row['task']:7}{row['way']:6} runs {args.runs} solved {sum(r['acc'] >= .95 for r in mine)}/{len(mine)}  acc",
                    *(f"{r['acc']:.2f}" for r in mine), " grown", *(str(r["grown"]) for r in mine),
                    f" {sum(r['seconds'] for r in mine) / len(mine):.0f}s", flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(options=vars(args), rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
