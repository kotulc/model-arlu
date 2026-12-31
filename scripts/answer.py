"""The mind (mind.py) on the twelve puzzles of puzzles.py. An answer is a move: yes or no, +1 if right, -1 if not.
It sees the puzzle's inputs, its own last answer and whether that was right, now and up to --back steps ago.
The test: fresh sequences, nothing learned, and it isn't told whether it was right (it takes its answers to be).
Usage: python answer.py [--in NAME ...] [--seeds LIVES] [--steps N] [--told 0] [--back N] [--save FILE], and every trait of live.py"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import live
from adapters import Recent
from mind import Mind
from puzzles import LENGTH, SKIP, TASKS, stream

TESTS = 64  # sequences


def run(job):
    args, name, seed = job
    rng, start = np.random.default_rng(seed), time.time()
    C = len(TASKS[name][0])
    sense = Recent(C + 1 + args.told, args.back)
    life = Mind(args, sense.D, 2, seed)

    def ask(count, answer, told):
        """The share of right answers at each step of `count` sequences; answer(inputs, reward) gives the next one."""
        X, Y = (v.numpy() for v in stream(name, LENGTH, count, rng))
        right, r = np.zeros((count, LENGTH), bool), 0.0
        for i in range(count):
            sense.clear()
            said = ok = 0
            for t in range(LENGTH):
                said = 2 * answer(sense(np.concatenate([X[t, i], [said], [ok][:args.told]])), r) - 1
                right[i, t] = said == Y[t, i, 0]
                r = 2.0 * right[i, t] - 1
                ok = r if told else 1
        return right

    learned = ask(args.steps // LENGTH, lambda idx, r: life.step(idx, r), True)
    grown = len(life.grown)
    tested = ask(TESTS, lambda idx, r: life.test(idx), False)[:, SKIP:]
    return dict(world=name, seed=seed, rate=[float(q.mean()) for q in np.array_split(learned, 4)], score=float(tested.mean()),
        whole=float(tested.all(1).mean()), grown=grown, seconds=round(time.time() - start, 1))


def main():
    p = live.parser()
    p.add_argument("--told", type=int, default=1)
    p.add_argument("--back", type=int, default=6)
    p.set_defaults(names=list(TASKS), steps=40000)
    args = p.parse_args()
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(run, [(args, n, args.seed + s) for n in args.names for s in range(args.seeds)]))
    print("share right in the test, worst life, share of sequences without a mistake, inputs grown")
    for name in args.names:
        mine = [r for r in rows if r["world"] == name]
        print(f"{name:9} {np.mean([r['score'] for r in mine]):.3f}  {min(r['score'] for r in mine):.2f}  {np.mean([r['whole'] for r in mine]):.2f}  {np.mean([r['grown'] for r in mine]):.0f}")
    print(f"mean {np.mean([r['score'] for r in rows]):.3f}, slowest life {max(r['seconds'] for r in rows)}s")
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(command=" ".join(sys.argv), rows=rows), f)


if __name__ == "__main__":
    main()
