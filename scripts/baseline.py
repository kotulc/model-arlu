"""Every score of the unit from one command. Seeds learn side by side in one run, each a model of its own: scenes and quick puzzles
one run at a time on the GPU, puzzles in time and memory streams next to them on the CPU.
Each finished run is saved with its command to results/unit/baseline.json, and skipped next time, so it can be stopped at will.
Usage: python scripts/baseline.py [--quick] [--seed S] [--jobs J] [--only shapes graphs ...] [--list]
--quick: a few minutes, shorter and with fewer seeds, to catch what a change breaks; saved as <name>-quick.
To compare a change on the same runs: --name tally --plus "--tally 0" saves to results/unit/tally.json; --against baseline prints
both side by side."""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "unit"
STATIC = ("reach", "majority", "asked", "far", "end", "logic", "rule", "match")
TIMED = ("last", "delay", "vote", "recall", "toggle", "move")
CPU = ["--device", "cpu"]
SCENE = ["--even", "1", "--pace", "0"]  # the scene setting
FREE = ["--grow", "0", "--copies", "0", "--make"]  # nothing on trial: values made from the start (1) or never (0)


def plan(seed, quick=False):
    """(group, on the GPU, command) of every run, the longest first."""
    runs, seed = [], ["--seed", str(seed)]
    steps, few = ["--steps", "300" if quick else "900"], ["--seeds", "8" if quick else "12"]
    puzzle = lambda name, n, steps, gpu: ("puzzles", gpu, ["riddles.py", "--puzzles", name, "--seeds", str(n), "--steps", steps, *([] if gpu else CPU), "--first", seed[1]])
    runs += [("shapes", True, ["unit.py", *steps, *seed])]
    if quick:
        runs += [puzzle("reach", 4, "1000", True)] + [puzzle(name, 3, "1000", True) for name in ("asked", "far")]
        return runs + [puzzle(name, 3, "1000", False) for name in ("recall", "move")] + [("streams", False, ["streams.py", "unit", "--task", "again", *few, "--steps", "900", *seed])]
    runs += [("graphs", True, ["graphs.py", "unit", *steps, *seed]), ("video", True, ["video.py", "unit", *seed]), ("scene setting", True, ["unit.py", *steps, *SCENE, *seed])]
    runs += [("video making", True, ["video.py", "unit", *SCENE, *FREE, m, *seed]) for m in "01"]
    runs += [puzzle(name, 12 if name == "reach" else 4, "3000", True) for name in STATIC]
    runs += [("streams", False, ["streams.py", "unit", "--task", task, *few, *steps, *seed]) for task in ("again", "hold", "delay5", "recall")]
    return runs + [puzzle(name, 4, "1500", False) for name in TIMED]


def scores(row):
    """The numbers of a run worth comparing."""
    out = row["out"]
    if isinstance(out, str):
        made_up = {"made_up": sum(json.loads(out.split("made up ")[1]))} if "made up" in out else {}  # answers without a question
        return dict(score=float(out.split()[1]), worst=min(float(v) for v in out.split("  (")[0].split()[4:]), **made_up)
    return {k: v for k, v in out.items() if k in ("k1", "k8", "mse1", "mse10", "hit1", "hit10", "acc", "kept", "new")}


def table(a, b):
    """Mean score per task in two sets of runs, over the seeds both have."""
    task = lambda c: " ".join(w for w in c.split()[:c.split().index("--seed" if "--seed" in c.split() else "--first")] if w not in ("--jobs", "1", "--seeds"))
    both, tasks = {r["command"]: r for r in b}, {}
    for r in a:
        if r["command"] in both:
            tasks.setdefault(task(r["command"]), []).append((r, both[r["command"]]))
    for name, pairs in tasks.items():
        mean = lambda i, k: sum(scores(p[i])[k] for p in pairs) / len(pairs)
        print(f"{name:75} {len(pairs):2} ", "  ".join(f"{k} {mean(0, k):.3f} > {mean(1, k):.3f}" for k in scores(pairs[0][0])),
            f"  {mean_time(pairs, 0):.0f} > {mean_time(pairs, 1):.0f} s")


def mean_time(pairs, i):
    return sum(p[i]["seconds"] for p in pairs) / len(pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2 - 1), help="CPU runs at once, one thread each")
    p.add_argument("--only", nargs="*", default=[], help="groups to run")
    p.add_argument("--list", action="store_true", help="show the runs that are left, run nothing")
    p.add_argument("--name", default="baseline", help="results/unit/<name>.json")
    p.add_argument("--plus", default="", help="more options for every run")
    p.add_argument("--against", default="", help="compare the saved runs with those of another name, run nothing")
    p.add_argument("--quick", action="store_true", help="a few minutes instead of all")
    args = p.parse_args()
    args.name += "-quick" * args.quick
    path = OUT / f"{args.name}.json"
    rows, lock = json.loads(path.read_text()) if path.exists() else [], Lock()
    if args.against:
        table(json.loads((OUT / f"{args.against}.json").read_text()), rows)
        return
    done = {r["command"] for r in rows}
    left = [r for r in plan(args.seed, args.quick) if " ".join(r[2]) not in done and (not args.only or r[0] in args.only)]
    if args.list:
        print("\n".join(f"{g:14}{' '.join(c)}" for g, _, c in left))
        return

    def run(job):
        group, gpu, command = job
        start, env = time.time(), dict(os.environ, **({} if gpu else dict(OMP_NUM_THREADS="1")))
        out = subprocess.run([sys.executable, "-W", "ignore", str(HERE / command[0]), *command[1:], *args.plus.split()], capture_output=True, text=True, env=env)
        lines = out.stdout.strip().splitlines()
        row = dict(group=group, command=" ".join(command), plus=args.plus, seconds=round(time.time() - start))
        if out.returncode or not lines:
            print("FAILED", row["command"], out.stderr[-600:], flush=True)
            return False
        row["out"] = json.loads(lines[-1]) if lines[-1].startswith("{") else lines[-1]
        with lock:
            rows.append(row)
            path.write_text(json.dumps(rows, indent=1))
        print(row, flush=True)
        return True

    with ThreadPoolExecutor(1) as gpu, ThreadPoolExecutor(args.jobs) as cpu:
        good = [(gpu if j[1] else cpu).submit(run, j) for j in left]
    sys.exit(not all(g.result() for g in good))


if __name__ == "__main__":
    main()
