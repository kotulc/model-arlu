"""Every score of the unit from one command: scenes one at a time on the GPU while puzzles and memory streams share the CPU.
Each finished run is saved with its command to results/unit/baseline.json, and skipped next time, so it can be stopped at will.
Usage: python scripts/baseline.py [--seed S] [--jobs J] [--only shapes graphs ...] [--list]
Seeds default to ones not used while building the unit. To compare a change on the same runs: --name tally --plus "--same 1 --tally 1"
saves to results/unit/tally.json; --against baseline prints both side by side."""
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
STATIC = ("logic", "rule", "match", "asked", "reach", "majority", "end", "far")
TIMED = ("move", "toggle", "recall", "delay", "last", "vote")
SCENE = ["--even", "1", "--pace", "0"]  # the scene setting
FREE = ["--grow", "0", "--copies", "0", "--make"]  # nothing on trial: values made from the start (1) or never (0)


def plan(seed):
    """(group, on the GPU, command) of every run."""
    runs = []
    for s in (seed, seed + 100):
        s = ["--seed", str(s)]
        runs += [("shapes", True, ["unit.py", "--steps", "900", *s]), ("graphs", True, ["graphs.py", "unit", "--steps", "900", *s]),
            ("scene setting", True, ["unit.py", "--steps", "900", *SCENE, *s]), ("video", True, ["video.py", "unit", *s])]
    runs += [("video making", True, ["video.py", "unit", *SCENE, *FREE, m, "--seed", str(seed)]) for m in "01"]
    for task in ("hold", "delay5", "recall", "again"):
        runs += [("streams", False, ["streams.py", "unit", "--task", task, "--steps", "900", "--seed", str(seed + 100 * k)])
            for k in range(3)]
    for names, steps in ((STATIC, "3000"), (TIMED, "1500")):
        for name in names:
            runs += [("puzzles", False, ["riddles.py", "--jobs", "1", "--seeds", "1", "--puzzles", name, "--steps", steps, "--first",
                str(seed + k)]) for k in range(12 if name == "reach" else 3)]
    return runs


def scores(row):
    """The numbers of a run worth comparing."""
    out = row["out"]
    if isinstance(out, str):
        made_up = {"made_up": float(out.split("made up: [")[1].rstrip("]"))} if "made up" in out else {}  # answers without a question
        return dict(score=float(out.split()[1]), **made_up)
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
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="CPU runs at once, one thread each")
    p.add_argument("--only", nargs="*", default=[], help="groups to run")
    p.add_argument("--list", action="store_true", help="show the runs that are left, run nothing")
    p.add_argument("--name", default="baseline", help="results/unit/<name>.json")
    p.add_argument("--plus", default="", help="more options for every run")
    p.add_argument("--against", default="", help="compare the saved runs with those of another name, run nothing")
    args = p.parse_args()
    path = OUT / f"{args.name}.json"
    rows, lock = json.loads(path.read_text()) if path.exists() else [], Lock()
    if args.against:
        table(json.loads((OUT / f"{args.against}.json").read_text()), rows)
        return
    done = {r["command"] for r in rows}
    left = [r for r in plan(args.seed) if " ".join(r[2]) not in done and (not args.only or r[0] in args.only)]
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
