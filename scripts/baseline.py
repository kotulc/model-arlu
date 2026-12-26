"""Every score of the unit from one command: scenes one at a time on the GPU while puzzles and memory streams share the CPU.
Each finished run is saved with its command to results/unit/baseline.json, and skipped next time, so it can be stopped at will.
Usage: python scripts/baseline.py [--seed S] [--jobs J] [--only shapes graphs ...] [--list]
Seeds default to ones not used while building the unit."""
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
OUT = HERE.parent / "results" / "unit" / "baseline.json"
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


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="CPU runs at once, one thread each")
    p.add_argument("--only", nargs="*", default=[], help="groups to run")
    p.add_argument("--list", action="store_true", help="show the runs that are left, run nothing")
    args = p.parse_args()
    rows, lock = json.loads(OUT.read_text()) if OUT.exists() else [], Lock()
    done = {r["command"] for r in rows}
    left = [r for r in plan(args.seed) if " ".join(r[2]) not in done and (not args.only or r[0] in args.only)]
    if args.list:
        print("\n".join(f"{g:14}{' '.join(c)}" for g, _, c in left))
        return

    def run(job):
        group, gpu, command = job
        start, env = time.time(), dict(os.environ, **({} if gpu else dict(OMP_NUM_THREADS="1")))
        out = subprocess.run([sys.executable, "-W", "ignore", str(HERE / command[0]), *command[1:]], capture_output=True, text=True, env=env)
        lines = out.stdout.strip().splitlines()
        row = dict(group=group, command=" ".join(command), seconds=round(time.time() - start))
        if out.returncode or not lines:
            print("FAILED", row["command"], out.stderr[-600:], flush=True)
            return False
        row["out"] = json.loads(lines[-1]) if lines[-1].startswith("{") else lines[-1]
        with lock:
            rows.append(row)
            OUT.write_text(json.dumps(rows, indent=1))
        print(row, flush=True)
        return True

    with ThreadPoolExecutor(1) as gpu, ThreadPoolExecutor(args.jobs) as cpu:
        good = [(gpu if j[1] else cpu).submit(run, j) for j in left]
    sys.exit(not all(g.result() for g in good))


if __name__ == "__main__":
    main()
