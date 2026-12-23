"""The cross-domain suite: rapid screens of the flow medium on nine domains, run in parallel, one table.
Every change to the medium is judged on all of them. Domains: scenes (moving shapes), graphs (discs on a
random graph), video (Moving MNIST), digits (MNIST as coloring), cora (citation node classes); on the CPU,
streams (streams.py): hold, delay5 and recall need memory beyond --slots, again tests what is kept.
Usage: python suite.py [--baselines] [--name N] [--jobs J] [-- medium options, e.g. --talk 8]
Baselines (backprop and simple rules at the same budgets) are run with --baselines and kept in
results/suite/baselines.json; their rows are shown beside the medium's."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "results" / "suite"

# Domain: (script, the medium's quick screen, baselines at the same budget, scores shown)
DOMAINS = {
    "scenes": ("flow.py", ["--steps", "300"], [], ["k1", "k4", "k8"]),
    "graphs": ("graphs.py", ["flow", "--steps", "300"], [["mpnn", "--steps", "300"]], ["k1", "k4", "k8"]),
    "video": ("video.py", ["flow", "--steps", "150"], [["convlstm", "--updates", "300"], ["copy"], ["blank"]],
        ["mse1", "mse10", "hit1", "hit5"]),
    "digits": ("digits.py", ["flow", "--steps", "200", "--tests", "2000"],
        [["logistic", "--steps", "200", "--tests", "2000"], ["mlp", "--steps", "200", "--tests", "2000"]], ["acc"]),
    "cora": ("cora.py", ["flow"], [["gcn"], ["mlp"], ["prop"]], ["acc"]),
    **{task: ("streams.py", ["flow", "--task", task], [[k, "--task", task] for k in ("gru", "window")], keys)
        for task, keys in (("hold", ["acc"]), ("delay5", ["acc"]), ("recall", ["acc"]),
            ("again", ["first", "kept", "new", "back", "both"]))},
}


def launch(script, args):
    """Start one screen at below-normal priority; its last line is a JSON row."""
    flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    return subprocess.Popen([sys.executable, str(HERE / script)] + args, cwd=HERE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, creationflags=flags)


def run(jobs, limit):
    """Run (label, script, args) jobs, at most `limit` at once; returns label -> JSON row (or error text)."""
    rows, queue, live = {}, list(jobs), []
    while queue or live:
        while queue and len(live) < limit:
            label, script, args = queue.pop(0)
            live.append((label, launch(script, args)))
        for item in list(live):
            label, proc = item
            if proc.poll() is None:
                continue
            text = proc.stdout.read().strip().splitlines()
            try:
                rows[label] = json.loads(text[-1])
            except (IndexError, json.JSONDecodeError):
                rows[label] = dict(error=(text[-1] if text else "no output")[:80])
            print(f"  {label}: {rows[label]}", file=sys.stderr, flush=True)
            live.remove(item)
        time.sleep(1)
    return rows


def table(rows, base):
    """One line per domain: the medium's scores, then each baseline's."""
    for name, (_, _, _, keys) in DOMAINS.items():
        line = [f"{name:7}"]
        for label, row in [("flow", rows.get(name, {}))] + [(k, v) for k, v in base.items() if k.startswith(name)]:
            tag = label if label == "flow" else label.split(":")[1]
            vals = " ".join(f"{k} {row[k]}" for k in keys if k in row) or row.get("error", "-")
            line.append(f"{tag}: {vals}")
        print("  |  ".join(line), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--baselines", action="store_true", help="also run the baselines and keep them")
    p.add_argument("--name", default="", help="save the medium's rows to results/suite/<name>.json")
    p.add_argument("--jobs", type=int, default=1, help="screens at once (the GPU faults with several)")
    p.add_argument("--only", nargs="*", default=list(DOMAINS), help="domains to run")
    args, extra = p.parse_known_args()
    extra = [a for a in extra if a != "--"]
    start = time.time()
    jobs = [(name, DOMAINS[name][0], DOMAINS[name][1] + extra) for name in args.only]
    if args.baselines:
        jobs += [(f"{name}:{b[0]}", DOMAINS[name][0], b) for name in args.only for b in DOMAINS[name][2]]
    rows = run(jobs, args.jobs)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "baselines.json"
    base = json.loads(path.read_text()) if path.exists() else {}
    if args.baselines:
        base.update({k: v for k, v in rows.items() if ":" in k})
        path.write_text(json.dumps(base, indent=1))
    table(rows, base)
    print(f"({time.time() - start:.0f}s, medium options: {' '.join(extra) or 'defaults'})")
    if args.name:
        mine = {k: v for k, v in rows.items() if ":" not in k}
        (OUT / f"{args.name}.json").write_text(json.dumps(dict(options=extra, rows=mine), indent=1))


if __name__ == "__main__":
    main()
