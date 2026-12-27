"""How soon can growth judge a part with one run? A small check of two judging rules for flow.Trial, standard library only.
One stream, one logistic reader taught by the delta rule, a chain of copies on trial by the schedule of flow.Trial. Each step a
coin decides whether the copies on trial are read while learning. Truths are wrong at a rate that drifts between 0 and
--flip, so some stretches are harder than others.
Tasks: now (the input itself, no copy needed), delay (the input 3 steps ago, needs 3 copies).
Rules, how the errors with and without the part are compared:
 - turns: steps with the part against steps without it, as flow.Trial does
 - pairs: both on the same step, whichever of them learns
Usage: python scripts/one_run.py [--seeds N] [--steps N]; prints how often it grew right, copies kept, and the median step."""
import argparse
import math
import random


NEED = dict(now=0, delay=3)
MOST, INPUTS = 6, 3


def noise(v):
    """Squared standard error of the mean."""
    m = sum(v) / len(v)
    return sum((x - m) ** 2 for x in v) / max(len(v) - 1, 1) / len(v)


def run(task, rule, seed, args):
    """Returns the copies kept and the step of the last change."""
    g = random.Random(seed)
    w, past = [0.0] * (INPUTS + MOST + 1), [0] * (MOST + 1)
    kept, extra, now, paid, seen, last = 0, 1, args.span, False, [], 0
    t = 0
    for step in range(args.steps):
        x = [g.choice((-1, 1)) for _ in range(INPUTS)]
        past = [x[0]] + past[:-1]
        y = past[NEED[task]] > 0
        if g.random() < args.flip * (1 + math.sin(step / 150 + seed)) / 2:
            y = not y
        on = g.random() < 0.5

        def ask(n):
            s = x + [c if i < n else 0 for i, c in enumerate(past[1:])] + [1]
            z = max(-30, min(30, sum(a * b for a, b in zip(w, s))))
            p = 1 / (1 + math.exp(-z))
            return s, p, -math.log(p if y else 1 - p)

        pair = {True: ask(kept + extra), False: ask(kept)}
        s, p, err = pair[on]
        rate = args.rate * (y - p) / sum(a * a for a in s)
        w = [a + rate * b for a, b in zip(w, s)]
        t += 1
        if t > now // 2:
            seen.append((on, err, pair[False][2] - pair[True][2]))
        if t < now or not extra:
            continue
        if rule == "pairs":
            v = [d for *_, d in seen]
            less, sure = sum(v) / len(v), math.sqrt(noise(v))
        else:
            a, b = [e for o, e, _ in seen if o], [e for o, e, _ in seen if not o]
            less = sum(b) / len(b) - sum(a) / len(a) if a and b else 0
            sure = math.sqrt(noise(a) + noise(b)) if a and b else 0
        t, seen = 0, []
        if less > 2 * sure and not paid:
            paid = True
        elif less > 2 * sure:
            kept, extra, now, paid, last = kept + extra, 1, args.span, False, step + 1
        else:
            paid = False
            extra, now = (2 * extra, now) if kept + extra < MOST else (1, 2 * now)
        extra = min(extra, MOST - kept)
    return kept, last


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=40)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--span", type=int, default=50)
    p.add_argument("--rate", type=float, default=0.5)
    p.add_argument("--flip", type=float, default=0.3)
    args = p.parse_args()
    for task, need in NEED.items():
        for rule in ("turns", "pairs"):
            out = [run(task, rule, s, args) for s in range(args.seeds)]
            good = [last for kept, last in out if (kept >= need if need else kept == 0)]
            when = f", median step {sorted(good)[len(good) // 2]}" if need and good else ""
            print(f"{task:6}{rule:6} right {len(good)}/{args.seeds}, copies kept {sum(k for k, _ in out) / len(out):.1f}{when}", flush=True)


if __name__ == "__main__":
    main()
