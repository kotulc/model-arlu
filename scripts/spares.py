"""Growing memory: copying spares, wired at random, added when the error stalls and dropped when unread.
One stream, one step at a time. A spare watches one random signal (an input or an earlier spare) and shows what that
showed a step ago; while the watched signal is blank, it keeps what it had. Spares learn nothing. One reader, a logistic
unit taught by the delta rule, answers from all signals.
Problems: now (no memory needed), noisy (the same, 10% of the truths flipped), delay (the input --delay steps ago),
last (the last cue, shown one step in 20), vote (the majority of three delays). Four more inputs are noise.
Rules: none (no spares), start (--cap spares from the start), add (never drop), drop (at every stall, those neither read
nor watched by a read one), paid (the same, but only once the error has fallen since spares were added), again (paid, and
with no room left and still no gain, the unread ones make place for new draws), trial (the one to use, no error floor):
 - a draw learns for one window and is judged over the next; those neither read nor watched by a read one go
 - read: the loss without it is higher by --sure standard errors; for a new one sqrt(2 ln tried), what luck reaches
 - a draw that brings nothing is followed by one twice as large, up to --cap; when that fails too, growth rests, each
   time for twice as many rounds, and from then on looks twice as long; any success starts again from --batch
Wiring: a spare watches any signal that no other spare watches yet, since two on one signal would be the same and split
the credit. --twins 1 lifts this; --chain is the chance to watch the spare added just before instead.
Usage: python spares.py [--problems ...] [--rules ...] [--seeds N] [--save FILE]; prints score / spares at the end
(trial: spares kept / carried on average over the last half). --flip: share of wrong truths while learning only."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np


INPUTS, WINDOW, FALL, FLOOR = 5, 200, 0.03, 0.05
PROBLEMS, RULES = ("now", "noisy", "delay", "last", "vote"), ("none", "start", "add", "drop", "paid", "again", "trial")


def stream(problem, steps, delay, g):
    """Inputs (steps, INPUTS) of -1, 0 (blank) or 1, and truths of 0, 1 or -1 (not asked)."""
    X = g.choice([-1, 1], (steps, INPUTS))
    if problem == "last":
        X[:, 0] *= g.random(steps) < 0.05
        seen = np.maximum.accumulate(np.where(X[:, 0] != 0, np.arange(steps), -1))
        return X, np.where((seen >= 0) & (X[:, 0] == 0), X[seen, 0] > 0, -1)
    back = dict(delay=[delay], vote=[1, delay // 2, delay]).get(problem, [0])
    y = (sum(np.roll(X[:, 0], d) for d in back) > 0).astype(int)
    y[:max(back)] = -1
    flip = (g.random(steps) < 0.1) & (problem == "noisy")
    return X, np.where(flip, 1 - y, y)


def needed(watch, read):
    """Spares that are read, or watched by a needed one (a spare only watches earlier signals)."""
    need = read.copy()
    for i in range(len(watch) - 1, -1, -1):
        if need[i] and watch[i] >= INPUTS:
            need[watch[i] - INPUTS] = True
    return need


def run(job):
    """Learn on one stream, then score a fresh one with learning off. Returns (share right, spares left, spares carried)."""
    args, problem, rule, seed = job
    g = np.random.default_rng(seed)
    watch, w = np.zeros(0, int), np.zeros(INPUTS + 1)  # weights: inputs, spares, then the bias
    held, worth, errors, before, best = np.zeros(0, int), np.zeros(0), [], np.inf, np.inf

    def add(n, most):
        nonlocal watch, w, held, worth
        for _ in range(min(n, most - len(watch))):
            n = INPUTS + len(watch)
            free = np.arange(n) if args.twins else np.setdiff1d(np.arange(n), watch)
            watch = np.append(watch, n - 1 if len(watch) and g.random() < args.chain else g.choice(free))
        new = len(watch) - len(held)
        held, worth = np.append(held, np.zeros(new, int)), np.append(worth, np.zeros(new))
        w = np.insert(w, len(w) - 1, np.zeros(new))

    def drop(read):
        nonlocal watch, w, held, worth
        need = needed(watch, read)
        place = np.append(np.arange(INPUTS), INPUTS + np.cumsum(need) - 1)
        watch, held, worth = place[watch[need]], held[need], worth[need]
        w = np.concatenate([w[:INPUTS], w[INPUTS:-1][need], w[-1:]])

    def step(x, last):
        """Spares copy what their signal showed a step ago; returns all signals now."""
        nonlocal held
        if len(watch):
            seen = np.append(last, held)[watch]
            held = np.where(seen != 0, seen, held)
        return np.concatenate([x, held, [1]])

    if rule == "start":
        add(args.cap, args.cap)
    X, Y = stream(problem, args.steps, args.delay, g)
    Y = np.where((g.random(args.steps) < args.flip) & (Y >= 0), 1 - Y, Y)
    size, window, rest, wait, seen, kept, carried = args.batch, args.window, 1, 0, 0, 0, []
    tried, gain = 0, np.zeros((2, 0))  # trial: spares tried, sums of each one's gain and its square
    last = np.zeros(INPUTS, int)
    for x, y in zip(X, Y):
        s = step(x, last)
        last = x
        if y < 0:
            continue
        z, sign = np.clip(w @ s, -30, 30), 2 * y - 1
        loss = np.log1p(np.exp(-sign * z))
        w = w + args.rate * (y - 1 / (1 + np.exp(-z))) * s / (s @ s)
        extra = np.log1p(np.exp(-sign * (z - (w * s)[INPUTS:-1]))) - loss  # what the loss gains from each spare
        worth += (extra - worth) / WINDOW
        carried.append(len(watch))
        if rule == "trial":
            seen += 1
            if seen > window:  # the reader has had one window to learn
                gain += np.stack([extra, extra ** 2])
            if seen < 2 * window:
                continue
            if len(watch) > kept:  # a draw was on trial
                n = window
                mean = gain[0] / n
                tried += len(watch) - kept
                bar = np.where(np.arange(len(watch)) < kept, args.sure, max(args.sure, np.sqrt(2 * np.log(tried))))
                read = mean > bar * np.sqrt((gain[1] / n - mean ** 2) / n + 1e-12)
                won = needed(watch, read)[kept:].any()
                drop(read)
                wait, rest = (0, 1) if won or size < args.cap else (rest, 2 * rest)
                window *= 1 if won or size < args.cap else 2
                size, kept = args.batch if won or size == args.cap else min(2 * size, args.cap), len(watch)
            else:
                wait -= 1
            if wait <= 0:
                add(size, args.cap + kept)
            seen, gain = 0, np.zeros((2, len(watch)))
            continue
        errors.append(loss)
        if len(errors) < WINDOW:
            continue
        now, errors = np.mean(errors), []
        if now < (1 - FALL) * before or rule in ("none", "start"):
            before = now
            continue
        before = np.inf  # the new spares get two windows before the next judgement
        if rule == "drop" or rule in ("paid", "again") and now < (1 - FALL) * best:
            drop(worth > args.worth)
        elif rule == "again" and len(watch) == args.cap and now > FLOOR:
            drop(worth > args.worth)
        best = min(best, now)
        if now > FLOOR:
            add(args.batch, args.cap)
    X, Y = stream(problem, 2000, args.delay, g)
    held, last, right = np.zeros_like(held), np.zeros(INPUTS, int), []
    for x, y in zip(X, Y):
        right += [((w @ step(x, last)) > 0) == y] if y >= 0 else []
        last = x
    left = kept if rule == "trial" else len(watch)
    return float(np.mean(right)), left, float(np.mean(carried[len(carried) // 2:]))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--problems", nargs="*", default=PROBLEMS, choices=PROBLEMS)
    p.add_argument("--rules", nargs="*", default=RULES, choices=RULES)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--first", type=int, default=0, help="the first seed")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--delay", type=int, default=6)
    p.add_argument("--cap", type=int, default=64, help="most spares")
    p.add_argument("--batch", type=int, default=8, help="spares added at a stall")
    p.add_argument("--chain", type=float, default=0.0, help="chance to watch the spare added just before")
    p.add_argument("--twins", type=int, default=0, help="1: several spares may watch one signal")
    p.add_argument("--rate", type=float, default=0.2, help="the reader's step, as a share of a full correction")
    p.add_argument("--worth", type=float, default=0.01, help="read: the loss rises by this much without it")
    p.add_argument("--window", type=int, default=400, help="trial: steps to learn, then as many to judge, at first")
    p.add_argument("--sure", type=float, default=2.0, help="trial: standard errors a kept spare must gain")
    p.add_argument("--flip", type=float, default=0.0, help="share of truths that are wrong while learning")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--save", default="")
    args = p.parse_args()
    jobs = [(args, q, r, args.first + s) for r in args.rules for q in args.problems for s in range(args.seeds)]
    with ProcessPoolExecutor(args.jobs) as pool:
        out = list(pool.map(run, jobs))
    rows = [dict(rule=r, problem=q, seed=s, score=a, spares=n, carried=m) for (_, q, r, s), (a, n, m) in zip(jobs, out)]
    print("mean score, seeds at 0.95 or more, mean spares left/carried\n" + " " * 6 + "".join(f"{q:>20}" for q in args.problems))
    for r in args.rules:
        cells = [[v for v in rows if (v["rule"], v["problem"]) == (r, q)] for q in args.problems]
        print(f"{r:6}" + "".join(f"{np.mean([v['score'] for v in c]):6.2f} {sum(v['score'] >= 0.95 for v in c)}/{len(c)}"
            f"{np.mean([v['spares'] for v in c]):5.0f}/{np.mean([v['carried'] for v in c]):<3.0f} " for c in cells), flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(options={k: v for k, v in vars(args).items() if k not in ("jobs", "save")}, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
