"""One population meets one problem after another, without notice: what should it keep, and how is it
reused?

A life is a stream of PHASES random problems on the same four inputs: new skills, random combinations of
two earlier problems (which may be combinations themselves), and problems that return.
CIRCUITS circuits learn all the time (scripts/fast.py); the one with the least recent error answers.
- keep: when the best circuit is good enough and no copy is, a frozen copy is kept. It may answer too.
- read: half of the learning circuits can read the copies' answers as further inputs.
- recruit: every EVERY steps the worst circuit that is still wrong starts anew, at random or as a
  trainable copy of the kept one that errs least at present ("fitting").

Scores: whether the answering circuit passes fresh tests, running freely without the truth, after
START steps of a problem (early) and at its end (passed).

Usage: python scripts/life.py [ways|parts|long] [WORKERS] -> results/estimator/life-<STUDY>.json
"""
import json
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np
from numba import njit

from runs import ROOT, SIGMA, lower_priority
from problems import INPUTS, SKIP, answers, bits, combine, signals, skill, tests

from fast import TOL, answer, correct, create, draw, renew, rested


CIRCUITS, EVERY, GRACE, STEPS = 8, 300, 1500, 6000
START, SLOW = 1000, 0.002  # steps until the early test; rate of the error that decides what is kept
BEST = dict(keep=True, read=1.0, recruit=1)  # read: chance that a reading cell reads a copy
OLD = dict(keep=False, read=0.0, recruit=1, signs=False, renewal=0)
STUDIES = {  # ways, lives, problems per life, first seed
    "ways": ({"old cell rules": OLD, "new cell rules": dict(BEST, keep=False, read=0.0),
        "+ keep": dict(BEST, read=0.0), "+ keep and read": BEST,
        "recruits: none": dict(BEST, recruit=0), "recruits: fitting copies": dict(BEST, recruit=2)},
        60, 20, 5100),
    "parts": ({"all parts": BEST, "no sign of use": dict(BEST, signs=False),
        "no renewal": dict(BEST, renewal=0), "neither": dict(BEST, signs=False, renewal=0),
        "every circuit reads": dict(BEST, readers=1), "reads half the copies": dict(BEST, read=0.5),
        "reads few copies": dict(BEST, read=0.1), "room for 6": dict(BEST, room=6),
        "room for 12": dict(BEST, room=12), "4 circuits": dict(BEST, circuits=4),
        "16 circuits": dict(BEST, circuits=16)}, 60, 20, 6100),
    "long": ({"new cell rules": dict(BEST, keep=False, read=0.0), "+ keep": dict(BEST, read=0.0,
        room=60), "+ keep and read": dict(BEST, room=60), "room for 12": dict(BEST, room=12),
        "room for 24": dict(BEST, room=24)}, 20, 60, 7100)}


@njit(cache=True)
def live(X, T, Xt, Tt, steps, seed, keep, read, recruit, signs, renewal, room, circuits, readers):
    """One life. Per step who answered; per phase whether the tests Xt, Tt (phases, tests, steps, ...)
    are passed early (after START steps) and at the end; the number of copies."""
    np.random.seed(seed)
    M, n = circuits, X.shape[1]
    C = n + room
    c, kept, x = create(M + room, C), 0, np.zeros(C)
    chance, age, slow = np.zeros((M, C)), np.zeros(M), np.ones(M)  # slow: error over ~500 steps
    chance[:, :n] = 1.0
    for m in range(M):
        draw(c, m, chance[m])
    who, early, passed = np.zeros(len(X), np.int64), np.zeros(len(Xt), np.bool_), np.zeros(len(Xt), np.bool_)
    for t in range(len(X)):
        # Copies answer first, in the order they were kept: later ones may read earlier ones
        x[:n] = X[t]
        for k in range(kept):
            x[n + k] = answer(c, M + k, t, x)
        lead = -1
        for m in range(M + kept):
            if m < M:
                answer(c, m, t, x)
            if (m >= M or age[m] >= GRACE or t < GRACE) and (lead < 0 or c.error[m] < c.error[lead]):
                lead = m
        who[t] = lead
        for m in range(M):
            e = T[t] - c.z[m, t % c.z.shape[1], 0]
            slow[m] += SLOW * (e * e - slow[m])
            correct(c, m, t, T[t], signs)
            age[m] += 1
            if renewal and (t + 1) % renewal == 0:
                renew(c, m, chance[m])
        for k in range(M, M + kept):
            e = T[t] - c.z[k, t % c.z.shape[1], 0]
            c.error[k] += 0.01 * (e * e - c.error[k])

        if (t + 1) % EVERY == 0:
            # Keep the best, if it is good enough and no copy is
            best = slow.argmin()
            good = c.error[M:M + kept].min() < TOL ** 2 if kept else False
            if keep and kept < room and slow[best] < TOL ** 2 and not good:
                copy(c, best, M + kept)
                kept += 1
                for m in range(0, M, readers):
                    chance[m, n:n + kept] = read

            # The worst that had its chance starts anew
            worst = -1
            for m in range(M):
                if age[m] > GRACE and c.error[m] > TOL ** 2 and (
                        worst < 0 or c.error[m] > c.error[worst]):
                    worst = m
            if recruit and worst >= 0:
                fit = M + c.error[M:M + kept].argmin() if kept else 0
                draw(c, worst, chance[worst])
                if recruit == 2 and kept:
                    copy(c, fit, worst)
                    c.born[worst], c.error[worst] = 0, 1.0
                age[worst], slow[worst] = 0, 1.0
        if (t + 1) % steps in (START, 0):  # tests run freely, without the truth
            p = t // steps
            ok = solves(c, Xt[p], Tt[p], c.error[:M + kept].argmin(), M, kept)
            if (t + 1) % steps:
                early[p] = ok
            else:
                passed[p] = ok
    return who, early, passed, kept


@njit(cache=True)
def copy(c, m, to):
    """Circuit `to` becomes a copy of circuit m."""
    for v in (c.w, c.reads, c.z):
        v[to] = v[m]
    for v in (c.b, c.ear, c.use, c.memory, c.last):
        v[to] = v[m]
    for v in (c.delay, c.born):
        v[to] = v[m]
    c.mask[to], c.error[to] = c.mask[m], c.error[m]


@njit(cache=True)
def solves(c, Xt, Tt, lead, M, kept):
    """Whether circuit `lead`, not learning and fed by the copies, answers all tests right."""
    n, x = Xt.shape[2], np.zeros(c.last.shape[1])
    for s in range(len(Xt)):
        r = rested(c)
        for t in range(Xt.shape[1]):
            x[:n] = Xt[s, t]
            for k in range(kept):
                x[n + k] = answer(r, M + k, t, x)
            z = x[n + lead - M] if lead >= M else answer(r, lead, t, x)
            if t >= SKIP and abs(z - Tt[s, t]) >= 0.5:
                return False
    return True


def plot(phases, seed):
    """The problems of one life: kinds, stream, and tests."""
    rng, known, kinds, X, T, Xt, Tt = np.random.default_rng(seed), [], [], [], [], [], []
    for k in range(phases):
        kind = "new" if k < 3 else str(rng.choice(["new", "combined", "returns"], p=[0.3, 0.4, 0.3]))
        if kind == "returns":
            p = known[rng.integers(len(known) - 1)]
        while kind != "returns":
            some = rng.choice(len(known), 2, replace=False) if kind == "combined" else []
            p = combine(*(known[i] for i in some), rng) if len(some) else skill(rng)
            if 0.2 < answers(p, bits(400, rng)).mean() < 0.8:
                known.append(p)
                break
        x, xt = bits(STEPS, rng), tests(rng)
        kinds.append(kind)
        X.append(x), T.append(answers(p, x)), Xt.append(xt)
        Tt.append(np.stack([answers(p, v) for v in xt]))
    X = signals(np.concatenate(X))
    return kinds, X + SIGMA * rng.standard_normal(X.shape), *(signals(v) for v in (
        np.concatenate(T), np.stack(Xt), np.stack(Tt)))


def job(args):
    """One life in one way: scores per phase."""
    study, name, seed = args
    ways, _, phases, _ = STUDIES[study]
    way = dict(signs=True, renewal=250, room=24, circuits=CIRCUITS, readers=2) | ways[name]
    kinds, X, T, Xt, Tt = plot(phases, seed)
    who, early, passed, kept = live(X, T, Xt, Tt, STEPS, seed, **way)
    return dict(name=name, seed=seed, kinds=kinds, early=early.astype(int).tolist(),
        passed=passed.astype(int).tolist(), kept=int(kept),
        copies=(who >= way["circuits"]).reshape(phases, STEPS).mean(1).round(3).tolist())


def main():
    """Every way through the same lives, in parallel."""
    study = sys.argv[1] if len(sys.argv) > 1 else "ways"
    ways, lives, _, first = STUDIES[study]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 10, initializer=lower_priority) as pool:
        rows = pool.map(job, product([study], ways, range(first, first + lives)), chunksize=1)
    (ROOT / "results" / "estimator" / f"life-{study}.json").write_text(json.dumps(rows) + "\n")
    groups = ("new", "combined", "returns", "all")
    print(f"{'passed early; at the end':34}", *(f"{g:>12}" for g in groups), "  copies")
    for name in ways:
        some, cells = [r for r in rows if r["name"] == name], []
        for g in groups:  # the first three problems are always new
            v = [[r[k][p] for k in ("early", "passed")] for r in some
                for p in range(3, len(r["kinds"])) if g in ("all", r["kinds"][p])]
            cells.append("{:.2f} {:.2f}".format(*np.mean(v, 0)))
        print(f"{name:34}", *(f"{v:>12}" for v in cells), f"{np.mean([r['kept'] for r in some]):7.1f}")


if __name__ == "__main__":
    main()
