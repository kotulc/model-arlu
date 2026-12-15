"""One recipe for any problem: make too many random circuits, keep the ones that predict.

Crowds of scripts/crowd.py with the same bounds everywhere; circuits are judged by recent squared
error alone. Studies:
- puzzles: the twelve of scripts/grow.py. Each start makes CROWD circuits on one stream and drops the
  worst every EVERY steps until KEEP remain; the best answers. (Dropped circuits are still
  simulated, for the comparisons, but can't be chosen.)
- catch: paddle and ball under random actions, as many circuits per channel. Scores: the paddle
  exactly right after a move; the ball located 4 imagined steps ahead.
- change: five puzzles on the same two inputs follow one another without notice (PHASES of them).
  Pruning to 4 or to 8, or to 8 with recruits: then every EVERY steps the worst circuit older than
  GRACE steps starts anew.

Usage: python scripts/prune.py [STUDY] [WORKERS] -> results/estimator/prune-<STUDY>.json
"""
import json
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np
import torch

import grow  # noqa: F401 (adds its puzzles to memory.TASKS)
import memory
from circuits import ROOT, SIGMA, lower_priority
from memory import LENGTH, SKIP, TESTS, stream

from crowd import Crowd
from envs import Catch


STARTS, CROWD, KEEP, EVERY, SEED = 10, 24, 4, 300, 501
STEPS, GRID_STEPS = 12000, 8000
PHASES, PHASE, GRACE = 6, 5000, 1500
WORLD = ("hold", "xor", "store", "toggle", "count 3")  # puzzles with two inputs
WAYS = {"prune to 4": (4, False), "prune to 8": (8, False), "recruit": (8, True)}


def signals(V):
    """Values (length, count, n) of one sequence as one-pixel frames (length, n, 1, 1)."""
    return V.float()[:, 0, :, None, None]


def solved(crowd, X, T):
    """Which circuits answer every test sequence, X and T (length, tests, n), right."""
    M, B = len(crowd.out), X.shape[1]
    i, ok = torch.arange(M).repeat_interleave(B), torch.ones(M * B, dtype=torch.bool)
    last, a = torch.zeros(M * B, *crowd.memory.shape[1:]), torch.zeros(M * B, dtype=torch.long)
    for t, (x, y) in enumerate(zip(X.float(), T.float())):
        z, last = crowd.predict(x.repeat(M, 1)[..., None, None], a, i, last)
        if t >= SKIP:
            ok &= (z[:, 0, 0] - y.repeat(M, 1)[:, 0]).abs() < 0.5
    return ok.reshape(M, B).all(1)


def chosen(ok, score):
    """Share of starts right when the circuit with the least error (starts, circuits) answers."""
    return float(ok[torch.arange(len(ok)), score.argmin(1)].float().mean())


def puzzles(task, seed, **rules):
    """Shares of starts that solve one puzzle, with `rules` for the circuits."""
    rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    (X, T), test = stream(task, STEPS, 1, rng), tuple(stream(task, LENGTH, TESTS, rng))
    n, live = X.shape[-1], torch.ones(STARTS, CROWD, dtype=torch.bool)
    crowd = Crowd((n, 1, 1), [0] * live.numel(), side=1, gen=gen, **rules)
    for t, (x, y) in enumerate(zip(signals(X), signals(T)), 1):
        crowd.learn(x + SIGMA * torch.randn(x.shape, generator=gen), 0, y)
        if t % EVERY == 0 and live[0].sum() > KEEP:
            worst = torch.where(live, crowd.score().reshape(live.shape), -1.0).argmax(1)
            live[torch.arange(STARTS), worst] = False
    ok, score = solved(crowd, *test).reshape(live.shape), crowd.score().reshape(live.shape)
    return dict(one=float(ok.float().mean()), best8=chosen(ok[:, :8], score[:, :8]),
        pruned=chosen(ok, torch.where(live, score, torch.inf)), any=float(ok.any(1).float().mean()))


def catch(_, seed, **rules):
    """Paddle and ball predictions of the best circuits over the last fifth of a run."""
    env, rng = Catch(seed), np.random.default_rng(seed)
    crowd = Crowd(env.shape, [m % 2 for m in range(2 * CROWD)], env.actions,
        gen=torch.Generator().manual_seed(seed), **rules)
    frame = lambda o: (2 * o - 1).float().reshape(env.shape)
    x, paddle, ball = frame(env.reset()), [], []
    for t in range(1, GRID_STEPS + 1):
        a = int(rng.integers(env.actions))
        y = frame(env.step(a)[0])
        crowd.learn(x, a, y)
        x = y
        if t % EVERY == 0 and len(crowd.out) > 2 * KEEP:
            score = crowd.score()
            drop = [torch.where(crowd.out == c, score, -1.0).argmax() for c in (0, 1)]
            crowd.keep(torch.tensor([m for m in range(len(score)) if m not in drop]))
        if t > GRID_STEPS * 0.8 and env.by == 2:
            z, last, lead = x[None], crowd.memory[crowd.best()], crowd.best()
            for d in range(4):
                z, last = crowd.predict(z.expand(2, -1, -1, -1), torch.full((2,), a), lead, last)
                if not d:  # the paddle after one more move like the last
                    at = int(np.clip(env.paddle + a - 1, 0, env.W - 1))
                    want = (torch.arange(env.W) - at).abs() <= 1
                    paddle.append(bool(((z[0, -1] > 0) == want).all()))
                z = z[None]
            ball.append((int(z[0, 1].argmax()), env.by, env.bx, env.vx))
    return dict(paddle=float(np.mean(paddle)), ball=float(np.mean([p == land(*at)
        for p, *at in ball])))


def land(y, x, v, steps=4):
    """Pixel of catch's ball, at row y and column x with drift v, some steps later."""
    for _ in range(steps):
        v = v if 0 <= x + v < Catch.W else -v
        x += v
    return (y + steps) * Catch.W + x


def change(way, seed):
    """Shares of starts right halfway through and at the end of every phase."""
    (keep, recruits), gen = WAYS[way], torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    live, order, out = torch.ones(8, CROWD, dtype=torch.bool), [], []
    crowd, starts = Crowd((2, 1, 1), [0] * live.numel(), side=1, gen=gen), torch.arange(8)
    for _ in range(PHASES):
        order.append(str(rng.choice([p for p in WORLD if p not in order[-1:]])))
        (X, T), test = stream(order[-1], PHASE, 1, rng), tuple(stream(order[-1], LENGTH, TESTS,
            rng))
        for t, (x, y) in enumerate(zip(signals(X), signals(T)), 1):
            crowd.learn(x + SIGMA * torch.randn(x.shape, generator=gen), 0, y)
            score, old = (v.reshape(live.shape) for v in (crowd.score(), crowd.age > GRACE))
            if t % EVERY == 0 and live[0].sum() > keep:
                live[starts, torch.where(live, score, -1.0).argmax(1)] = False
            elif t % EVERY == 0 and recruits:
                some = (live & old).sum(1) > 1  # never the only experienced one
                worst = torch.where(live & old, score, -1.0).argmax(1)
                crowd.draw((starts * CROWD + worst)[some])
            if t % (PHASE // 2) == 0:
                ok = solved(crowd, *test).reshape(live.shape)
                out.append(chosen(ok, torch.where(live, score + 1e6 * ~old, torch.inf)))
    return dict(order=order, middle=out[::2], end=out[1::2])


STUDIES = {"puzzles": (puzzles, list(memory.TASKS), 1), "catch": (catch, ["both"], 10),
    "change": (change, list(WAYS), 10)}  # what to run, on what, and on how many seeds


@torch.inference_mode()
def job(args):
    """One run of a study."""
    study, name, seed = args
    torch.set_num_threads(1)
    return dict(name=name, seed=seed) | STUDIES[study][0](name, seed)


def main():
    """Every run of a study in parallel, and the mean per condition."""
    study = sys.argv[1] if len(sys.argv) > 1 else "puzzles"
    _, names, seeds = STUDIES[study]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 10, initializer=lower_priority) as pool:
        rows = pool.map(job, list(product([study], names, range(SEED, SEED + seeds))), chunksize=1)
    (ROOT / "results" / "estimator" / f"prune-{study}.json").write_text(json.dumps(rows) + "\n")
    keys = [k for k in rows[0] if k not in ("name", "seed", "order")]
    for name in names + (["all"] if len(names) > 3 else []):
        some = [r for r in rows if name in (r["name"], "all")]
        print(f"{name:11}", *(f"{k} {np.mean([r[k] for r in some]):.2f} (worst "
            f"{np.min([np.mean(r[k]) for r in some]):.2f})" for k in keys))


if __name__ == "__main__":
    main()
