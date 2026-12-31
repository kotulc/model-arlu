"""One model (mind.py) in every world: the tiny worlds (worlds.py), small pixel games (games.py) and Atari (atari.py). Only the adapter
that lists which inputs are on differs (adapters.py, cells.py). Every life is a model of its own, learning from one stream.
Usage: python live.py [--in tiny] [--in games] [--in Pong Boxing ...] [--in atari] [--seeds LIVES] [--steps N] [--<trait> v]"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from adapters import Grid, Signals, Things
from atari_scores import SCORES as ATARI
from cells import Cells, CellThings
from games import GAMES, SCORES
from mind import Mind
from worlds import ACTIONS, DEEP, INPUTS, WORLDS, World

TINY = WORLDS | DEEP


def run(job):
    args, name, seed = job
    torch.set_num_threads(1)
    gen, start = torch.Generator().manual_seed(seed), time.time()
    atari = name in ATARI
    if atari:
        from atari import Atari
        world = Atari(re.sub("(?<=.)([A-Z])", r"_\1", name).lower(), 1, gen, args.cells, args.colors, args.sticky)
    else:
        world = World(name, 1, gen) if name in TINY else GAMES[name](1, gen)
    first = world.see()[0].numpy()
    kinds, size = len(first) + (atari and args.any), first.shape[-1]
    if name in TINY:
        sense = Signals(INPUTS, args.twos)
    elif not args.cell:
        sense = (Things if atari and args.things else Grid)(kinds, size, args.near)
    elif atari:
        sense = CellThings(kinds, size, args.near, args.cell, args.deep, args.place, args.rough)
    else:
        sense = Cells(kinds, size, args.near, args.talk)
    life = Mind(args, sense.D, ACTIONS if name in TINY else world.actions, seed)
    anything = lambda f: np.concatenate([f, f.any(0, keepdims=True)]) if atari and args.any else f  # one more kind: whatever its color
    adapt = lambda f: sense(f if name in TINY else anything(f > 0))

    def go(act):
        new, r = world.step(torch.tensor([act]))
        return adapt(new[0].numpy()), float(r[0]), bool(args.over and atari and world.lost[0])

    now, got = (adapt(first), 0.0, False), np.zeros(args.steps)
    for t in range(args.steps):
        now = go(life.step(*now))
        got[t] = now[1]
    row = dict(world=name, seed=seed, grown=len(life.grown), deepest=max(map(len, life.made.values()), default=1), rate=[float(q.mean()) for q in np.array_split(got, 4)])
    row['first'] = int(np.flatnonzero(got > 0)[0]) if (got > 0).any() else args.steps
    if atari:  # the test: whole games, nothing learned, 1 move in 1000 at random
        idx, row["games"] = now[0], [int(v) for v in world.games[0]]
        world.restart()
        for t in range(args.test):
            act = life.test(idx)
            idx, _, _ = go(act if life.rng.random() > 0.001 else int(life.rng.integers(world.actions)))
            if len(world.games[0]) >= args.rounds:
                break
        row["test"] = [int(v) for v in world.games[0]] or [int(world.points[0])]
    low, high = ATARI[name][:2] if atari else (0, world.best) if name in TINY else SCORES[name]
    row["score"] = [((np.mean(row["test"]) if atari else q) - low) / (high - low) for q in row["rate"]]
    return dict(row, seconds=round(time.time() - start, 1))


def parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name, v in dict(seeds=2, steps=10000, seed=0, jobs=6, cells=42, colors=8, things=1, any=1, near=4, over=0, again=1, long=20, test=20000, rounds=10, twos=0, cell=1, deep=1, place=1, rough=1, talk=9, grow=1000, depth=8, watch=20, every=25, few=30).items():
        p.add_argument("--" + name, type=int, default=v)
    for name, v in dict(guess=1, rate=0.1, whim=0.05, curious=1, bored=0.1, sticky=0, slow=10000, clear=6, worth=0.01, new=0.1, stretch=100).items():
        p.add_argument("--" + name, type=float, default=v)
    p.add_argument("--in", dest="names", nargs="*", default=["tiny", "games"])
    p.add_argument("--gammas", type=float, nargs="*", default=[0, 0.8, 0.95])
    p.add_argument("--save", default="")
    return p


def main():
    args = parser().parse_args()
    sets = dict(tiny=list(WORLDS), deep=list(DEEP), games=list(GAMES), atari=list(ATARI))
    names = [n for word in args.names for n in sets.get(word, [word])]
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(run, [(args, w, args.seed + s) for w in names for s in range(args.seeds)]))
    marks = {}
    for name in names:
        mine = [r for r in rows if r["world"] == name]
        score = np.array([r["score"] for r in mine])
        marks[name] = score[:, 3].mean()
        if name in ATARI:
            low, high, der, spr = ATARI[name]
            print(f"{name:14} {marks[name]:5.2f}  DER {(der - low) / (high - low):5.2f}  points", [round(float(np.mean(r["test"])), 1) for r in mine], f" grown {np.mean([r['grown'] for r in mine]):.0f}",
                "  learning, per 1000 steps", (1000 * np.mean([r["rate"] for r in mine], 0)).round(1).tolist(), end="")
        else:
            print(f"{name:14}", " ".join(f"{q:5.2f}" for q in score.mean(0)), f"  worst {score[:, 3].min():5.2f}  grown {np.mean([r['grown'] for r in mine]):.0f}, of up to {max(r['deepest'] for r in mine)}", end="")
        print(f"  {max(r['seconds'] for r in mine)}s", flush=True)
    print(f"mean {np.mean(list(marks.values())):.3f}  median {np.median(list(marks.values())):.3f}")
    if set(names) <= set(ATARI):
        for k, other in ((2, "DER"), (3, "SPR")):
            v = {n: (ATARI[n][k] - ATARI[n][0]) / (ATARI[n][1] - ATARI[n][0]) for n in names}
            print(f"{other}: mean {np.mean(list(v.values())):.3f}  median {np.median(list(v.values())):.3f}; the life is better in {sum(marks[n] > v[n] for n in names)} of {len(names)}")
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(command=" ".join(sys.argv), rows=rows), f)


if __name__ == "__main__":
    main()
