"""Cells (cells.py) know nothing of where they are or how large the field is. So a life learns on one size of field and then plays on others,
learning nothing more, with 5% random moves. Scores: 0 is random play on that size, 1 a hand-written player. Usage: python larger.py [LIVES]"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import games
import live
from cells import Cells
from mind import Mind

SIZES, NAMES = (10, 14, 20), ("catch", "avoid", "chase", "breakout")


def start(name, size, seed):
    games.N = size
    game = games.GAMES[name](1, torch.Generator().manual_seed(seed))
    see = Cells(game.channels, size, rounds=size - 1)
    return game, lambda f: see(f[0].numpy() > 0), see.D


def run(job):
    name, seed, first = job
    torch.set_num_threads(1)
    args = live.parser().parse_args(["--steps", "10000"])
    game, see, D = start(name, first, seed)
    life, now, r = Mind(args, D, game.actions, seed), see(game.see()), 0.0
    for _ in range(args.steps):
        f, r = game.step(torch.tensor([life.step(now, float(r))]))
        now = see(f)
    out = []
    for size in SIZES:
        games.N = size
        low, high = (games.play(name, expert, 1500, 32) for expert in (0, 1))
        (game, see, _), total = start(name, size, seed + 99), 0.0
        now = see(game.see())
        for _ in range(4000):
            whim = life.rng.random() < 0.05
            f, r = game.step(torch.tensor([int(life.rng.integers(game.actions)) if whim else life.test(now)]))
            now, total = see(f), total + float(r)
        out.append((total / 4000 - low) / (high - low))
    return out


if __name__ == "__main__":
    lives = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    jobs = [(n, s, k) for n in NAMES for k in SIZES for s in range(lives)]
    with ProcessPoolExecutor(6) as ex:
        rows = np.array(list(ex.map(run, jobs))).reshape(len(NAMES), len(SIZES), lives, len(SIZES)).mean(2)
    print("learned on, played on", *(f"{k:6}" for k in SIZES))
    for i, name in enumerate(NAMES):
        for j, k in enumerate(SIZES):
            print(f"{name:12} {k:8}", *(f"{v:6.2f}" for v in rows[i, j]))
