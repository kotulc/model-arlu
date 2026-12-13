"""Make too many pools at random, keep the ones that predict: one recipe for logic, state, and delay.

The pools of scripts/grow.py with less decided by hand. Nothing wakes or sleeps; instead every
start makes CROWD pools that all learn from the same stream:
- Draws: each pool's size, tolerance, and learning rate; each cell's weights, delay, and whether
  it reads the last outputs.
- Memory: an output keeps its own last answer, unless that was wrong (error above the pool's
  tolerance): then the true one.
- Pruning: every EVERY steps the pool with the most recent error (squared, before any tolerance)
  is dropped, until KEEP remain. The one with the least answers.

Reported per puzzle, over STARTS starts: solved by one pool, by the best of the first 8, by the
pruned crowd, and by any of its pools (the most that choosing could reach). Dropped pools are still
simulated here, for the comparisons, but can't be chosen.

Usage: python scripts/prune.py [WORKERS] -> results/estimator/prune.json
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
import torch

import circuits
import memory
from circuits import ROOT, SIGMA, lower_priority
from grow import Grower
from memory import LENGTH, TESTS, stream


STARTS, CROWD, KEEP, EVERY = 10, 24, 4, 400
STEPS, CELLS, SEED = 14000, 16, 31  # the recipe was chosen on seeds 11 and 21
TOLERANCE, ETA = 0.5, (1.5, 6.0)  # bounds: tolerance from 0, learning rate


class Crowd(Grower):
    """S pools with random traits that learn side by side."""

    def __init__(self, S, N, n, seed=0):
        super().__init__(S, N, n, "grow", seed)
        size = torch.randint(2, N + 1, (S, 1), generator=self.gen)
        self.alive = (torch.arange(N) < size).double()
        chance = torch.rand((2, S), generator=self.gen, dtype=torch.float64)
        self.tolerance = TOLERANCE * chance[0][None, :, None]
        low, high = ETA
        self.cells.eta = (low * (high / low) ** chance[1]).repeat_interleave(N)
        self.error = torch.ones(S, dtype=torch.float64)  # recent squared error

    def learn(self, x, T):
        """One step, every pool with its own tolerance."""
        circuits.TOLERANCE = self.tolerance
        super().learn(x, T)

    def recruit(self, miss):
        """Sizes are drawn at birth: nothing wakes."""

    def tell(self, z, T):
        """What is remembered: own answers, but the true one after a mistake."""
        e = T - z[..., :1]
        self.error += 0.005 * (e[0, :, 0] ** 2 - self.error)
        return torch.cat([torch.where(e.abs() > self.tolerance, T, z[..., :1]), z[..., 1:]], -1)


def choose(ok, error):
    """Share of starts solved when the pool with the least error (starts, pools) answers."""
    return float(ok[torch.arange(len(ok)), error.argmin(1)].double().mean())


@torch.inference_mode()
def job(task):
    """Shares of starts that solve one puzzle."""
    torch.set_num_threads(1)
    rng, S = np.random.default_rng(SEED), STARTS * CROWD
    (X, T), test = stream(task, STEPS, 1, rng), tuple(stream(task, LENGTH, TESTS, rng))
    crowd, live = Crowd(S, CELLS, X.shape[-1], SEED), torch.ones(STARTS, CROWD, dtype=torch.bool)
    for t in range(STEPS):
        x = X[t] + SIGMA * torch.randn((S, X.shape[-1]), generator=crowd.gen, dtype=X.dtype)
        crowd.learn(x[None], T[t].expand(S, 1)[None])
        if (t + 1) % EVERY == 0 and live[0].sum() > KEEP:
            worst = torch.where(live, crowd.error.reshape(live.shape), -1.0).argmax(1)
            live[torch.arange(STARTS), worst] = False
    ok, error = crowd.solved(*test).reshape(live.shape), crowd.error.reshape(live.shape)
    return dict(task=task, one=float(ok.double().mean()), best8=choose(ok[:, :8], error[:, :8]),
        pruned=choose(ok, torch.where(live, error, torch.inf)), any=float(ok.any(1).double().mean()))


def main():
    """Every puzzle in parallel."""
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 10, initializer=lower_priority) as pool:
        rows = pool.map(job, memory.TASKS, chunksize=1)
    (ROOT / "results" / "estimator" / "prune.json").write_text(json.dumps(rows) + "\n")
    keys = ("one", "best8", "pruned", "any")
    print(f"{'':10}", *(f"{k:>7}" for k in keys))
    for r in rows + [dict(task="mean") | {k: np.mean([r[k] for r in rows]) for k in keys}]:
        print(f"{r['task']:10}", *(f"{r[k]:7.0%}" for k in keys))


if __name__ == "__main__":
    main()
