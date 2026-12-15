"""The smallest rule found so far that grows a circuit for any puzzle: logic, state, or delay.

The pool of scripts/memory.py: identical cells reading the inputs, one another, and the pool's last
outputs; only the output cell has a target. Rules:
- One signal: every cell hears the same output error; below a tolerance it counts as none.
- Two lessons: a cell learns from the signal now, and corrects what it did `delay` steps ago.
- Birth: cells differ only by chance: their first weights, their delay (1 step with chance 1/2, 2
  with 1/4, ... up to FAR), and whether they read the last outputs (a coin; the output always does).
- Waking: pools start with the output cell; while answers stay wrong, one more cell wakes every
  PATIENCE steps.
- Sleep: while answers stay right, the pool tries to do without its least used cell, which wakes
  again if errors return. Use: the readers' squared weights on a cell times how much it varies.
- Truth: while learning, a wrong answer is replaced by the true one before it is read.

Compared: told (memory.py: random feedback weights, three past lessons per cell, no sleep), grow
(the above without sleep), sleep (all of it).

Usage: python scripts/grow.py [WORKERS] -> results/estimator/grow.json
"""
import json
import sys
from itertools import product
from multiprocessing import Pool

import torch

import memory
from circuits import PATIENCE, ROOT, Soup, lower_priority, table
from memory import Keeper, job


FAR, RIGHT, SLIP = 8, 0.005, 0.02  # longest delay; error when right, and when a trial fails
RULES, SIZES = ("told", "grow", "sleep"), (8, 32)
PUZZLES = {  # as memory.TASKS
    "xor": ((0.5, 0.5), (0, 0), 0, lambda m, a, b: a ^ b, lambda m: m),
    "choose": ((0.5,) * 3, (0, 0, 0), 0, lambda m, s, a, b: a if s else b, lambda m: m),
    "parity 4": ((0.5,) * 4, (0,) * 4, 0, lambda m, a, b, c, d: a ^ b ^ c ^ d, lambda m: m),
    "delay 5": ((0.5,), (0,), (0,) * 6, lambda m, x: (x, *m[:5]), lambda m: m[5])}


class Grower(Keeper):
    """Pools whose cells wake and sleep as their answers need."""

    def __init__(self, S, N, n, rule, seed=0):
        super().__init__(S, N, n, "told", seed)
        self.grown, self.sleeps = rule != "told", rule == "sleep"
        if not self.grown:
            return
        self.back[:] = 1.0
        chance = torch.rand((S, N), generator=self.gen).clamp(min=1e-9)
        self.delay = (1 - chance.log2()).floor().long().clamp(1, FAR)
        reads = torch.rand((S, N), generator=self.gen) < 0.5
        reads[:, 0] = True
        self.cells.mask[:, n:n + N] *= reads.reshape(-1, 1)

        # For sleep: how much cells vary; the cell on trial; cells that proved needed
        self.mean, self.var = (torch.zeros(S, N, dtype=torch.float64) for _ in range(2))
        self.trial, self.needed = torch.full((S,), -1), torch.zeros(S, N, dtype=torch.bool)

    def learn(self, x, T):
        """One step on inputs x (1, S, n) with targets T (1, S, 1)."""
        if not self.grown:
            return super().learn(x, T)
        x = self.join(x, self.last)
        z, X = self.settle(x)
        self.mean += 0.01 * (z[0] - self.mean)
        self.var += 0.01 * ((z[0] - self.mean) ** 2 - self.var)

        # Each cell corrects its lesson of `delay` steps ago, then learns from the present
        signal, alive = self.errors(X, z, T)[..., :1], self.alive
        for d, lesson in enumerate(self.past, 1):
            self.alive = alive * (self.delay == d)
            self.correct(*lesson, signal)
        self.alive, self.past = alive, [(X, z), *self.past][:FAR]
        Soup.learn(self, x, T)
        self.last = self.tell(z, T)

    def recruit(self, miss):
        """Wake a cell in pools that stay wrong; try pools that stay right without one."""
        awake = self.alive.sum(1)
        super().recruit(miss)
        if self.grown and self.sleeps:
            woke = self.alive.sum(1) > awake
            self.needed[woke], self.trial[woke] = False, -1
            self.doze()

    def doze(self):
        """Undo trials that failed; start the next in pools that stayed right."""
        s = torch.nonzero((self.trial >= 0) & (self.miss > SLIP)).flatten()
        self.alive[s, self.trial[s]] = 1.0
        self.needed[s, self.trial[s]] = True
        self.trial[s], self.wait[s] = -1, 0
        maybe = (self.alive > 0) & ~self.needed
        maybe[:, 0] = False
        calm = (self.wait >= PATIENCE) & (self.miss < RIGHT)
        self.trial[calm] = -1  # the last trial passed
        s = torch.nonzero(calm & maybe.any(1)).flatten()
        self.trial[s], self.wait[s] = torch.where(maybe, self.use(), torch.inf).argmin(1)[s], 0
        self.alive[s, self.trial[s]] = 0.0

    def use(self):
        """How much each cell (S, N) is used: now and one step later."""
        W = self.cells.w[:, 0].reshape(self.S, self.N, -1) ** 2
        last, now = W[..., -2 * self.N:-self.N], W[..., -self.N:]
        return ((last + now) * self.alive[..., None]).sum(1) * self.var


def main():
    """Every condition in parallel."""
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 10, initializer=lower_priority) as pool:
        rows = pool.map(job, list(product(memory.TASKS, RULES, SIZES)), chunksize=1)
    (ROOT / "results" / "estimator" / "grow.json").write_text(json.dumps(rows) + "\n")
    table(rows)


memory.TASKS |= PUZZLES
memory.Keeper, memory.SKIP = Grower, 5  # the job runs these pools, on these puzzles
memory.SEED, memory.SEEDS = 4, 40  # the rules were chosen on seeds 0 to 3


if __name__ == "__main__":
    main()
