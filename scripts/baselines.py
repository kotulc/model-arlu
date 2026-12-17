"""Standard yardsticks on the twelve puzzles, with the streams, noise, and free-running tests of
scripts/recipe.py.

- gru: a GRU of HIDDEN cells, trained online by errors sent back over the last WINDOW steps (Adam).
- window: a two-layer network reading the last WINDOW inputs, trained online (Adam). No state.
Both learn at every step from the present stream; neither gets the truth during tests.

Usage: python scripts/baselines.py [MODEL] [HIDDEN] [RATE] [WORKERS]
-> results/estimator/baselines-<MODEL>-<HIDDEN>-<RATE>.json
"""
import json
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np
import torch
from torch import nn

from puzzles import LENGTH, SKIP, TASKS, TESTS, stream
from recipe import PUZZLE_STEPS, SEED
from runs import ROOT, SIGMA, lower_priority


HIDDEN, WINDOW, RATE, SEEDS = 12, 8, 0.01, 20  # cells, steps seen back, Adam's rate, starts per puzzle


class Gru(nn.Module):
    """A GRU with one tanh answer; run step by step from a state."""

    def __init__(self, n, hidden):
        super().__init__()
        self.cell, self.out, self.hidden = nn.GRUCell(n, hidden), nn.Linear(hidden, 1), hidden

    def forward(self, X, h):
        """Answers to inputs X (steps, batch, n) from state h, and the states after each step."""
        Z, H = [], []
        for x in X:
            h = self.cell(x, h)
            Z.append(torch.tanh(self.out(h)))
            H.append(h)
        return torch.stack(Z), torch.stack(H)


class Window(nn.Module):
    """A two-layer network that reads the last `window` inputs."""

    def __init__(self, n, hidden, window):
        super().__init__()
        self.window, self.hidden = window, hidden
        self.net = nn.Sequential(nn.Linear(n * window, hidden), nn.Tanh(), nn.Linear(hidden, 1),
            nn.Tanh())

    def forward(self, X, _=None):
        """Answers to inputs X (steps, batch, n), zeros before the first step."""
        pad = torch.cat([torch.zeros(self.window - 1, *X.shape[1:]), X])
        frames = torch.stack([pad[t:t + self.window].transpose(0, 1).flatten(1)
            for t in range(len(X))])
        return self.net(frames), None


def train(model, X, T, rate):
    """Online learning: at every step, the error of the present answer, sent back over WINDOW steps."""
    opt = torch.optim.Adam(model.parameters(), rate)
    h = torch.zeros(1, model.hidden)  # the state before the window (GRU only)
    for t in range(len(X)):
        start = max(0, t - WINDOW + 1)
        Z, H = model(X[start:t + 1], h)
        loss = (Z[-1] - T[t]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if H is not None and t >= WINDOW - 1:
            h = H[0].detach()  # the window moves one step on


@torch.no_grad()
def passed(model, Xt, Tt):
    """Whether every test (steps, tests, n) is answered right, running freely from an empty state."""
    Z, _ = model(Xt, torch.zeros(Xt.shape[1], model.hidden))
    return float((Z - Tt).abs()[SKIP:].lt(0.5).all())


def job(args):
    """One start of one puzzle."""
    name, hidden, rate, task, seed = args
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    (X, T), (Xt, Tt) = (stream(task, *size, rng) for size in ((PUZZLE_STEPS, 1), (LENGTH, TESTS)))
    X = X + SIGMA * torch.as_tensor(rng.standard_normal(X.shape))
    n = X.shape[2]
    model = Gru(n, hidden) if name == "gru" else Window(n, hidden, WINDOW)
    train(model, X, T[:, :, 0], rate)
    return dict(case=task, seed=seed, passed=passed(model, Xt, Tt))


def main():
    """Every puzzle and seed in parallel, and the means."""
    args = sys.argv[1:] + [None] * 4
    name, hidden, rate = args[0] or "gru", int(args[1] or HIDDEN), float(args[2] or RATE)
    jobs = list(product([name], [hidden], [rate], TASKS, range(SEED, SEED + SEEDS)))
    with Pool(int(args[3] or 10), initializer=lower_priority) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    (ROOT / "results" / "estimator" / f"baselines-{name}-{hidden}-{rate}.json").write_text(json.dumps(rows) + "\n")
    for task in list(TASKS) + ["all"]:
        some = [r["passed"] for r in rows if task in (r["case"], "all")]
        print(f"{task:10} {np.mean(some):.2f}")


if __name__ == "__main__":
    main()
