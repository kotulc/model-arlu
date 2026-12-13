"""Fair local competition: identical pools specialize by competing for cells.

At each cell the pool with the least recent error nearby wins: its estimate is used. To decide
who learns, a pool's error is scaled by its lifetime share of wins, so one pool can't take
everything and pools spread over the dynamics present. Predictions use only evidence from before
the target is seen.

- `Contest`: the competition alone, for any M estimates per cell (pools, or whole stacks).
- `Routed`: a bank of one-layer pools under a contest.

`near` (P, m): the cells whose errors count as evidence at each cell. `memory`: share of the
evidence kept per step. `active` (P,), optional: cells that compete; every pool learns the others.
"""
import torch

from arlu.bank import Bank


class Contest:
    """M competitors for P cells."""

    def __init__(self, M, near, memory=0.5):
        self.M, self.near, self.memory = M, near, memory
        self.seen = torch.zeros(M, len(near), dtype=torch.float64)  # recent error near a cell
        self.wins = torch.ones(M, dtype=torch.float64)  # cells won over a lifetime

    def winner(self, seen=None):
        """One-hot weights (M, P) of the competitor with the least evidence against it."""
        seen = self.seen if seen is None else seen
        return torch.nn.functional.one_hot(seen.argmin(0), self.M).T.to(seen.dtype)

    def judge(self, z, T, active=None, learn=True):
        """Take in the targets T (P,) of estimates z (M, P); returns who learns where (M, P)."""
        active = torch.ones_like(T) if active is None else active
        self.seen = self.memory * self.seen + ((z - T) ** 2 * active)[:, self.near].sum(-1)
        r = self.winner(self.seen * (self.wins / self.wins.sum())[:, None])
        if learn:
            self.wins += (r * active).sum(1)
        return torch.where(active > 0, r, 1.0)


class Routed:
    """M pools of P cells competing for cells (one input at a time, no batch)."""

    def __init__(self, n, P, M, near, memory=0.5, **opts):
        self.bank, self.M, self.contest = Bank(n, P, M, **opts), M, Contest(M, near, memory)

    def estimate(self, X):
        """Every pool's estimates (M, P) for inputs X (P, n), and the routing weights (M, P)."""
        return self.bank.estimate(X[None], range(self.M))[0], self.contest.winner()

    def observe(self, X, z, T, active=None, learn=True):
        """Take in the targets T (P,) of estimates z (M, P); each cell's winner learns."""
        gate = self.contest.judge(z, T, active, learn)
        if learn:
            self.bank.step(X[None], T[None, None], gate[None])
        return gate
