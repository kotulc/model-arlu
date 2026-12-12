"""Network: estimator pools wired by named signals, stepped per frame with settling steps.

Signals are (B, P) tensors by name: the caller's (e.g. "obs" for this frame, "next" for the
next) and each pool's estimate, surprise, and error ("name.z", "name.a", "name.e"). Every
signal also keeps its value from the end of the last frame ("obs-1", "name.z-1"): memory that
settling within a frame does not overwrite.

Each pool reads a list of (signal, index) and learns toward one target signal:
- index (P_dst, n) long: the source cells each destination cell reads (a patch, a random
  sparse set, all cells); None: the whole signal, read by every cell (a masked or per-cell
  layer).
- Pools step in order; a pool reading a signal written later in the order (or by itself) gets
  its previous value, so feedback and recurrence need no special wiring.
- Pools in `ahead` predict their target one frame ahead: they learn from last frame's reads
  toward the target now, then estimate from this frame's reads. Their error is that of the
  prediction from last frame's reads (made with the current weights).
- Each frame runs `settle` steps; pools learn on the last one only.
"""
import torch


class Network:
    """Pools stepped in order with signal routing."""

    def __init__(self, pools, reads, targets, settle=1, ahead=()):
        self.pools, self.reads, self.targets, self.settle = pools, reads, targets, settle
        self.ahead, self.signals = set(ahead), {}

    def reset(self, batch=1):
        """Zero every pool's signals (before the first frame or between episodes)."""
        self.signals = {}
        for name, L in self.pools.items():
            for kind in "zae":
                self.signals[f"{name}.{kind}"] = L.q.new_zeros(batch, len(L.q))

    def gather(self, name, lag=False):
        """Per-cell inputs (B, P, n) for a pool from its reads (last frame's when `lag`)."""
        parts = []
        for signal, index in self.reads[name]:
            s = self.signals[signal + "-1" if lag else signal]
            parts.append(s[:, None].expand(-1, len(self.pools[name].q), -1) if index is None
                else s[:, index])
        return torch.cat(parts, -1)

    def step(self, signals, learn=None):
        """One frame: set the caller's signals, settle, learn on the last step (`learn`: per
        pool gate, default 1). Returns the signals."""
        for key in [k for k in self.signals if not k.endswith("-1")]:  # last frame's values
            self.signals[key + "-1"] = self.signals[key]
        for key, value in signals.items():
            self.signals.setdefault(key + "-1", torch.zeros_like(value))
            self.signals[key] = value
        learn = learn or {}
        for s in range(self.settle):
            last = s == self.settle - 1
            for name, L in self.pools.items():
                T, gate = self.signals[self.targets[name]], learn.get(name, 1.0) if last else 0.0
                if name in self.ahead:
                    z_lag, a = L.step(self.gather(name, lag=True), T, gate)
                    z, e = L.estimate(L.inputs(self.gather(name)))[1], T - z_lag
                else:
                    z, a = L.step(self.gather(name), T, gate)
                    e = T - z
                self.signals |= {f"{name}.z": z, f"{name}.a": a, f"{name}.e": e}
        return self.signals
