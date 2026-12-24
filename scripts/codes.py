"""Codes: what a node recognizes, learned without a teacher. Each layer keeps up to --protos samples of its input, one
random active input more per step, and names every input by its nearest sample. Layer 1 reads what a node of the
flow medium observes; layer k the moments of its neighbors' layer k-1 names. Samples are stored, never adjusted; only the
usual input (a running mean, taken off before matching) is learned. Read by reader.py; the forecast doesn't use them."""
import torch
from torch.nn.functional import one_hot


class Codes:
    """Codes for the nodes of graph g, separately for each seed group."""

    def __init__(self, args, g):
        self.args, self.g, self.G = args, g, args.seeds
        self.gen = torch.Generator(args.device).manual_seed(args.seed + g.N)
        self.samples = [None] * args.depth  # (G, protos, D), unit length
        self.usual, self.seen = [0] * args.depth, [0] * args.depth
        self.count = 0  # samples kept so far, the same in every layer

    def flat(self, v):
        """(R, D, N) -> (G, runs x nodes, D): every node of a seed group as one row."""
        return v.reshape(self.G, -1, v.shape[1], v.shape[2]).transpose(2, 3).reshape(self.G, -1, v.shape[1])

    def read(self, obs, act, learn=False):
        """One-hot names (R, depth x protos, N) of what the nodes observe (R, D, N); quiet nodes have none."""
        out, inp, live = [], obs, self.flat(act[:, None].float())
        learn = learn and bool(live.any(1).all())  # every seed group needs an active node
        for k in range(self.args.depth):
            X = self.flat(inp)
            if learn:
                self.seen[k] = self.seen[k] + live.sum(1)
                self.usual[k] = self.usual[k] + ((X - self.at(k, X)) * live).sum(1) / self.seen[k]
            A = X - self.at(k, X)
            A = A / (A.norm(dim=2, keepdim=True) + 1e-6)
            if learn and self.count < self.args.protos:
                self.keep(k, A, live)
            y = X.new_zeros(*X.shape[:2], self.args.protos)
            if self.samples[k] is not None:
                used = self.count + (learn and self.count < self.args.protos)
                near = (A @ self.samples[k][:, :used].transpose(1, 2)).argmax(2)
                y = one_hot(near, self.args.protos) * live
            y = y.view(self.G, -1, self.g.N, self.args.protos).flatten(0, 1).transpose(1, 2)
            out.append(y)
            inp = self.g.moments(y)
        self.count += int(learn and self.count < self.args.protos)
        return torch.cat(out, 1)

    def at(self, k, X):
        """Layer k's usual input, ready to take off the rows X."""
        return self.usual[k][:, None] if torch.is_tensor(self.usual[k]) else torch.zeros_like(X[:, :1])

    def keep(self, k, A, live):
        """One random active row per seed group joins the samples."""
        if self.samples[k] is None:
            self.samples[k] = A.new_zeros(self.G, self.args.protos, A.shape[2])
        pick = torch.multinomial(live[:, :, 0], 1, generator=self.gen)[:, 0]
        self.samples[k][:, self.count] = A[torch.arange(self.G, device=A.device), pick]
