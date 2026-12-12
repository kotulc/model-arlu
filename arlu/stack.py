"""Stack: layers of bounded linear cells in which each layer sets the targets of the one below.

Every layer has channels of P cells, one weight set per channel; a cell reads the patch `idx`
(P, m) of every channel below and the shared `extra` inputs. Top cells learn outside targets. A
hidden cell's target is its own estimate plus the changes its readers asked for
(`EstimatorLayer.wish`), times the slope of its bound, so nothing is asked past the bound.

The top layer pools updates by surprise; hidden layers take the plain mean, since a hidden cell's
error is a request, not a misprediction.
"""
import torch

from arlu.layer import EstimatorLayer


class Stack:
    """Layers with channel counts `widths`: input, hidden..., top."""

    def __init__(self, widths, idx, extra=0, eta=3.0, scale=1.5, gen=None):
        self.idx, self.P, self.net = idx, len(idx), []
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            top = i == len(widths) - 2
            self.net.append(EstimatorLayer(a * idx.shape[1] + extra, b * self.P, k=1, eta=eta,
                groups=torch.arange(b).repeat_interleave(self.P), scale=0.0 if top else scale,
                bound=(0.0, 1.0) if top else (-1.0, 1.0), pooling="surprise" if top else "mean",
                gen=gen))

    def reads(self, Z, extra):
        """Per-cell inputs (P, n) from the channels Z (C, P) below and `extra` (n_extra,)."""
        X = Z[:, self.idx].permute(1, 0, 2).reshape(self.P, -1)
        return X if extra is None else torch.cat([X, extra.expand(self.P, -1)], 1)

    def forward(self, x, extra=None):
        """Inputs and estimates of every layer for input channels x (C, P); the last estimate
        (C, P) is the output."""
        X, Z = [], [x]
        for L in self.net:
            X.append(self.reads(Z[-1], extra).repeat(len(L.b), 1)[None])
            Z.append(L.estimate(X[-1])[1].reshape(-1, self.P))
        return X, Z

    def asked(self, i, X, e):
        """Change (C, P) that layer i's errors e ask of the channels below it."""
        m, C = self.idx.shape[1], len(self.net[i - 1].b)
        W = self.net[i].wish(X, e.reshape(1, -1))[0, :, :C * m]
        W = W.reshape(-1, self.P, C, m).sum(0).permute(1, 0, 2).reshape(C, -1)
        return W.new_zeros(C, self.P).index_add_(1, self.idx.reshape(-1), W)

    def learn(self, X, Z, T, gate=1.0):
        """Learn toward T (C, P or broadcast) at the top, gated by `gate`, from a forward pass;
        targets of every layer come from the state before the step."""
        gate = torch.broadcast_to(torch.as_tensor(gate, dtype=Z[-1].dtype), Z[-1].shape)
        errors = [(T - Z[-1]) * gate]
        for i in range(len(self.net) - 1, 0, -1):
            c, r = self.net[i - 1].bound
            errors.insert(0, self.asked(i, X[i], errors[0]) * (1 - ((Z[i] - c) / r) ** 2))
        for i, (L, x, z, e) in enumerate(zip(self.net, X, Z[1:], errors)):
            top = i == len(self.net) - 1
            L.step(x, (torch.broadcast_to(T, z.shape) if top else z + e).reshape(1, -1),
                gate.reshape(1, -1) if top else 1.0)
