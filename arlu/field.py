"""A field of sign cells, one per pixel and horizon, each reading every input; many runs at once.

Each cell learns its drive d toward a fixed sign target T in {-1, +1} by the normalized delta rule on the
drive itself (before the tanh), errors weighted by each sign's rarity. Outputs: the estimate y = tanh(d)
and the surprise s = max(0, |d| - 1), how far the drive overshoots what the cell learned. Weights are each cell's own (Own), or one
map shifted to every position (Shared, the control). Optional hidden cells (Hidden) sit between the frames
and the field: fixed random cells per pixel, each a tanh of a weighted sum over a small patch of every frame.
"""
import torch
from torch.nn.functional import conv2d


class Field:
    """Outputs and errors shared by both weight kinds; maps are (runs, horizons, H, W)."""

    def __init__(self, runs, horizons, size, eta=0.1, kappa=0.02, balance=False, device="cpu"):
        self.eta, self.kappa, self.balance = eta, kappa, balance
        self.rate = torch.full((runs, horizons, size, size), 0.5, device=device)

    def error(self, d, t):
        """T - d; balanced: each sign's errors weighted by its rarity, so both signs count equally."""
        if not self.balance:
            return t - d
        self.rate += self.kappa * ((t > 0).float() - self.rate)
        rate = self.rate.clamp(1e-3, 1 - 1e-3)
        return (t - d) * torch.where(t > 0, 0.5 / rate, 0.5 / (1 - rate))

    def outputs(self, d):
        """Estimate and surprise."""
        return torch.tanh(d), (d.abs() - 1).clamp(min=0)


class Own(Field):
    """Every cell has its own weights over all input pixels, plus a bias."""

    def __init__(self, runs, frames, horizons, size, scale=0.01, seed=0, device="cpu", **rates):
        super().__init__(runs, horizons, size, device=device, **rates)
        gen = torch.Generator(device).manual_seed(seed)
        self.shape = (runs, horizons, size, size)
        self.w = scale * torch.randn(runs, frames * size * size + 1, horizons * size * size,
            generator=gen, device=device)

    def drive(self, x):
        """x (runs, frames, H, W) -> drive (runs, horizons, H, W)."""
        return torch.einsum("ri,ric->rc", self.inputs(x), self.w).view(self.shape)

    def inputs(self, x):
        """Flat inputs with the bias input appended."""
        return torch.cat([x.flatten(1), torch.ones(x.shape[0], 1, device=x.device)], 1)

    def learn(self, x, d, t):
        """Long-term learning: normalized delta rule on the drive, w += eta (T - d) x / |x|^2."""
        x = self.inputs(x)
        e = self.error(d, t).flatten(1)
        self.w += self.eta * x[:, :, None] * e[:, None, :] / (x * x).sum(1)[:, None, None]


class Shared(Field):
    """One weight map per horizon, shifted to every cell: a convolution covering the whole grid."""

    def __init__(self, runs, frames, horizons, size, scale=0.01, seed=0, device="cpu", **rates):
        super().__init__(runs, horizons, size, device=device, **rates)
        gen = torch.Generator(device).manual_seed(seed)
        self.runs, self.cells = runs, size * size
        self.k = scale * torch.randn(runs * horizons, frames, 2 * size - 1, 2 * size - 1,
            generator=gen, device=device)
        self.b = torch.zeros(runs, horizons, 1, 1, device=device)

    def drive(self, x):
        """x (runs, frames, H, W) -> drive (runs, horizons, H, W); positions outside the grid read 0."""
        size = x.shape[-1]
        d = conv2d(x.reshape(1, -1, size, size), self.k, padding=size - 1, groups=self.runs)
        return d.view(self.runs, -1, size, size) + self.b

    def learn(self, x, d, t):
        """The mean of every cell's normalized delta-rule update, applied to the shared map."""
        k, b = self.k.requires_grad_(), self.b.requires_grad_()
        drive = self.drive(x)
        torch.autograd.backward(drive, -self.error(d, t))
        norm = (x * x).flatten(1).sum(1) + 1
        rate = self.eta / (self.cells * norm)
        with torch.no_grad():
            self.k -= rate.repeat_interleave(k.shape[0] // self.runs)[:, None, None, None] * k.grad
            self.b -= rate[:, None, None, None] * b.grad
        self.k, self.b = k.detach(), b.detach()


class Hidden:
    """Fixed random hidden cells: `cells` per pixel, each tanh(w . patch) over a patch of all frames, no bias."""

    def __init__(self, runs, frames, cells, patch=3, gain=2.0, seed=0, device="cpu"):
        gen = torch.Generator(device).manual_seed(seed + 1)
        self.runs, self.patch = runs, patch
        self.k = gain * torch.randn(runs * cells, frames, patch, patch, generator=gen, device=device)

    def __call__(self, x):
        """x (runs, frames, H, W) -> (runs, cells, H, W)."""
        size = x.shape[-1]
        h = conv2d(x.reshape(1, -1, size, size), self.k, padding=self.patch // 2, groups=self.runs)
        return torch.tanh(h).view(self.runs, -1, size, size)
