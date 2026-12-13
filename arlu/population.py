"""Batched v3 cells in torch: layers of cells stepped together on any device.

A Layer holds M cells reading N inputs, in B independent copies (the batch): per-synapse state
w, w0, u of shape (B, M, N), per-cell state R, v, y of shape (B, M), a connectivity mask m of
shape (M, N), and per-cell parameters of shape (M,) shared across the batch. Equations and step
scheme match arlu.model.step for non-negative inputs; scripts/batch_parity.py checks that they
agree.

A Network stacks layers: each reads the previous layer's activations from the same step (the
first reads the external input), plus, if recurrent, its own activations from the step before;
`stack` builds one with uniform settings.
"""
import torch

from arlu.model import THRESHOLD, Params


RANDOM = ("rho", "c_a", "tau", "beta", "lam", "kappa")  # drawn ×/÷ SPREAD around defaults
SPREAD = 2.0
B_RANGE = (1 / 6, 1.2)  # random bias, log-uniform: about one cell in eleven is a pacemaker


def device():
    """Best available device: a GPU (CUDA or ROCm), DirectML if installed, else the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_directml
        return torch_directml.device()
    except ImportError:
        return torch.device("cpu")


def log_uniform(n, low, high, gen):
    """n values log-uniform in [low, high]."""
    r = torch.rand(n, generator=gen, dtype=torch.float64)
    return low * (high / low) ** r


def cell_params(n, random=False, gen=None, **overrides):
    """Per-cell parameters as float64 tensors of shape (n,): defaults, or random cells (RANDOM
    rates ×/÷ SPREAD around the defaults, bias log-uniform in B_RANGE); overrides fix a value."""
    base = Params.load().to_dict()
    P = {k: torch.full((n,), float(v), dtype=torch.float64) for k, v in base.items()}
    if random:
        for k in RANDOM:
            P[k] = base[k] * log_uniform(n, 1 / SPREAD, SPREAD, gen)
        P["b"] = log_uniform(n, *B_RANGE, gen)
    P["beta"] = P["beta"].clamp(max=0.99)  # keep 0 < beta < 1
    P.update({k: torch.full((n,), float(v), dtype=torch.float64) for k, v in overrides.items()})
    return P


class Layer:
    """M cells reading N inputs, in B copies; see the module docstring for shapes."""

    def __init__(self, n_in, n_cells, batch=1, params=None, w0=0.0, spread=1.0, density=1.0,
            gen=None, device="cpu", dtype=torch.float32):
        """Rested cells with weights uniform in w0 / density ± spread (also the resting
        weights), each synapse kept with probability density; the same draw in every copy.
        w0, spread, and density are numbers or per-input sequences of length n_in."""
        P = params or cell_params(n_cells)
        self.P = {k: v.to(device, dtype) for k, v in P.items()}
        shape, opts = (batch, n_cells, n_in), dict(device=device, dtype=dtype)

        # Connectivity and weights, drawn once and shared by the batch
        u01 = torch.rand((n_cells, n_in), generator=gen, dtype=torch.float64)
        w0, spread, density = (torch.as_tensor(v, dtype=torch.float64)
            for v in (w0, spread, density))
        keep = torch.rand((n_cells, n_in), generator=gen, dtype=torch.float64) < density
        w = w0 / density + spread * (2 * u01 - 1)
        self.m = (keep | (density >= 1)).to(**opts)
        self.w = w.to(**opts).expand(shape).clone()
        self.w0 = self.w.clone()
        self.u = torch.ones(shape, **opts)

        # Cell state: target drive, bias resource, firing latch
        self.R = torch.ones(shape[:2], **opts)
        self.v = torch.ones(shape[:2], **opts)
        self.y = torch.zeros(shape[:2], **opts)

    def step(self, x, h):
        """Advance h with input x of shape (B, N); returns the activation used, (B, M)."""
        P, col = self.P, {k: v[:, None] for k, v in self.P.items()}
        xb = x[:, None, :]
        on = (x > 0).to(x.dtype)
        count = on @ self.m.T            # active connected inputs per cell
        mu = self.m * self.u             # connected resources: a = mu x gates each update

        # Drive with the bias; firing latch with hysteresis
        d = ((self.w * mu) @ x[..., None])[..., 0] + P["b"] * self.v
        y = (d >= torch.where(self.y > 0, THRESHOLD - P["beta"], THRESHOLD)).to(x.dtype)

        # Target: relaxes toward 1 + freshness (mean effective input that is on), drained by firing
        s = (mu @ x[..., None])[..., 0] / count.clamp(min=1)
        dR = P["rho"] * (1 + s - self.R) - P["c_a"] * y * self.R

        # Learning: normalized delta rule toward the target
        norm = (x * x) @ self.m.T
        err = torch.where(norm > 0, (self.R - d) / (P["tau"] * norm.clamp(min=1e-30)), 0.0)
        dw = mu * xb * err[..., None]

        # Forgetting: while the cell fires to input, unused synapses relax toward rest;
        # consolidation: resting weights track the weights
        fires = (y * (count > 0))[..., None] * col["lam"]
        gap = self.w0 - self.w
        dw += fires * (self.m * (1 - on[:, None, :])) * gap
        self.w0 -= col["kappa"] * self.m * gap * h

        # Depression: exact exponential steps for u (input on while firing) and v (always on)
        k = col["rho"] + col["c_a"] * y[..., None] * (self.m * xb)
        eq = col["rho"] / k
        self.u = eq + (self.u - eq) * torch.exp(-k * h)
        kv = P["rho"] + P["c_a"] * y
        self.v = P["rho"] / kv + (self.v - P["rho"] / kv) * torch.exp(-kv * h)

        # Euler steps for weights and target; the latch takes the activation used
        self.w += dw * h
        self.R = self.R + dR * h
        self.y = y
        return y


class Network:
    """Stacked layers; see the module docstring."""

    def __init__(self, layers, recurrent=False):
        """layers: Layer objects; if recurrent, each reads its own cells after its inputs."""
        self.layers, self.recurrent = layers, recurrent

    def step(self, x, h):
        """Advance every layer by h on external input x (B, n_in); returns each layer's y."""
        out = []
        for layer in self.layers:
            inp = torch.cat([x, layer.y], -1) if self.recurrent else x
            x = layer.step(inp, h)
            out.append(x)
        return out

    def run(self, X, h):
        """Step through inputs X (T, B, n_in); returns each layer's activations (T, B, M)."""
        ys = [self.step(x, h) for x in X]
        return [torch.stack(layer) for layer in zip(*ys)]


def stack(sizes, recurrent=False, params=None, **kwargs):
    """Network of layers sizes [n_in, m_1, m_2, ...] with uniform Layer kwargs; params: an
    optional list of per-layer parameter dicts (see cell_params)."""
    params = params or [None] * (len(sizes) - 1)
    layers = [Layer(n + (m if recurrent else 0), m, params=p, **kwargs)
        for n, m, p in zip(sizes[:-1], sizes[1:], params)]
    return Network(layers, recurrent)
