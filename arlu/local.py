"""A field of local sign cells: each reads a small patch of the world and of its neighbors' state.

One field per horizon. Each cell's drive sums three weighted inputs: a patch of the frames (world p), the same
patch of the field's state (neighbors s, itself included), and their products (p_i s_j: the response to a
neighbor depends on the cell's own input), and optionally the products of the two frames' patches (m_ij =
p_i(t) p_j(t-1): "was there, is here", a motion detector). All weight sets and a bias learn toward the cell's target by the
normalized delta rule on the drive. The answer is y = tanh(d + f), f a per-cell floor (0 unless used); the state
is the answer mapped to [0, 1], (y + 1) / 2, so cells answering -1 share 0. It persists across world steps:
s <- (1 - leak) s + leak (y + 1) / 2 + momentum (s - s_prev), clipped to [0, 1], after each pass. Momentum makes
the update second order (wave-like): a state that is changing keeps changing the same way for a while.

With `cross`, each cell reads the state of every horizon's field in its patch, not just its own.

A group is one set of weights; each group sees many worlds at once, each with its own state, and learns from
the mean of their updates. Per group: own or shared weights (a convolution), neighbor and product terms on
or off, and the learning rule: errors weighted by sign rarity or plain, targets in {-1, 1} or {0, 1}, a
rising floor, learning on every pass or the last only.
"""
import torch
from torch.nn.functional import unfold


class Local:
    """Fields of local cells; maps are (groups * worlds, horizons, H, W); options are (groups,) flags."""

    def __init__(self, groups, worlds, frames, horizons, size, shared, neighbors, gate, motion, momentum,
            plain, unit, floor, last, patch=3, cross=False, leak=1.0, eta=0.1, kappa=0.02, phi=0.01, scale=0.01, seed=0, device="cpu"):
        gen = torch.Generator(device).manual_seed(seed)
        self.G, self.W, self.patch, self.leak, self.eta, self.kappa, self.phi = (groups, worlds, patch, leak,
            eta, kappa, phi)
        self.cross, cells = cross, size * size
        k = patch * patch * (horizons if cross else 1)  # state inputs per cell
        self.shape = (groups * worlds, horizons, size, size)
        flag = lambda m: m.to(device).float().view(groups, 1, 1, 1)
        self.shared, self.neighbors, self.gate = flag(shared) > 0, flag(neighbors), flag(gate)
        self.motion, self.momentum = flag(motion), flag(momentum).repeat_interleave(worlds, 0)
        self.plain, self.unit, self.floor, self.last = flag(plain), flag(unit), flag(floor), flag(last)

        # Shared groups start with the same weights in every cell, and keep them by sharing each update
        def draw(*s):
            own = torch.randn(groups, horizons, *s, cells, generator=gen, device=device)
            one = torch.randn(groups, horizons, *s, 1, generator=gen, device=device).expand_as(own)
            return scale * torch.where(self.shared.view(-1, *[1] * (len(s) + 2)), one, own)
        side = patch * patch
        self.w_in, self.w_nb, self.w_gate = draw(frames * side), draw(k), draw(frames * side, k)
        self.w_mot = draw(side * side)
        self.b = draw()
        self.state = torch.zeros(self.shape, device=device)
        self.before = torch.zeros(self.shape, device=device)  # the state one pass earlier
        self.f = torch.zeros(groups, horizons, cells, device=device)
        self.rate = torch.full_like(self.f, 0.5)  # running share of +1 targets
        self.fired = torch.full_like(self.f, 0.5)  # running share of +1 answers

    def inputs(self, x):
        """World patches (G, W, frames*k, cells) and state patches (G, W, horizons, k, cells); with cross,
        every horizon reads all horizons' patches."""
        r, h, n, _ = self.shape
        world = unfold(x, self.patch, padding=self.patch // 2).view(self.G, self.W, -1, n * n)
        state = unfold(self.state.reshape(r * h, 1, n, n), self.patch, padding=self.patch // 2)
        state = state.view(self.G, self.W, h, -1, n * n) * self.neighbors[:, :, None]
        if self.cross:
            state = state.reshape(self.G, self.W, 1, -1, n * n).expand(-1, -1, h, -1, -1)
        side = self.patch * self.patch
        now, before = world[:, :, :side], world[:, :, side:2 * side]
        motion = (now[:, :, :, None] * before[:, :, None]).flatten(2, 3) * self.motion
        return world, state, motion

    def step(self, x, t=None, final=True, active=None, sign=None):
        """One pass: drive from world, state and products; learn if a target is given; update the state.
        `active` (H, W) limits learning and the state update to a subset of cells, as in a sweep. `sign` (the
        target's shape, +1 rare) sets the rarity weighting when the target itself is not a sign. The raw drive
        is kept in `self.d` (groups * worlds, horizons, H, W)."""
        world, state, motion = self.inputs(x)
        g = self.gate.view(-1, 1, 1, 1)
        d = (torch.einsum("gwic,ghic->gwhc", world, self.w_in)
            + torch.einsum("gwic,ghic->gwhc", motion, self.w_mot)
            + torch.einsum("gwhjc,ghjc->gwhc", state, self.w_nb)
            + g * torch.einsum("gwic,ghijc,gwhjc->gwhc", world, self.w_gate, state) + self.b[:, None])

        # Targets in {0, 1} put the cut at d = 0.5: the answer maps it back to 0
        unit = self.unit.view(-1, 1, 1, 1)
        answer = torch.where(unit > 0, 2 * d - 1, d) + self.floor.view(-1, 1, 1, 1) * self.f[:, None]
        self.d = d.reshape(self.shape)
        if t is not None:
            sign = t if sign is None else sign
            self.learn(world, state, motion, d, answer, t.reshape(d.shape), final, active, sign.reshape(d.shape))
        y = torch.tanh(answer).reshape(self.shape)
        new = (1 - self.leak) * self.state + self.leak * (y + 1) / 2
        new = (new + self.momentum * (self.state - self.before)).clamp(0, 1)
        if active is not None:
            new = torch.where(active, new, self.state)
        self.before, self.state = self.state, new
        return y

    def learn(self, world, state, motion, d, answer, t, final, active=None, sign=None):
        """Normalized delta rule on the drive for every weight set, mean over worlds (and over cells for
        shared groups); then the floor follows the gap between +1 targets and +1 answers."""
        flat = lambda m: m.view(-1, 1, 1, 1)
        sign = t if sign is None else sign
        self.rate += self.kappa * ((sign > 0).float().mean(1) - self.rate)
        rate = self.rate.clamp(1e-3, 1 - 1e-3)[:, None]
        weight = torch.where(sign > 0, 0.5 / rate, 0.5 / (1 - rate))
        weight = torch.where(flat(self.plain) > 0, torch.ones_like(weight), weight)
        target = torch.where(flat(self.unit) > 0, (t + 1) / 2, t)

        g_gate = self.gate.view(-1, 1, 1, 1)
        norm = ((world ** 2).sum(2, keepdim=True) * (1 + g_gate * (state ** 2).sum(3))
            + (state ** 2).sum(3) + (motion ** 2).sum(2, keepdim=True) + 1)
        e = self.eta * (target - d) * weight / norm
        if not final:
            e = e * (1 - flat(self.last))
        if active is not None:
            e = e * active.flatten()

        steps = ((self.w_in, torch.einsum("gwhc,gwic->ghic", e, world)),
            (self.w_mot, torch.einsum("gwhc,gwic->ghic", e, motion)),
            (self.w_nb, torch.einsum("gwhc,gwhjc->ghjc", e, state)),
            (self.w_gate, g_gate[..., None] * torch.einsum("gwhc,gwic,gwhjc->ghijc", e, world, state)),
            (self.b, e.sum(1)))
        for w, step in steps:
            step = step / self.W
            shared = self.shared.view(-1, *[1] * (step.dim() - 1))
            w += torch.where(shared, step.mean(-1, keepdim=True).expand_as(step), step)

        # Rising floor: up while the cell answers +1 less often than its targets are +1, down when more
        self.fired += self.kappa * ((answer > 0).float().mean(1) - self.fired)
        self.f += self.phi * self.floor.view(-1, 1, 1) * (self.rate - self.fired)
