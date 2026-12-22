"""Ball worlds on a square pixel grid, many runs at once as torch tensors.

Frames are +1 where a ball is and low (-1 by default) elsewhere; targets are always -1 or +1. Each episode
draws a ball's entry side, direction, speed and the run's training-noise scale; the path is then fixed until the ball leaves the grid.
"""
import math

import torch


class Straight:
    """Balls cross the grid in straight lines; a ball that leaves starts a new episode."""

    def __init__(self, runs, size=16, speed=(0.5, 1.0), noise=0.5, balls=1, low=-1.0, seed=0,
        device="cpu"):
        self.runs, self.size, self.speed, self.noise, self.device = runs, size, speed, noise, device
        self.low = low
        self.gen = torch.Generator(device).manual_seed(seed)
        self.pos = torch.zeros(runs, balls, 2, device=device)
        self.vel = torch.zeros(runs, balls, 2, device=device)
        self.sigma = torch.zeros(runs, device=device)
        self.reset(torch.ones(runs, balls, dtype=torch.bool, device=device))

    def draw(self, *shape, low=0.0, high=1.0):
        """Uniform draws in [low, high)."""
        return low + (high - low) * torch.rand(*shape, generator=self.gen, device=self.device)

    def frame(self):
        """The clean frame (runs, size, size): the background is low."""
        frame = self.paint(self.pos, torch.ones(self.pos.shape[:2], dtype=torch.bool, device=self.device))
        return frame.clamp(min=self.low)

    def paint(self, pos, mask):
        """Frames with +1 at each masked ball's pixel; pos is (runs, balls, 2) as (x, y)."""
        out = -torch.ones(self.runs, self.size, self.size, device=self.device)
        cell = pos.floor().long().clamp(0, self.size - 1)
        run = torch.arange(self.runs, device=self.device)[:, None].expand_as(mask)
        out[run[mask], cell[..., 1][mask], cell[..., 0][mask]] = 1.0
        return out

    def reset(self, mask):
        """New episodes for the masked balls: entry on a random side, heading inward within ±60°."""
        shape, n = mask.shape, self.size
        side = torch.randint(4, shape, generator=self.gen, device=self.device)
        along = self.draw(*shape, high=n)
        edge = torch.where(side % 2 == 0, torch.zeros_like(along), torch.full_like(along, n - 1e-3))

        # Sides 0/1 are left/right (x fixed), 2/3 top/bottom (y fixed); the normal points inward
        pos = torch.where((side < 2)[..., None], torch.stack([edge, along], -1),
            torch.stack([along, edge], -1))
        normal = torch.tensor([0.0, math.pi, math.pi / 2, -math.pi / 2], device=self.device)[side]
        angle = normal + self.draw(*shape, low=-math.pi / 3, high=math.pi / 3)
        speed = self.draw(*shape, low=self.speed[0], high=self.speed[1])
        vel = speed[..., None] * torch.stack([angle.cos(), angle.sin()], -1)

        self.pos = torch.where(mask[..., None], pos, self.pos)
        self.vel = torch.where(mask[..., None], vel, self.vel)
        self.sigma = torch.where(mask.any(1), self.draw(self.runs, high=self.noise), self.sigma)

    def ahead(self, steps):
        """Where each ball will be after each of `steps` (runs, balls, steps, 2), and whether it is on the grid."""
        ahead = self.pos[:, :, None] + steps[:, None] * self.vel[:, :, None]
        return ahead, self.inside(ahead)

    def inside(self, pos):
        """Which balls are still on the grid."""
        return ((pos >= 0) & (pos < self.size)).all(-1)

    def step(self):
        """Move every ball one step; balls that left start new episodes."""
        self.pos = self.pos + self.vel
        self.reset(~self.inside(self.pos))

    def targets(self, horizons):
        """(runs, len(horizons), size, size): +1 where a ball of this episode will be within h steps."""
        n, steps = self.size, torch.arange(1, max(horizons) + 1, device=self.device)
        ahead, inside = self.ahead(steps)
        cell = ahead.floor().long().clamp(0, n - 1)
        run = torch.arange(self.runs, device=self.device)[:, None, None].expand_as(inside)
        index = (run * n + cell[..., 1]) * n + cell[..., 0]

        # The first step at which a ball reaches each pixel, then +1 wherever that is within h
        first = torch.full((self.runs * n * n,), len(steps) + 1, device=self.device)
        first.scatter_reduce_(0, index[inside], steps.expand_as(inside)[inside], "amin")
        h = torch.tensor(horizons, device=self.device)
        return torch.where(first.view(self.runs, 1, n, n) <= h[:, None, None], 1.0, -1.0)


class Bounce(Straight):
    """Balls bounce off the walls; an episode ends after a drawn number of steps (`life`)."""

    def __init__(self, *args, life=(30, 60), **kwargs):
        self.life = life
        super().__init__(*args, **kwargs)

    def reset(self, mask):
        """New episodes as in Straight, each with a fresh life."""
        super().reset(mask)
        left = torch.randint(*self.life, mask.shape, generator=self.gen, device=self.device).float()
        self.left = torch.where(mask, left, getattr(self, "left", left))

    def fold(self, pos):
        """Reflect positions into the grid: walls act as mirrors."""
        n = self.size
        m = pos % (2 * n)
        return torch.where(m < n, m, 2 * n - m).clamp(0, n - 1e-3)

    def ahead(self, steps):
        """Future positions with bounces; steps past the episode's end do not count."""
        ahead = self.fold(self.pos[:, :, None] + steps[:, None] * self.vel[:, :, None])
        return ahead, steps <= self.left[..., None]

    def step(self):
        """Move and bounce every ball; balls whose life is over start new episodes."""
        n, pos = self.size, self.pos + self.vel
        out = (pos < 0) | (pos >= n)
        self.vel = torch.where(out, -self.vel, self.vel)
        self.pos, self.left = self.fold(pos), self.left - 1
        self.reset(self.left <= 0)


class Occluded(Straight):
    """Straight balls, hidden while inside a band of columns (the occluder); targets still count there."""

    def __init__(self, *args, band=(6, 10), **kwargs):
        super().__init__(*args, **kwargs)
        self.hidden = torch.zeros(self.size, self.size, dtype=torch.bool, device=self.device)
        self.hidden[:, band[0]:band[1]] = True

    def frame(self):
        """The clean frame with the occluder's pixels at the background level."""
        return super().frame().masked_fill(self.hidden, self.low)


class Gravity(Straight):
    """Balls fall: a constant pull adds to the velocity every step, so paths curve."""

    def __init__(self, *args, pull=0.04, **kwargs):
        self.pull = pull
        super().__init__(*args, **kwargs)

    def ahead(self, steps):
        """Future positions under the pull: p + k v + g k (k + 1) / 2, downward (+y)."""
        k = steps[:, None].float()
        g = torch.tensor([0.0, self.pull], device=self.device)
        ahead = self.pos[:, :, None] + k * self.vel[:, :, None] + g * k * (k + 1) / 2
        return ahead, self.inside(ahead)

    def step(self):
        """Pull, then move; balls that left start new episodes."""
        self.vel = self.vel + torch.tensor([0.0, self.pull], device=self.device)
        super().step()


class Wave(Straight):
    """Balls weave: a sine across their line of travel (amplitude in px, period in steps)."""

    def __init__(self, *args, amplitude=1.5, period=12, **kwargs):
        self.amplitude, self.omega = amplitude, 2 * math.pi / period
        super().__init__(*args, **kwargs)

    def reset(self, mask):
        """New episodes as in Straight; the weave starts on the line."""
        super().reset(mask)
        self.base = torch.where(mask[..., None], self.pos, getattr(self, "base", self.pos))
        self.phase = torch.where(mask, torch.zeros_like(mask, dtype=torch.float), getattr(self, "phase",
            torch.zeros_like(mask, dtype=torch.float)))

    def weave(self, base, phase):
        """Position: the line point plus the sine across the line."""
        across = torch.stack([-self.vel[..., 1], self.vel[..., 0]], -1)
        across = across / across.norm(dim=-1, keepdim=True)
        return base + self.amplitude * across[..., None, :] * torch.sin(phase)[..., None] if base.dim() == 4 \
            else base + self.amplitude * across * torch.sin(phase)[..., None]

    def ahead(self, steps):
        """Future positions along the weave."""
        k = steps[:, None].float()
        base = self.base[:, :, None] + k * self.vel[:, :, None]
        ahead = self.weave(base, self.phase[..., None] + self.omega * steps)
        return ahead, self.inside(ahead)

    def step(self):
        """Advance the line and the weave; balls that left start new episodes."""
        self.base, self.phase = self.base + self.vel, self.phase + self.omega
        self.pos = self.weave(self.base, self.phase)
        self.reset(~self.inside(self.pos))


class Reverse(Straight):
    """Balls turn back once, at a drawn step of their episode (`turn`)."""

    def __init__(self, *args, turn=(4, 14), **kwargs):
        self.turn_range = turn
        super().__init__(*args, **kwargs)

    def reset(self, mask):
        """New episodes as in Straight, each with a fresh turn."""
        super().reset(mask)
        turn = torch.randint(*self.turn_range, mask.shape, generator=self.gen, device=self.device).float()
        self.turn = torch.where(mask, turn, getattr(self, "turn", turn))

    def ahead(self, steps):
        """Future positions: straight to the turn, then back."""
        at = torch.where(self.turn > 0, self.turn - 1, torch.full_like(self.turn, 1e9))[..., None, None]
        k = steps[:, None].float()
        v = self.vel[:, :, None]
        ahead = self.pos[:, :, None] + torch.minimum(k, at) * v - (k - at).clamp(min=0) * v
        return ahead, self.inside(ahead)

    def step(self):
        """Turn back where due, then move."""
        self.turn = self.turn - 1
        self.vel = torch.where((self.turn == 0)[..., None], -self.vel, self.vel)
        super().step()


class Brake(Straight):
    """Balls slow down steadily, stop after a drawn number of steps (`stop`), then speed up back the way they
    came: a constant pull against their first direction."""

    def __init__(self, *args, stop=(6, 14), **kwargs):
        self.stop = stop
        super().__init__(*args, **kwargs)

    def reset(self, mask):
        """New episodes as in Straight, each with a pull that stops the ball after its drawn steps."""
        super().reset(mask)
        steps = torch.randint(*self.stop, mask.shape, generator=self.gen, device=self.device).float()
        pull = -self.vel / steps[..., None]
        self.pull = torch.where(mask[..., None], pull, getattr(self, "pull", pull))

    def ahead(self, steps):
        """Future positions under the pull: p + k v + a k (k + 1) / 2."""
        k = steps[:, None].float()
        a = self.pull[:, :, None]
        ahead = self.pos[:, :, None] + k * self.vel[:, :, None] + a * k * (k + 1) / 2
        return ahead, self.inside(ahead)

    def step(self):
        """Pull, then move; balls that left start new episodes."""
        self.vel = self.vel + self.pull
        super().step()


class Joystick(Straight):
    """A ball steered by a mode signal: stop, up, down, left, right. The mode switches at random (`switch` per
    step), the ball stops at walls, and an episode ends after a drawn number of steps (`life`). The coming
    modes are drawn ahead (`plan`), so targets follow the true path; `mode` is the one applied next."""

    DIRS = [(0.0, 0.0), (0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)]  # (x, y) per mode

    def __init__(self, *args, switch=0.15, life=(40, 80), plan=16, **kwargs):
        self.switch, self.life, self.span = switch, life, plan
        super().__init__(*args, **kwargs)

    @property
    def mode(self):
        return self.plan[:, 0]

    def next_modes(self, last):
        """One more step of modes: keep the last, or switch with probability `switch` to a random one."""
        new = torch.randint(5, last.shape, generator=self.gen, device=self.device)
        return torch.where(self.draw(*last.shape) < self.switch, new, last)

    def reset(self, mask):
        """New episodes: a random start inside, speed and life drawn, a fresh plan of modes."""
        super().reset(mask)
        run = mask.any(1)
        start = self.draw(self.runs, 1, 2, low=1.0, high=self.size - 1.0)
        self.pos = torch.where(mask[..., None], start, self.pos)
        speed = self.draw(self.runs, low=self.speed[0], high=self.speed[1])
        self.rate = torch.where(run, speed, getattr(self, "rate", speed))
        left = torch.randint(*self.life, (self.runs,), generator=self.gen, device=self.device).float()
        self.left = torch.where(run, left, getattr(self, "left", left))
        plan = [torch.randint(5, (self.runs,), generator=self.gen, device=self.device)]
        for _ in range(self.span - 1):
            plan.append(self.next_modes(plan[-1]))
        plan = torch.stack(plan, 1)
        self.plan = torch.where(run[:, None], plan, getattr(self, "plan", plan))
        self.vel = self.velocity(self.mode)

    def velocity(self, mode):
        """(runs, 1, 2) velocity of each run's ball under a mode."""
        dirs = torch.tensor(self.DIRS, device=self.device)
        return (dirs[mode] * self.rate[:, None])[:, None]

    def move(self, pos, mode):
        """One step under a mode, stopping at the walls."""
        return (pos + self.velocity(mode)).clamp(0, self.size - 1e-3)

    def ahead(self, steps):
        """Future positions along the planned modes; steps past the episode's end do not count."""
        pos, out = self.pos, []
        for k in range(int(steps.max())):
            pos = self.move(pos, self.plan[:, k])
            out.append(pos)
        ahead = torch.stack(out, 2)[:, :, steps - 1]
        return ahead, (steps <= self.left[:, None])[:, None].expand(-1, ahead.shape[1], -1)

    def step(self):
        """Move under the current mode, roll the plan on; episodes whose life is over start anew."""
        self.pos = self.move(self.pos, self.mode)
        self.plan = torch.cat([self.plan[:, 1:], self.next_modes(self.plan[:, -1])[:, None]], 1)
        self.vel, self.left = self.velocity(self.mode), self.left - 1
        self.reset((self.left <= 0)[:, None])


class Paddle(Straight):
    """A ball falls from the top, bouncing off the side walls, to a paddle on the bottom row that a mode moves:
    stay, left, right (1 px a step). Ball and paddle share the frame. When the ball reaches the bottom row it shows
    there one step, the landing counts as caught if the paddle (`width` px) is under it, and a new ball starts.
    With `auto`, the mode switches at random (`switch` per step), for training; else a policy sets `mode`."""

    MOVES = [0, -1, 1]  # paddle x step per mode

    def __init__(self, *args, width=3, switch=0.15, auto=True, **kwargs):
        self.width, self.switch, self.auto = width, switch, auto
        super().__init__(*args, **kwargs)
        self.paddle = torch.randint(self.size, (self.runs,), generator=self.gen, device=self.device)
        self.mode = torch.zeros(self.runs, dtype=torch.long, device=self.device)
        self.landed = torch.zeros(self.runs, dtype=torch.bool, device=self.device)
        self.caught = torch.zeros_like(self.landed)

    @property
    def reward(self):
        """The last step's reward: +1 for a catch, -1 for a miss, else 0."""
        return self.caught.float() - (self.landed & ~self.caught).float()

    def frame(self):
        """The ball's pixel and the paddle's pixels on the bottom row; the background is low."""
        out = super().frame()
        cols = torch.arange(self.size, device=self.device)
        under = (cols - self.paddle[:, None]).abs() <= self.width // 2
        out[:, -1] = torch.where(under, 1.0, out[:, -1])
        return out

    def reset(self, mask):
        """New balls at a random spot on the top row, heading down within ±45°."""
        shape = mask.shape
        pos = torch.stack([self.draw(*shape, high=self.size), torch.zeros(shape, device=self.device)], -1)
        angle = math.pi / 2 + self.draw(*shape, low=-math.pi / 4, high=math.pi / 4)
        speed = self.draw(*shape, low=self.speed[0], high=self.speed[1])
        vel = speed[..., None] * torch.stack([angle.cos(), angle.sin()], -1)
        self.pos = torch.where(mask[..., None], pos, self.pos)
        self.vel = torch.where(mask[..., None], vel, self.vel)
        self.sigma = torch.where(mask.any(1), self.draw(self.runs, high=self.noise), self.sigma)

    def expert(self):
        """The reference policy from the truth: move toward the ball's column."""
        col = self.pos[:, 0, 0].floor().long()
        return torch.where(self.paddle > col, 1, torch.where(self.paddle < col, 2, 0))

    def step(self):
        """Move the paddle by its mode and the ball (bouncing off the sides); score and replace landed balls."""
        n = self.size
        move = torch.tensor(self.MOVES, device=self.device)[self.mode]
        self.paddle = (self.paddle + move).clamp(0, n - 1)
        if self.auto:
            new = torch.randint(3, (self.runs,), generator=self.gen, device=self.device)
            self.mode = torch.where(self.draw(self.runs) < self.switch, new, self.mode)
        gone = self.landed.clone()
        pos = self.pos + self.vel
        x = pos[..., 0]
        self.vel[..., 0] = torch.where((x < 0) | (x >= n), -self.vel[..., 0], self.vel[..., 0])
        x = torch.where(x < 0, -x, torch.where(x >= n, 2 * n - 1e-3 - x, x))
        y = pos[..., 1].clamp(max=n - 0.5)
        self.pos = torch.stack([x, y], -1)
        self.landed = (y >= n - 1).any(1) & ~gone
        hit = (self.pos[:, 0, 0].floor().long() - self.paddle).abs() <= self.width // 2
        self.caught = self.landed & hit
        self.reset(gone[:, None].expand(-1, self.pos.shape[1]))


class Dodge(Paddle):
    """The paddle world with the opposite goal: a ball that hits the paddle scores -1, a miss nothing."""

    @property
    def reward(self):
        """The last step's reward: -1 for a hit."""
        return -self.caught.float()

    def expert(self):
        """The reference policy from the truth: move away from the ball's column."""
        col = self.pos[:, 0, 0].floor().long()
        return torch.where(self.paddle > col, 2, 1)


class Reach(Straight):
    """A ball steered by a mode (stop, up, down, left, right; 1 px a step, stopping at walls) toward a goal
    pixel; reaching it scores +1 and the goal moves elsewhere. Ball and goal share the frame. With `auto`, the
    mode switches at random (`switch` per step), for training; else a policy sets `mode`."""

    DIRS = Joystick.DIRS

    def __init__(self, *args, switch=0.15, auto=True, **kwargs):
        self.switch, self.auto = switch, auto
        super().__init__(*args, **kwargs)
        self.mode = torch.zeros(self.runs, dtype=torch.long, device=self.device)
        self.goal = torch.randint(self.size, (self.runs, 2), generator=self.gen, device=self.device)
        self.hit = torch.zeros(self.runs, dtype=torch.bool, device=self.device)

    def reset(self, mask):
        """The ball starts at a random pixel, at rest."""
        super().reset(mask)
        start = torch.randint(self.size, mask.shape + (2,), generator=self.gen, device=self.device).float() + 0.5
        self.pos = torch.where(mask[..., None], start, self.pos)
        self.vel = torch.zeros_like(self.vel)

    def frame(self):
        """The ball's pixel and the goal's pixel; the background is low."""
        out = super().frame()
        out[torch.arange(self.runs, device=self.device), self.goal[:, 1], self.goal[:, 0]] = 1.0
        return out

    @property
    def reward(self):
        """The last step's reward: +1 where the ball reached the goal."""
        return self.hit.float()

    def ahead(self, steps):
        """Future positions under the held mode, stopping at walls."""
        d = torch.tensor(self.DIRS, device=self.device)[self.mode][:, None, None]
        ahead = (self.pos[:, :, None] + steps[:, None].float() * d).clamp(0, self.size - 1e-3)
        return ahead, self.inside(ahead)

    def expert(self):
        """The reference policy from the truth: toward the goal, across first."""
        cell = self.pos[:, 0].floor().long()
        dx, dy = self.goal[:, 0] - cell[:, 0], self.goal[:, 1] - cell[:, 1]
        return torch.where(dx > 0, 4, torch.where(dx < 0, 3, torch.where(dy > 0, 2, torch.where(dy < 0, 1, 0))))

    def step(self):
        """Move the ball by its mode; score and move reached goals; with `auto`, maybe switch the mode."""
        d = torch.tensor(self.DIRS, device=self.device)[self.mode]
        self.pos = (self.pos + d[:, None]).clamp(0, self.size - 1e-3)
        self.hit = (self.pos[:, 0].floor().long() == self.goal).all(1)
        new = torch.randint(self.size, (self.runs, 2), generator=self.gen, device=self.device)
        self.goal = torch.where(self.hit[:, None], new, self.goal)
        if self.auto:
            switch = torch.randint(5, (self.runs,), generator=self.gen, device=self.device)
            self.mode = torch.where(self.draw(self.runs) < self.switch, switch, self.mode)
