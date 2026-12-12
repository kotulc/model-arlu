"""Environments for agents: frames (C, H, W) flattened with Gaussian noise, discrete actions.

Interface: `reset() -> frame`, `step(action) -> (frame, reward)`, `oracle() -> action` (a good
hand-written policy, for normalising scores); attributes `shape`, `actions`, `wrap` (the frame
wraps at its edges).

- forage: ring of 32 pixels; channels agent and food (bumps); actions move the agent -1, 0, +1.
  Reaching the food: +1, and it reappears at random on the next step.
- catch: 10 x 12 grid; channels paddle (3 wide, bottom row) and ball. The ball falls a row per
  step with a sideways drift of -1, 0 or +1 (bouncing off the walls); the paddle moves -1, 0,
  +1. At the bottom: +1 if caught, -1 if missed; a new ball starts at the top.
- chase: 8 x 8 torus; channels agent and food (pixels); actions stay, up, down, left, right.
  Reaching the food: +1, and it reappears at random on the next step.
- avoid: 10 x 8 grid; channels agent (bottom row) and rocks. A rock starts at a random top
  column with probability 0.3 per step and falls a row per step; actions move -1, 0, +1. A rock
  reaching the agent: -1 (rewards only negative).
"""
import numpy as np
import torch


SIGMA = 0.1
BUMP = (0.5, 1.0, 0.5)


class Env:
    """Shared noise and frame handling."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def noisy(self, F):
        """Flattened frame with observation noise."""
        return torch.as_tensor(F.reshape(-1) + SIGMA * self.rng.standard_normal(F.size))


class Forage(Env):
    """Agent and food on a ring."""

    shape, actions, wrap, P = (2, 1, 32), 3, True, 32

    def reset(self):
        """Random agent and food positions."""
        self.agent, self.food = 0, int(self.rng.integers(1, self.P))
        return self.frame()

    def frame(self):
        """Agent and food bumps."""
        F = np.zeros(self.shape)
        for c, pos in enumerate((self.agent, self.food)):
            for j, v in enumerate(BUMP):
                F[c, 0, (pos + j - 1) % self.P] += v
        return self.noisy(F)

    def step(self, a):
        """Move; +1 on reaching the food, which reappears on the next step."""
        if self.agent == self.food:
            self.food = int((self.agent + self.rng.integers(1, self.P)) % self.P)
        self.agent = (self.agent + a - 1) % self.P
        return self.frame(), float(self.agent == self.food)

    def oracle(self):
        """Toward the food the short way."""
        d = (self.food - self.agent) % self.P
        return 1 if d == 0 else 2 if d <= self.P // 2 else 0


class Catch(Env):
    """A falling, drifting ball and a paddle."""

    shape, actions, wrap, H, W = (2, 10, 12), 3, False, 10, 12

    def reset(self):
        """Paddle in the middle, a new ball."""
        self.paddle = self.W // 2
        self.new_ball()
        return self.frame()

    def new_ball(self):
        """Ball at the top, random column and drift."""
        self.by, self.bx, self.vx = 0, int(self.rng.integers(self.W)), int(self.rng.integers(3)) - 1

    def frame(self):
        """Paddle and ball pixels."""
        F = np.zeros(self.shape)
        F[0, self.H - 1, max(self.paddle - 1, 0):self.paddle + 2] = 1.0
        F[1, self.by, self.bx] = 1.0
        return self.noisy(F)

    def step(self, a):
        """Move the paddle and the ball; reward at the bottom row."""
        self.paddle = int(np.clip(self.paddle + a - 1, 0, self.W - 1))
        if self.by == self.H - 1:
            self.new_ball()
            return self.frame(), 0.0
        self.by += 1
        if not 0 <= self.bx + self.vx < self.W:
            self.vx = -self.vx
        self.bx += self.vx
        r = 0.0
        if self.by == self.H - 1:
            r = 1.0 if abs(self.bx - self.paddle) <= 1 else -1.0
        return self.frame(), r

    def oracle(self):
        """Toward the ball's column."""
        return 1 + int(np.sign(self.bx - self.paddle))


class Chase(Env):
    """Agent and food on a torus."""

    shape, actions, wrap, H, W = (2, 8, 8), 5, True, 8, 8
    MOVES = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))

    def reset(self):
        """Agent at the origin, food elsewhere."""
        self.agent = (0, 0)
        self.place()
        return self.frame()

    def place(self):
        """Food at a random cell other than the agent's."""
        while (food := tuple(int(v) for v in self.rng.integers((self.H, self.W)))) == self.agent:
            pass
        self.food = food

    def frame(self):
        """Agent and food pixels."""
        F = np.zeros(self.shape)
        F[0][self.agent], F[1][self.food] = 1.0, 1.0
        return self.noisy(F)

    def step(self, a):
        """Move the agent; +1 on reaching the food, which reappears on the next step."""
        if self.agent == self.food:
            self.place()
        dy, dx = self.MOVES[a]
        self.agent = ((self.agent[0] + dy) % self.H, (self.agent[1] + dx) % self.W)
        return self.frame(), float(self.agent == self.food)

    def oracle(self):
        """Toward the food the short way, rows first."""
        for axis, size, back, fwd in ((0, self.H, 1, 2), (1, self.W, 3, 4)):
            d = (self.food[axis] - self.agent[axis]) % size
            if d:
                return fwd if d <= size // 2 else back
        return 0


class Avoid(Env):
    """Falling rocks to dodge."""

    shape, actions, wrap, H, W, RATE = (2, 10, 8), 3, False, 10, 8, 0.3

    def reset(self):
        """Agent in the middle, no rocks."""
        self.agent, self.rocks = self.W // 2, np.zeros((self.H, self.W))
        return self.frame()

    def frame(self):
        """Agent and rock pixels."""
        F = np.zeros(self.shape)
        F[0, self.H - 1, self.agent], F[1] = 1.0, self.rocks
        return self.noisy(F)

    def step(self, a):
        """Move the agent, drop the rocks a row, maybe start one; -1 if one lands on it."""
        self.agent = int(np.clip(self.agent + a - 1, 0, self.W - 1))
        self.rocks = np.roll(self.rocks, 1, 0)
        self.rocks[0] = 0.0
        if self.rng.random() < self.RATE:
            self.rocks[0, self.rng.integers(self.W)] = 1.0
        return self.frame(), -float(self.rocks[self.H - 1, self.agent])

    def oracle(self):
        """Stay if no rock is about to land, else the nearest safe move."""
        safe = [a for a in (1, 0, 2) if not self.rocks[self.H - 2, np.clip(self.agent + a - 1, 0,
            self.W - 1)]]
        return safe[0] if safe else 1


ENVS = {"forage": Forage, "catch": Catch, "chase": Chase, "avoid": Avoid}
