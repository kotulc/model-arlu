"""Tiny worlds for testing how agents learn to act, many independent copies at once.

A frame is 14 inputs: 12 places (one-hot) and two bits, -1 to +1 with noise. Actions: left, right,
stay. A trial ends at a reward (or an end of the corridor), and the next one starts at once.
"""
import torch


INPUTS, ACTIONS, NOISE, SWAP = 14, 3, 0.1, 3000
WORLDS = dict(  # corridor length, start, reward per step of a perfect policy
    xor=(2, 0, 1.0),  # no corridor: the right answer is the XOR of two inputs, at once
    walk=(7, 0, 1 / 6),  # reward at the far end
    trap=(6, 1, 1 / 4),  # a penalty next door, a reward further away
    goal=(7, 3, 1 / 3),  # the visible bit says which end is right; the other is punished
    cue=(5, 2, 1 / 2),  # the same, but the bit shows only on the first step
    key=(5, 2, 1 / 6),  # first the left end (key, visible), then the right one (door)
    swap=(7, 3, 1 / 3),  # the end that pays changes every SWAP steps, without notice
    far=(12, 0, 1 / 11),  # a longer walk
    lure=(8, 1, 1 / 6),  # a small reward next door, a large one far away
    recall=(9, 4, 1 / 4),  # cue, with four steps to remember it
    hidden=(5, 2, 1 / 6),  # key, but whether it is held can't be seen
    xgoal=(7, 3, 1 / 3),  # goal, but the right end is the XOR of two bits
    noisy=(7, 3, 1 / 3),  # goal, with six random inputs
    casino=(7, 3, 1 / 6))  # left: plus or minus 1 by luck; right: a sure 0.5
DEEP = dict(  # worlds where no two inputs together are enough
    pick=(3, 1, 1.0),  # six random bits say which way is right, at once: the first says whether to believe the second or the third
    pick4=(3, 1, 1.0),  # the first two say which of the other four to believe
    odd=(3, 1, 1.0))  # whether the first three are odd


class World:
    """B copies of one world."""

    def __init__(self, name, B, gen):
        self.name, self.B, self.gen, self.time = name, B, gen, 0
        self.L, self.start, self.best = (WORLDS | DEEP)[name]
        self.pos, self.bit, self.two = (torch.zeros(B, dtype=torch.long) for _ in range(3))
        self.bits = torch.zeros(B, 6, dtype=torch.long)
        self.reset(torch.ones(B, dtype=torch.bool))

    def coin(self):
        """A random bit per copy."""
        return torch.randint(0, 2, (self.B,), generator=self.gen)

    def reset(self, end):
        """New trials where the last one ended."""
        start = self.coin() if self.name == "xor" else torch.full_like(self.pos, self.start)
        bit = torch.zeros_like(self.bit) if self.name in ("key", "hidden") else self.coin()
        self.pos = torch.where(end, start, self.pos)
        self.bit = torch.where(end, bit, self.bit)
        self.two, self.fresh = torch.where(end, self.coin(), self.two), end
        if self.name in DEEP:
            b = self.bits = torch.where(end[:, None], torch.randint(0, 2, (self.B, 6), generator=self.gen), self.bits)
            which = dict(pick=2 - b[:, 0], pick4=2 + 2 * b[:, 0] + b[:, 1]).get(self.name)
            self.bit = b[:, :3].sum(1) % 2 if which is None else b.gather(1, which[:, None])[:, 0]

    def see(self):
        """Frames (B, INPUTS)."""
        x, bit = -torch.ones(self.B, INPUTS), 2.0 * self.bit - 1
        x[torch.arange(self.B), self.pos] = 1.0
        if self.name in ("cue", "recall"):
            x[:, 12] = bit * self.fresh
        elif self.name in ("xor", "goal", "key", "xgoal", "noisy"):
            x[:, 12] = bit
        if self.name == "xgoal":
            x[:, 13] = 2.0 * self.two - 1
        if self.name in DEEP:
            x[:, 6:12] = 2.0 * self.bits - 1
        if self.name == "noisy":
            x[:, [7, 8, 9, 10, 11, 13]] = 2.0 * torch.randint(0, 2, (self.B, 6),
                generator=self.gen) - 1
        return x + NOISE * torch.randn(x.shape, generator=self.gen)

    def step(self, a):
        """Frames and rewards after actions a (B,)."""
        self.time += 1
        name, bit = self.name, self.bit == 1
        if name == "xor":
            r = torch.where(a == 2, 0.0, torch.where(a == (self.pos ^ self.bit), 1.0, -1.0))
            self.reset(torch.ones(self.B, dtype=torch.bool))
            return self.see(), r

        self.pos = (self.pos + (a == 1).long() - (a == 0).long()).clamp(0, self.L - 1)
        left, right = (self.pos == 0).float(), (self.pos == self.L - 1).float()
        end = left + right > 0
        if name in ("key", "hidden"):
            self.bit = self.bit | (left > 0)
            r = right * (self.bit == 1)
            end = r > 0
        elif name in ("walk", "far"):
            r, end = right, right > 0
        elif name == "trap":
            r = right - left
        elif name == "lure":
            r = right + 0.05 * left
        elif name == "casino":
            r = 0.5 * right + left * (2.0 * self.coin() - 1)
        elif name == "swap":
            r = left if (self.time // SWAP) % 2 else right
        else:  # one end is right, the other is punished
            side = bit != (self.two == 1) if name == "xgoal" else bit
            r = torch.where(side, right - left, left - right)
        self.reset(end)
        return self.see(), r
