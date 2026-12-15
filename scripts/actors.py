"""The earlier agent of scripts/act.py: one circuit with an answer per action, as one large tensor.

Kept because the first table of docs/studies/agent/act.md comes from it.

Every agent is one population: CROWD small random circuits (traits within the BOUNDS of crowd.py)
that all learn from every step. Cells 0 to 2 of a circuit answer how much reward follows each
action; the circuit with the least recent error chooses, with random moves in between.

- Target: the reward plus the discounted best answer for the next frame.
- Scale: frames and targets are mapped to -1..+1 by the running range of each (one per kind of
  signal), so nothing depends on the units of inputs or rewards.
- Exploration: now and then a random move, kept up for a random while.
- Learning: the acted answer by its error, hidden cells by the same error with the sign of that
  answer's weight on them (a random one where it is about 0), now or for what they did a few steps
  ago (their delay). Normalized LMS.

CASES switch these parts off one at a time. Many agents run as one tensor, each with its own life.
Score: reward per step in the last quarter (random moves included), 1 = perfect policy.

Usage: python scripts/actors.py [WORKERS] -> results/agent/actors.json (saved as runs finish)
"""
import json
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F

from crowd import BOUNDS, FAINT, R
from suite import OUT, lower_priority
from worlds import ACTIONS, INPUTS, WORLDS, World


CROWD, CELLS, PASSES = 16, BOUNDS["size"][1], 4
GAMMA, WHIM, HOLD = 0.9, 0.1, 0.7  # discount; share of random moves; chance to keep one up
RATE, FORGET = 0.002, 0.001  # of the recent error; of the running ranges
STEPS, AGENTS, SEED, BAR = 10000, 24, 900, 0.35
CASES = {
    "all parts": {},
    "rewards x 0.01": dict(unit=0.01),
    "fixed scale": dict(scaled=False),
    "fixed scale, rewards x 0.01": dict(scaled=False, unit=0.01),
    "single random moves": dict(hold=0.0),
    "next reward only": dict(after=False),
    "random signs": dict(signs=False),
    "one circuit": dict(crowd=1),
    "pruned to one": dict(prune=500)}


class Range:
    """Running range of a signal: takes in new extremes at once and forgets old ones slowly."""

    def __init__(self, B):
        self.low, self.high = torch.zeros(B), torch.zeros(B)

    def widen(self, low, high):
        """Take in the newest lowest and highest values (B,)."""
        back = FORGET * (self.high - self.low)
        self.low, self.high = (self.low + back).minimum(low), (self.high - back).maximum(high)

    def scale(self, v):
        """Values (B, n) in real units as -1 to +1."""
        span = (self.high - self.low).clamp(min=1e-9)[:, None]
        return (2 * (v - self.low[:, None]) / span - 1).clamp(-1, 1)

    def real(self, z):
        """Answers (B, n) as values in real units."""
        return self.low[:, None] + (z.clamp(-1, 1) + 1) / 2 * (self.high - self.low)[:, None]


class Actors:
    """B agents of `crowd` circuits each."""

    def __init__(self, B, gen, crowd=CROWD, scaled=True, hold=HOLD, after=True, prune=0,
            signs=True):
        self.B, self.M, self.gen, self.prune = B, crowd, gen, prune
        self.scaled, self.hold, self.after, self.signs = scaled, hold, after, signs
        N, T = B * crowd, CELLS
        rand = lambda *size: torch.rand(size, generator=gen)
        trait = {k: low + (high - low) * rand(N) for k, (low, high) in BOUNDS.items()}
        trait |= {k: BOUNDS[k][0] * (BOUNDS[k][1] / BOUNDS[k][0]) ** rand(N) for k in ("eta",
            "scale")}

        # Wiring: a constant, the frame, (some cells) the last step, and the circuit's other cells
        alive = (torch.arange(T) < trait["size"].round()[:, None]).float()
        recall = (rand(N, T) < trait["recall"][:, None]).float()
        recall[:, :ACTIONS] = 1.0
        cells = alive[:, None].expand(-1, T, -1)
        last = torch.cat([torch.ones(N, T, INPUTS + ACTIONS), cells], 2) * recall[..., None]
        self.mask = torch.cat([torch.ones(N, T, 1 + INPUTS), last, cells * (1 - torch.eye(T))],
            2) * alive[..., None]
        self.alive, self.eta, self.still = alive, trait["eta"], self.mask.shape[2] - T

        # First weights, the sign each cell gives each action's error, and the cells' delays
        n = self.mask.sum(2, keepdim=True).clamp(min=1)
        self.w = torch.randn(self.mask.shape, generator=gen) * self.mask / n ** 0.5
        self.w *= trait["scale"][:, None, None]
        self.w[..., 0] = 0.0
        self.ear = torch.randn((N, T, ACTIONS), generator=gen).sign()
        delay = (1 - rand(N, T).clamp(min=1e-9).log2()).floor()  # 1 with chance 1/2, 2 with 1/4, ...
        self.delay = delay.minimum(trait["far"].round()[:, None])
        self.delay[:, :ACTIONS] = 0

        self.memory = torch.zeros(N, INPUTS + ACTIONS + T)
        self.error, self.live = torch.zeros(B, crowd), torch.ones(B, crowd, dtype=torch.bool)
        self.frames, self.values, self.past, self.time = Range(B), Range(B), [], 0
        self.whim, self.move = torch.zeros(B, dtype=torch.bool), torch.zeros(B, dtype=torch.long)

    def think(self, x):
        """Everything the circuits read for frames x (B, INPUTS), and their cells' outputs."""
        N = len(self.w)
        read = torch.cat([torch.ones(N, 1), x.repeat_interleave(self.M, 0), self.memory], 1)
        still, z = (self.w[..., :self.still] @ read[..., None])[..., 0], torch.zeros(N, CELLS)
        for _ in range(PASSES):
            now = z
            z = R * torch.tanh((still + (self.w[..., self.still:] @ now[..., None])[..., 0]) / R)
        return torch.cat([read, now], 1), z

    def targets(self, r, z):
        """What the last answers (B, M) should have been, given rewards r and the answers z now."""
        best = z[:, :ACTIONS].amax(1).reshape(self.B, self.M)
        r = r[:, None]
        if not self.scaled:  # by hand: keeps the sum of discounted rewards within -1 to +1
            y = (1 - GAMMA) * r + GAMMA * best if self.after else torch.where(r != 0, r,
                GAMMA * best)
            return y
        later = GAMMA * self.values.real(best)
        y = r + later if self.after else torch.where(r != 0, r.expand_as(later), later)
        led = y.gather(1, self.lead[:, None])[:, 0]
        self.values.widen(led, led)
        return self.values.scale(y)

    def learn(self, r, z):
        """Correct the last action's answers, and hidden cells for now or an earlier step."""
        every, (_, past, a) = torch.arange(len(self.w)), self.past[0]
        e = self.targets(r, z).flatten() - past[every, a]
        self.error += RATE * ((e * e).reshape(self.B, self.M) - self.error)
        ear, w = self.ear[every, :, a], self.w[every, a]
        e, hidden = e[:, None], self.alive.clone()
        hidden[:, :ACTIONS] = 0.0
        for d, (read, out, _) in enumerate(self.past):
            sign = ear
            if self.signs and d < 2:  # the answer's weight on what the cell does now, or did last
                use = w[:, -CELLS:] if d == 0 else w[:, self.still - CELLS:self.still]
                sign = torch.where(use.abs() > FAINT, use.sign(), ear)
            push = e * sign * hidden * ((self.delay == d) | (d == 0)) * (1 - (out / R) ** 2)
            if d == 0:
                push[every, a] = e[:, 0]
            g = self.eta[:, None] * push / (read * read).sum(1, keepdim=True)
            self.w += g[..., None] * read[:, None] * self.mask

    def step(self, x, r):
        """Actions (B,) for frames x (B, INPUTS), after learning from the rewards r just received."""
        every = torch.arange(self.B)
        if self.scaled:
            if not self.time:
                self.frames.low, self.frames.high = x.amin(1), x.amax(1)
            self.frames.widen(x.amin(1), x.amax(1))
            x = self.frames.scale(x)
        read, z = self.think(x)
        if self.past:
            self.learn(r, z)

        # Selection: the least recent error chooses; the worst is dropped now and then
        self.time += 1
        if self.prune and self.time % self.prune == 0 and self.live[0].sum() > 1:
            self.live[every, torch.where(self.live, self.error, -1.0).argmax(1)] = False
        self.lead = torch.where(self.live, self.error, torch.inf).argmin(1)
        a = z[:, :ACTIONS].reshape(self.B, self.M, ACTIONS)[every, self.lead].argmax(1)

        # Exploration: a random move, kept up for a random while
        rand = lambda: torch.rand(self.B, generator=self.gen)
        start = ~self.whim & (rand() < WHIM * (1 - self.hold))
        move = torch.randint(0, ACTIONS, (self.B,), generator=self.gen)
        self.move, self.whim = torch.where(start, move, self.move), self.whim | start
        a = torch.where(self.whim, self.move, a)
        self.whim = self.whim & (rand() < self.hold)

        did = a.repeat_interleave(self.M)
        self.past = [(read, z, did), *self.past][:BOUNDS["far"][1] + 1]
        self.memory = torch.cat([x.repeat_interleave(self.M, 0), 2.0 * F.one_hot(did, ACTIONS) - 1,
            z], 1)
        return a


@torch.inference_mode()
def job(args):
    """One case in one world: every agent's score per quarter of the run."""
    case, name, seed, steps = args
    torch.set_num_threads(1)
    gen, traits = torch.Generator().manual_seed(seed), dict(CASES[case])
    unit, world = traits.pop("unit", 1.0), World(name, AGENTS, gen)
    actors, got = Actors(AGENTS, gen, **traits), torch.zeros(4, AGENTS)
    x, r = world.see(), torch.zeros(AGENTS)
    for t in range(steps):
        x, r = world.step(actors.step(x, r * unit))
        got[4 * t // steps] += r
    return dict(case=case, world=name, seed=seed, steps=steps,
        score=(got / (steps // 4) / world.best).tolist())


def main():
    """Every case in every world, in parallel."""
    OUT.mkdir(parents=True, exist_ok=True)
    jobs, rows = [(*j, SEED, STEPS) for j in product(CASES, WORLDS)], []
    jobs += [("all parts", name, SEED, 3 * STEPS) for name in ("recall", "hidden", "xgoal")]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 10, initializer=lower_priority) as pool:
        for row in pool.imap_unordered(job, jobs, chunksize=1):
            rows.append(row)
            (OUT / "actors.json").write_text(json.dumps(rows) + "\n")
    last = {(r["case"], r["world"], r["steps"]): np.array(r["score"][3]) for r in rows}
    print(f"{'mean, share of agents under ' + str(BAR):32}", *(f"{w:>9}" for w in WORLDS), "  mean")
    for case in CASES:
        some = [last[case, w, STEPS] for w in WORLDS]
        print(f"{case:32}", *(f"{v.mean():4.2f} {(v < BAR).mean():4.0%}" for v in some),
            f"{np.mean(some):6.3f}")
    for (case, name, steps), v in last.items():
        if steps > STEPS:
            print(f"{case}, {name}, {steps} steps: {v.mean():.2f}, under {(v < BAR).mean():.0%}")


if __name__ == "__main__":
    main()
