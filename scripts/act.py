"""An agent of two questions in the worlds of worlds.py: "how much reward follows if I do this?" and
"how much surprise?".

Every agent is one population of arlu/circuit.py with weights per action. The councils answer for
every action, and the action with the best sum is done, with random moves in between.

- Truth: the reward plus the leader's discounted best answer for the next frame.
- Scale: frames and values are mapped to -1..+1 by the running range of each (one per kind of
  signal), so nothing depends on the units of inputs or rewards.
- Surprise: the squared error of the first question, as far as it exceeds the usual one at this
  place. A slow cell follows the usual one: errors that never fade, as from luck, become boring.
- Exploration: now and then a random move, kept up for a random while.

CASES switch these parts off one at a time, and test what the module adds or could leave out.
Score: reward per step in the last quarter (random moves included), 1 = perfect policy.

Usage: python scripts/act.py [WORKERS] -> results/agent/act.json (saved as runs finish)
"""
import json
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np
import torch

from suite import OUT, lower_priority
from worlds import ACTIONS, INPUTS, WORLDS, World

from arlu.circuit import Population


GAMMA, WHIM, HOLD = 0.9, 0.1, 0.7  # discount; share of random moves; chance to keep one up
FORGET = 0.001  # of the running ranges
BORED = 0.001  # how fast an error becomes usual
STEPS, AGENTS, SEED, BAR = 10000, 24, 6000, 0.35
CASES = {
    "all parts": {},
    "rewards x 0.01": dict(unit=0.01),
    "not curious": dict(curious=False),
    "never bored": dict(bored=0.0),
    "fixed scale, not curious": dict(scaled=False, curious=False),
    "the same, rewards x 0.01": dict(scaled=False, curious=False, unit=0.01),
    "single random moves": dict(hold=0.0),
    "next reward only": dict(after=False),
    "one circuit": dict(circuits=1),
    "room for copies": dict(room=6),
    "half blind to the action": dict(split=0.5)}


class Range:
    """Running range of a signal: takes in new extremes at once and forgets old ones slowly."""

    def __init__(self, low=0.0, high=0.0):
        self.low, self.high = low, high

    def widen(self, low, high):
        """Take in the newest lowest and highest values."""
        back = FORGET * (self.high - self.low)
        self.low, self.high = min(self.low + back, low), max(self.high - back, high)

    def scale(self, v):
        """Values in real units as -1 to +1."""
        return np.clip(2 * (v - self.low) / max(self.high - self.low, 1e-9) - 1, -1, 1)

    def real(self, z):
        """Answers as values in real units; never all equal, so first choices can differ."""
        return self.low + (np.clip(z, -1, 1) + 1) / 2 * max(self.high - self.low, 1e-9)


class Actor:
    """One agent."""

    def __init__(self, seed, scaled=True, hold=HOLD, after=True, curious=True, bored=BORED,
            **traits):
        self.rng, self.hold, self.after = np.random.default_rng(seed), hold, after
        self.scaled, self.frames, self.values = scaled, None, Range()
        self.curious, self.bored, self.surprises = curious, bored, Range()
        self.p = Population((INPUTS, 1, 1), 1 + curious, ACTIONS, side=1, seed=seed,
            **dict(split=1, share=False) | traits)
        self.usual = np.zeros((ACTIONS, INPUTS))  # weights: the usual squared error per action
        self.whim, self.move = False, 0

    def value(self, r, best):
        """What the last answer should have been, given reward r and the best answer now."""
        if not self.scaled:  # by hand: keeps the sum of discounted rewards within -1 to +1
            return (1 - GAMMA) * r + GAMMA * best if self.after or not r else r
        y = r + GAMMA * self.values.real(best) if self.after or not r else r
        self.values.widen(y, y)
        return self.values.scale(y)

    def surprise(self, y, best):
        """What the last answer about surprise should have been, given the true value y and the best
        answer now."""
        x, a, said = self.last
        error, usual = (y - said) ** 2, self.usual[a] @ x
        self.usual[a] += self.bored * (error - usual) * x / (x @ x)
        v = max(error - usual, 0) * (self.values.high - self.values.low) / 2
        v += GAMMA * self.surprises.real(best)
        self.surprises.widen(v, v)
        return self.surprises.scale(v)

    def step(self, x, r):
        """The action for frame x (INPUTS,), after learning from the reward r just received."""
        if self.scaled:
            self.frames = self.frames or Range(x.min(), x.max())
            self.frames.widen(x.min(), x.max())
            x = self.frames.scale(x)
        answers, led = (v[..., 0, 0] for v in self.p.ask(x))  # (actions, questions)
        best = answers[:, 0].argmax()
        if self.curious:
            best = (self.values.real(answers[:, 0]) + self.surprises.real(answers[:, 1])).argmax()

        if self.p.time:
            truth = [self.value(r, led[:, 0].max())]
            if self.curious:
                truth.append(self.surprise(truth[0], led[best, 1]))
            self.p.correct(truth)

        # Exploration: a random move, kept up for a random while
        if not self.whim and self.rng.random() < WHIM * (1 - self.hold):
            self.whim, self.move = True, int(self.rng.integers(ACTIONS))
        a = self.move if self.whim else int(best)
        self.whim = self.whim and self.rng.random() < self.hold
        self.last = (x + 1) / 2, a, self.p.step(x, a)[0, 0, 0]
        return a


def job(args):
    """One case in one world: every agent's score per quarter of the run."""
    case, name, seed, steps = args
    torch.set_num_threads(1)
    traits = dict(CASES[case])
    unit, world = traits.pop("unit", 1.0), World(name, AGENTS, torch.Generator().manual_seed(seed))
    actors = [Actor(1000 * seed + i, **traits) for i in range(AGENTS)]
    x, r, got = world.see().numpy(), np.zeros(AGENTS), np.zeros((4, AGENTS))
    for t in range(steps):
        x, r = world.step(torch.tensor([a.step(*v) for a, *v in zip(actors, x, r * unit)]))
        x, r = x.numpy(), r.numpy()
        got[4 * t // steps] += r
    return dict(case=case, world=name, seed=seed, steps=steps,
        score=(got / (steps // 4) / world.best).tolist())


def main():
    """Every case in every world, in parallel."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows, slow = [], ("recall", "hidden", "xgoal", "casino")
    jobs = [("all parts", name, SEED, 3 * STEPS) for name in slow]
    jobs += [(*j, SEED, STEPS) for j in product(CASES, WORLDS)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 10, initializer=lower_priority) as pool:
        for row in pool.imap_unordered(job, jobs, chunksize=1):
            rows.append(row)
            (OUT / "act.json").write_text(json.dumps(rows) + "\n")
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
