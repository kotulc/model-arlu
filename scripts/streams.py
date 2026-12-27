"""Memory and retention screens: a few nodes watch a stream of on/off inputs; one of them is asked for an answer.
Tasks: hold (was "on" or "off" last?), delay5 (the input 5 steps ago), recall (a cue shown once, asked for 6 to
10 steps later), again (task A, then B, then A: what is kept?). delay3 is a control: it fits in the medium's
memory of --slots changes. Memory tasks score only the questions whose evidence is older than that (chance 0.5).
The answer is a coloring: the answer node holds neutral ink, and learns the color it turns
into. The answer is never shown as an input. A clock node changes at every step, as quiet nodes don't decide.
Baselines (backprop): a GRU, and a window net that sees exactly the steps the medium's memory covers.
Usage: python streams.py unit|flow|gru|window --task hold|delay5|delay3|recall|again [--steps S] ..."""
import json
import time

import numpy as np
import torch

import flow as fl
import unit
from baselines import Gru, Window
from puzzles import stream


BACK, HIDDEN, LR = 12, 32, 0.01  # baselines: steps errors go back, cells, Adam's rate
WAIT = (6, 10)  # recall: fewest and most steps from cue to question
PLACES = [(0, 0), (1, 0), (0, -1), (0, 1)]  # the answer node, the clock, two inputs


# Tasks: inputs X (steps, R, 2) in -1 / +1 (0: dark), answers T (steps, R) in -1 / +1 (NaN: not asked),
# and which questions are scored (steps, R)
def again(steps, R, rng, share):
    """Input and task are both visible. A: the input 1 step ago; B: 3 steps ago. `share` of the runs do B."""
    x = rng.choice([-1.0, 1.0], (steps, R))
    task = np.broadcast_to(np.arange(R) % 2 < 2 * share if share < 1 else np.ones(R, bool), (steps, R))
    T = np.where(task, np.roll(x, 3, 0), np.roll(x, 1, 0))
    T[:3] = np.nan
    return np.stack([x, np.where(task, 1.0, -1.0)], 2), T, ~np.isnan(T)


def puzzle(name, steps, R, rng, reach):
    """One of puzzles.py's streams; scored where no event of the last `reach` inputs gives the answer away."""
    X, T = (v.numpy() for v in stream(name, steps, R, rng))
    late = np.arange(steps)[:, None].repeat(R, 1) >= reach
    if name == "hold":
        event = (X > 0).any(2)
        for k in range(reach):
            late[k:] &= ~event[:steps - k]
    dark = np.zeros((steps, R, 2 - X.shape[2]))
    return np.concatenate([X, dark], 2), T[:, :, 0], late


def recall(steps, R, rng):
    """Trials: a cue for one step, a wait of random length, then the question lights up."""
    X, T = np.zeros((steps, R, 2)), np.full((steps, R), np.nan)
    for r in range(R):
        t = 0
        while (ask := t + rng.integers(WAIT[0], WAIT[1] + 1)) < steps:
            X[t, r, 0] = T[ask, r] = rng.choice([-1.0, 1.0])
            X[ask, r, 1] = 1
            t = ask + 1
    return X, T, ~np.isnan(T)


def draw(task, steps, args, seed, share=0.0):
    """A fresh stream of one task, as tensors."""
    rng, R = np.random.default_rng(seed), args.seeds * args.worlds
    if task == "again":
        out = again(steps, R, rng, share)
    elif task == "recall":
        out = recall(steps, R, rng)
    else:
        out = puzzle(task.replace("delay", "delay "), steps, R, rng, args.slots + 1)
    X, T, scored = (torch.tensor(np.ascontiguousarray(v)) for v in out)
    return X.float().to(args.device), T.float().to(args.device), scored.to(args.device)


# Models: both run a stream from an empty memory, learning when given the answers
class Flow:
    """The unit or the earlier model on four linked nodes; colors: neutral, -1, +1."""

    def __init__(self, args):
        pos = torch.tensor(PLACES, device=args.device).float()
        src, dst = torch.ones(len(pos), len(pos), device=args.device).nonzero(as_tuple=True)
        self.net = (unit.Unit if args.kind == "unit" else fl.Medium)(args, fl.Graph(pos, src, dst))

    def frame(self, x, t):
        """Inputs (R, 2) as ink (R, 3, 4)."""
        out = x.new_zeros(len(x), 3, len(PLACES))
        out[:, 0, 0] = 1
        out[:, 1 + t % 2, 1] = 1
        out[:, 1, 2:], out[:, 2, 2:] = (x < 0).float(), (x > 0).float()
        return out

    def run(self, X, T=None):
        with torch.set_grad_enabled(T is not None and isinstance(self.net, unit.Unit)):
            return self.play(X, T)

    def play(self, X, T):
        mem, says = self.net.start(X.new_zeros(X.shape[1], 3, len(PLACES))), []
        for t, x in enumerate(X):
            mem = self.net.see(mem, self.frame(x, t))
            out, mem, tape = self.net.step(mem)
            says.append((out[:, 2, 0] - out[:, 1, 0]).detach())
            if T is not None:
                true = torch.full_like(out, torch.nan)  # only the answer node's next color is known
                true[:, :, 0] = torch.stack([0 * T[t], (T[t] < 0) + 0 * T[t], (T[t] > 0) + 0 * T[t]], 1)
                self.net.learn(tape, None, true)
        return torch.stack(says)


class Backprop:
    """A GRU or window net on the same inputs, one Adam step per time step."""

    def __init__(self, kind, args):
        torch.manual_seed(args.seed)
        self.net = Gru(2, HIDDEN) if kind == "gru" else Window(2, HIDDEN, args.slots + 1)
        self.net.to(args.device)
        self.back = BACK if kind == "gru" else args.slots + 1
        self.opt = torch.optim.Adam(self.net.parameters(), LR)

    def run(self, X, T=None):
        h = X.new_zeros(X.shape[1], HIDDEN)
        if T is None:
            with torch.no_grad():
                return self.net(X, h)[0][:, :, 0]
        for t in range(len(X)):
            Z, H = self.net(X[max(0, t - self.back + 1):t + 1], h)
            asked = ~T[t].isnan()
            if asked.any():
                loss = (Z[-1, :, 0] - T[t])[asked].pow(2).mean()
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
            if H is not None and t >= self.back - 1:
                h = H[0].detach()


def score(model, task, args, share=0.0):
    """Share of the scored questions answered right on a fresh stream, learning off, per seed group."""
    steps = args.test // 2 if task == "again" else args.test  # every step of again is scored
    X, T, scored = draw(task, steps, args, args.seed + 1000, share)
    hit = ((model.run(X) > 0) == (T > 0)) & scored
    count = lambda v: v.view(len(v), args.seeds, -1).sum((0, 2)).float()
    return count(hit) / count(scored)


def memory(make, args):
    """Learn one task on a single stream, then test it."""
    model = make()
    model.run(*draw(args.task, args.steps, args, args.seed)[:2])
    return dict(acc=score(model, args.task, args))


def retention(make, args):
    """A, then B, then a tenth as long A again. Both: another model that learns A and B side by side, which
    shows whether one model can hold the two."""
    model, both = make(), make()
    learn = lambda m, share, steps, seed: m.run(*draw("again", steps, args, args.seed + seed, share)[:2])
    test = lambda m, share: score(m, "again", args, share)
    learn(model, 0.0, args.steps, 0)
    out = dict(first=test(model, 0.0))
    learn(model, 1.0, args.steps, 1)
    out.update(kept=test(model, 0.0), new=test(model, 1.0))
    learn(model, 0.0, args.steps // 10, 2)
    out.update(back=test(model, 0.0))
    learn(both, 0.5, args.steps, 3)
    return dict(out, both=(test(both, 0.0) + test(both, 1.0)) / 2)


def parser():
    """The medium's command line; tiny graphs run faster on the CPU."""
    p = (unit if unit.chosen() else fl).parser()
    p.set_defaults(colors=3, worlds=8, steps=300, test=100, device="cpu")
    p.add_argument("kind", choices=["unit", "flow", "gru", "window"])
    p.add_argument("--task", choices=["hold", "delay5", "delay3", "recall", "again"], default="hold")
    return p


def main():
    args = parser().parse_args()
    torch.set_num_threads(1)  # more are no faster on graphs this small
    start = time.time()
    make = lambda: Flow(args) if args.kind in ("unit", "flow") else Backprop(args.kind, args)
    out = (retention if args.task == "again" else memory)(make, args)
    row = {k: round(v.mean().item(), 3) for k, v in out.items()}
    row["each"] = {k: [round(x, 3) for x in v.tolist()] for k, v in out.items()}
    spread = max(v.std().item() for v in out.values()) if args.seeds > 1 else 0.0
    print(json.dumps(dict(domain=args.task, kind=args.kind, **row, std=round(spread, 3),
        seconds=round(time.time() - start))), flush=True)


if __name__ == "__main__":
    main()
