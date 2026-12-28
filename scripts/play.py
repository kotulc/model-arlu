"""The unit acts in tiny worlds (worlds.py): it does what it forecasts to pay best, good less bad (rewards.py), with random moves now
and then that are kept up for a while. Truth, for the action that was done: the reward, plus GAMMA times the best next forecast.
Every life is a model of its own, learning from one stream. Score: reward per step in each quarter, random moves included;
1 is a perfect policy, about 0.9 the most with random moves.
--choose 1: the newest maps pick the best next action, the averaged ones say its worth, so lucky errors are not picked twice.
Usage: python play.py [--in walk trap ...] [--seeds LIVES] [--steps N] [--table 1], and every option of rewards.py and unit.py."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch

from rewards import GAMMA, Lives, Table, parser
from worlds import ACTIONS, World

WHIM, HOLD = 0.1, 0.7  # share of random moves; chance to keep one up


def run(job):
    """All lives in one world."""
    args, name = job
    torch.set_num_threads(1)
    gen, start, G = torch.Generator().manual_seed(args.seed), time.time(), args.seeds
    world, model, lives = World(name, G, gen), (Table if args.table else Lives)(args), torch.arange(G)
    whim, move, got = torch.zeros(G, dtype=torch.bool), torch.zeros(G, dtype=torch.long), torch.zeros(4, G)
    x, r, a, first = world.see(), None, None, True
    worth = lambda v: v[..., 0] - v[..., 1] + 1e-6 * torch.rand(v.shape[:-1], generator=gen)  # ties go either way
    for t in range(args.steps):
        with torch.enable_grad():
            now = model.say(x, world.pos)
            says = model.steady(x) if args.steady else now
            best = worth(says).argmax(1)
            if a is not None:
                then = says[lives, worth(now).argmax(1) if args.choose else best]
                model.learn(a, torch.stack([r.clamp(min=0), (-r).clamp(min=0)], 1) + GAMMA * then)
            model.hold()
        begin = ~whim & (torch.rand(G, generator=gen) < args.whim * (1 - HOLD))
        move = torch.where(begin, torch.randint(0, ACTIONS, (G,), generator=gen), move)
        a = torch.where(whim | begin, move, best)
        whim = (whim | begin) & (torch.rand(G, generator=gen) < HOLD)
        x, r = world.step(a)
        got[4 * t // args.steps] += r
    return dict(world=name, seconds=round(time.time() - start), score=(got / (args.steps // 4) / world.best).tolist())


def main():
    p = parser()
    p.add_argument("--in", dest="names", nargs="*", default=["walk", "trap"])
    p.add_argument("--choose", type=int, default=0)
    p.add_argument("--whim", type=float, default=WHIM, help="share of random moves")
    p.add_argument("--jobs", type=int, default=4)
    args, rows = p.parse_args(), []
    with ProcessPoolExecutor(args.jobs) as ex:
        for row in ex.map(run, [(args, w) for w in args.names]):
            rows.append(row)
            last = row["score"][3]
            print(f"{row['world']:7}", " ".join(f"{sum(q) / len(q):5.2f}" for q in row["score"]), f"  worst {min(last):5.2f}, under 0.35: {sum(v < 0.35 for v in last)} of {len(last)}  {row['seconds']}s", flush=True)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(dict(command=" ".join(sys.argv), rows=rows), f)


if __name__ == "__main__":
    main()
