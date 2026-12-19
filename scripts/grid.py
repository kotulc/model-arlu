"""Grid study, stage 1: sign cells per pixel and horizon anticipate a straight ball (docs/studies/cell/grid.md).

Variants: one or two frames as input, own or shared weights. Each run trains online with input noise drawn per
episode, then is tested free-running (no noise, no learning) on fresh episodes: seen speeds, unseen fast speeds,
and two balls at once. Scores per horizon: balanced accuracy of sign(y) and AUC of y; surprise: how well the mean
surprise of a frame separates unseen from seen episodes (AUC). Yardstick: the best linear fit on the same inputs.
"""
import argparse
import base64
import json
import sys
import time
from itertools import product
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arlu.balls import Straight
from arlu.field import Hidden, Own, Shared


ROOT = Path(__file__).resolve().parents[1]
TESTS = dict(seen=dict(), fast=dict(speed=(1.5, 2.0)), two=dict(balls=2))


def auc(score, label):
    """Area under the ROC curve: the chance a positive scores above a negative, ties counting half."""
    ordered = score.sort().values
    rank = (torch.searchsorted(ordered, score) + torch.searchsorted(ordered, score, right=True) + 1) / 2
    pos = label.sum()
    neg = len(label) - pos
    return ((rank[label].sum() - pos * (pos + 1) / 2) / (pos * neg)).item()


def balanced(y, t):
    """Mean of the hit rates on +1 and -1 targets."""
    hit = (y > 0) == (t > 0)
    return ((hit & (t > 0)).sum() / (t > 0).sum() + (hit & (t < 0)).sum() / (t < 0).sum()).item() / 2


def fit(gram, cross, lam=1e-3):
    """Best linear fit (ridge) of all targets on the inputs: one solve per run."""
    eye = torch.eye(gram.shape[-1], device=gram.device)
    return torch.linalg.solve(gram + lam * gram.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * eye, cross)


def feed(world, prev, frames, noisy, hidden=None):
    """The cells' input: the frame (plus the previous one), with the run's noise while training, read
    through the hidden cells if there are any. Also returns the frame, the next step's previous one."""
    x = world.frame()
    if noisy:
        x = x + world.sigma[:, None, None] * torch.randn_like(x)
    prev = x if prev is None else prev
    seen = torch.stack([x, prev], 1) if frames == 2 else x[:, None]
    return (hidden(seen) if hidden else seen), x


def train(field, world, frames, steps, horizons, fit_best, hidden=None):
    """Online learning, present only; also sums the statistics for the best linear fit."""
    prev, gram, cross = None, 0, 0
    for _ in range(steps):
        x, prev = feed(world, prev, frames, noisy=True, hidden=hidden)
        t = world.targets(horizons)
        d = field.drive(x)
        field.learn(x, d, t)
        if fit_best:
            flat = field.inputs(x)
            gram = gram + torch.einsum("ri,rj->rij", flat, flat)
            cross = cross + torch.einsum("ri,rc->ric", flat, t.flatten(1))
        world.step()
    return fit(gram, cross) if fit_best else None


def test(field, frames, horizons, args, seed, best=None, hidden=None, **world):
    """Free-running test on fresh episodes: frames x, estimates y, surprises s, targets t, best fit b."""
    env = Straight(args.seeds, args.size, low=args.low, seed=seed, device=args.device, **world)
    prev, out = None, dict(x=[], y=[], s=[], t=[], b=[])
    for _ in range(args.test):
        x, prev = feed(env, prev, frames, noisy=False, hidden=hidden)
        d = field.drive(x)
        y, s = field.outputs(d)
        out["x"].append(prev), out["y"].append(y), out["s"].append(s), out["t"].append(env.targets(horizons))
        if best is not None:
            out["b"].append(torch.einsum("ri,ric->rc", field.inputs(x), best).view(d.shape))
        env.step()
    return {k: torch.stack(v, 1) for k, v in out.items() if v}  # (runs, steps, ...)


def scores(y, t, horizons):
    """Per run and horizon: balanced accuracy and AUC."""
    out = []
    for r in range(y.shape[0]):
        out.append({h: dict(bal=balanced(y[r, :, i], t[r, :, i]),
            auc=auc(y[r, :, i].flatten(), t[r, :, i].flatten() > 0)) for i, h in enumerate(horizons)})
    return out


def run(frames, kind, args):
    """Train one variant on all seeds at once and score it."""
    torch.manual_seed(args.seed)
    world = Straight(args.seeds, args.size, low=args.low, seed=args.seed, device=args.device)
    cls = dict(own=Own, shared=Shared)[kind]
    hidden = Hidden(args.seeds, frames, args.hidden, seed=args.seed, device=args.device) if args.hidden else None
    field = cls(args.seeds, args.hidden or frames, len(args.horizons), args.size, seed=args.seed,
        device=args.device, eta=args.eta, kappa=args.kappa, balance=args.balance)
    best = train(field, world, frames, args.steps, args.horizons, kind == "own" and not hidden, hidden)

    out = dict(frames=frames, kind=kind, hidden=args.hidden)
    seen = test(field, frames, args.horizons, args, args.seed + 1000, best, hidden)
    out["cells"] = scores(seen["y"], seen["t"], args.horizons)
    if best is not None:
        out["best"] = scores(seen["b"], seen["t"], args.horizons)

    # Surprise: mean over a frame's cells, unseen test frames against seen ones
    runs = dict(seen=seen)
    base = seen["s"].mean((2, 3, 4))
    out["surprise"] = dict(seen=base.mean().item())
    for name in ("fast", "two"):
        runs[name] = test(field, frames, args.horizons, args, args.seed + 2000, hidden=hidden, **TESTS[name])
        s = runs[name]["s"].mean((2, 3, 4))
        both = torch.cat([base, s], 1)
        label = torch.cat([torch.zeros_like(base), torch.ones_like(s)], 1) > 0
        out["surprise"][name] = dict(mean=s.mean().item(),
            auc=[auc(both[r], label[r]) for r in range(args.seeds)])
    if args.record:
        for name, data in runs.items():
            record(f"{frames}-{kind}-{name}", data, args)
    return out


def pack(a, scale):
    """Base64 of int8 values a * scale (clipped): compact arrays for the dashboard."""
    q = (a * scale).round().clamp(-127, 127).to(torch.int8).cpu().numpy()
    return base64.b64encode(q.tobytes()).decode()


def record(name, data, args):
    """Save the first run's first test steps for the dashboard replay (site/assets/grid)."""
    n = args.record
    rec = dict(name=name, steps=n, size=args.size, horizons=args.horizons, scale=100,
        x=pack(data["x"][0, :n], 100), t=pack(data["t"][0, :n], 1),
        y=pack(data["y"][0, :n], 100), s=pack(data["s"][0, :n], 100))
    path = ROOT / "site" / "assets" / "grid" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))


def mean(rows, h, key):
    """Mean over runs of one score."""
    return sum(r[h][key] for r in rows) / len(rows)


def report(out, horizons):
    """One line per variant."""
    head = f"{'frames':>6} {'weights':>7} | " + " ".join(f"h{h} bal/auc  " for h in horizons)
    print(head + "| best h1..  | surprise seen fast two (auc)")
    for o in out:
        cells = " ".join(f"{mean(o['cells'], h, 'bal'):.2f}/{mean(o['cells'], h, 'auc'):.2f}   "
            for h in horizons)
        best = " ".join(f"{mean(o['best'], h, 'bal'):.2f}/{mean(o['best'], h, 'auc'):.2f}" for h in horizons) if "best" in o else "-"
        s = o["surprise"]
        aucs = [sum(s[n]["auc"]) / len(s[n]["auc"]) for n in ("fast", "two")]
        print(f"{o['frames']:>6} {o['kind']:>7} | {cells}| {best} | {s['seen']:.2f} {s['fast']['mean']:.2f} "
            f"{s['two']['mean']:.2f} ({aucs[0]:.2f} {aucs[1]:.2f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--weights", nargs="+", default=["own", "shared"])
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--low", type=float, default=0.0, help="background pixel value")
    parser.add_argument("--eta", type=float, default=0.1)
    parser.add_argument("--kappa", type=float, default=0.02, help="rate of the running sign rarity")
    parser.add_argument("--plain", dest="balance", action="store_false", help="unweighted errors")
    parser.add_argument("--hidden", type=int, default=0, help="fixed random hidden cells per pixel (0: none)")
    parser.add_argument("--name", default="stage1")
    parser.add_argument("--record", type=int, default=0, help="test steps to save for the dashboard")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out = []
    for frames, kind in product(args.frames, args.weights):
        start = time.time()
        out.append(run(frames, kind, args))
        print(f"  {frames} frame(s), {kind}: {time.time() - start:.0f}s", flush=True)
    report(out, args.horizons)
    path = ROOT / "results" / "grid" / f"{args.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(args=vars(args), runs=out), indent=1))
    if args.record:
        index = [dict(frames=o["frames"], kind=o["kind"], cells=o["cells"], surprise=o["surprise"]) for o in out]
        (ROOT / "site" / "assets" / "grid" / "index.json").write_text(json.dumps(index))


if __name__ == "__main__":
    main()
