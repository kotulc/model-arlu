"""Acting with the profile medium: self and world as two streams, reward as global nodes on their
co-activity, and plans chosen by rolling both streams out under each.

The medium (scripts/horizon.py) learns the world's dynamics under random modes; its mode offsets grow where
control matters. Self ("own"), crisp per lit cell: by agency (the own share travels with the activity, and a
lit cell gains it where the controlled one-step forecast explained its arrival better than the control-free
one; touching lit cells that own activity reached share it), or the cells whose mode offsets are large, or the bottom row (known). The present activity splits into
an own and a world stream; the own stream rolls out under a plan, the world stream under no mode (the
dynamics expected over actions). Reward
nodes (gain, loss) read per slot the streams' co-activity summed over cells: own x world, own x own, world x
world, own, world, and a constant; one set of weights for all slots. Their teacher is the medium's template
on the future reward, and they learn by the normalized delta rule while the medium learns. Acting: the first
mode of the plan (a mode for 1, 2, 4, 8 or 16 slots, then stay; or stay) with the most predicted gain - loss
over its slots. Policies: plan, contact (hand-built: own forecast under the world's), random, stay, expert
(from the truth).
"""
import json
import time

import torch
from torch.nn.functional import max_pool2d

from horizon import Medium, hold, parser, teacher, template, train
from grid import ROOT
from medium import WORLDS


class Reward:
    """Reward nodes (gain, loss) on the co-activity of the own and world streams, and the own share."""

    F = 6  # features per slot

    def __init__(self, args, med):
        self.args, self.med, self.W = args, med, args.worlds
        self.V = torch.zeros(args.seeds, 2, self.F, device=args.device)
        self.template = template(args)
        self.prev = None  # the last step's (activity, own share, mode), for agency

    def observe(self, x, a, mode=None):
        """The own share (R, 1, n, n) of the present activity a; keeps it for agency, committed with the
        mode when given. Returns (a, the share cut crisp at 0.5)."""
        args, n = self.args, self.args.size
        if args.own == "known":
            own = torch.zeros(self.med.R, 1, n, n, device=args.device)
            own[..., -1, :] = 1
        elif args.own == "cells":  # cells where control matters, from the mode offsets
            m = self.med.B.abs().mean((1, 2, 3, 4))
            m = m / m.flatten(1).amax(1).clamp(min=1e-9)[:, None, None]
            own = (m >= 0.5).float().repeat_interleave(self.W, 0)[:, None]
        else:
            own = self.agency(x)
        self.pending = (a, own)
        if mode is not None:
            self.commit(mode)
        return a, (own >= 0.5).float()

    def commit(self, mode):
        """Keep the last observed activity and share with the mode applied next."""
        self.prev = self.pending + (mode,)

    def agency(self, x):
        """Agency: the own share travels with all activity (own and world streams one step on) and moves, at
        lit cells, toward 1 where the forecast under the actual mode explained the cell clearly better than the
        one expected over modes, toward 0 where clearly worse (error contrast beyond +-agency), else not at all."""
        if self.prev is None:
            return torch.zeros_like(x)[:, None]
        a, own, mode = self.prev
        step = lambda act, m: self.med.sweep(act, hold(m, self.args, 1), 1)[:, 1].sum(1)
        o, w = step(a * own, mode), step(a * (1 - own), None)
        free, ctrl = (x - step(a, None)) ** 2, (x - step(a, mode)) ** 2
        contrast = (free - ctrl) / (free + ctrl + 1e-3)
        target = (contrast > 0).float()
        clear = x * (contrast.abs() > self.args.agency)  # lit cells with clear evidence either way
        carried = o / (o + w).clamp(min=1e-9)
        share = carried + self.args.agency_rate * clear * (target - carried)
        joins = x * (carried > 0.05)  # lit cells reached by some own activity
        for _ in range(self.args.group):  # touching ones are one object: they share the largest share
            share = torch.maximum(share, max_pool2d(share[:, None], 3, 1, 1)[:, 0] * joins)
        return share[:, None]

    def streams(self, a, own, modes):
        """The own stream rolled out under modes, the world stream under no mode (expected over actions):
        totals per slot (R, H, n, n) each."""
        o = self.med.sweep(a * own, modes)[:, 1:].sum(2)
        w = self.med.sweep(a * (1 - own))[:, 1:].sum(2)
        return o, w

    def features(self, o, w):
        """Co-activity per slot, summed over cells (R, H, F)."""
        s = lambda x: x.sum((2, 3))
        return torch.stack([s(o * w), s(o * o), s(w * w), s(o), s(w), torch.ones_like(s(o))], 2)

    def nodes(self, f):
        """Gain and loss per slot (R, H, 2)."""
        return torch.einsum("rhf,rnf->rhn", f, self.V.repeat_interleave(self.W, 0))

    def value(self, kept, modes):
        """Predicted gain - loss over the slots (R,), from (activity, own share)."""
        v = self.nodes(self.features(*self.streams(*kept, modes)))
        return (v[..., 0] - v[..., 1]).sum(1)

    def learn(self, kept, modes, r, s0):
        """One normalized delta step toward the template on the future gain and loss (r (R, T) rewards)."""
        args, G, H = self.args, self.args.seeds, self.args.slots
        T = torch.stack([teacher(r.clamp(min=0), s0, H, *self.template),
            teacher((-r).clamp(min=0), s0, H, *self.template)], 2)
        f = self.features(*self.streams(*kept, modes))
        e = (T - self.nodes(f)) / ((f ** 2).sum(2, keepdim=True) + 1)
        dV = torch.einsum("rhn,rhf->rnf", e, f) / H  # the mean step over slots
        self.V = self.V + args.reward_rate * dV.view(G, self.W, 2, self.F).mean(1)


def plans(args):
    """Mode sequences over the slots: stay throughout, or a mode for 1, 2, 4, 8 or 16 slots, then stay."""
    H, spans = args.slots, [j for j in (1, 2, 4, 8, 16) if j <= args.slots]
    return [[0] * H] + [[m] * j + [0] * (H - j) for m in range(1, args.modes) for j in spans]


def policies(med, head, args):
    """The policies by name: each maps (env, (activity, own share)) to the next mode per world."""
    R, dev = med.R, args.device
    seqs = torch.tensor(plans(args), device=dev)

    def best(score):
        """The first mode of the best-scoring plan; ties go to a random plan (babbling while nothing is known)."""
        def act(env, kept):
            scores = torch.stack([score(kept, s[None].expand(R, -1)) for s in seqs], 1)
            return seqs[(scores + 1e-6 * torch.rand_like(scores)).argmax(1), 0]
        return act

    def contact(kept, modes):
        o, w = head.streams(*kept, modes)
        return (o / o.sum((2, 3), keepdim=True).clamp(min=1e-9) * w).sum((1, 2, 3))

    return dict(plan=best(head.value), contact=best(contact), expert=lambda env, kept: env.expert(),
        random=lambda env, kept: torch.randint(args.modes, (R,), device=dev),
        stay=lambda env, kept: torch.zeros(R, dtype=torch.long, device=dev))


def play(med, head, args, policy):
    """A policy on fresh clean episodes: reward per 100 steps and, where the world has catches, the catch
    rate (means over seeds); and the correlation of the predicted value with the reward within H steps."""
    G, W, n, dev, H = args.seeds, args.worlds, args.size, args.device, args.slots
    env = WORLDS[args.world](med.R, n, seed=args.seed + 1000, auto=False, device=dev)
    z1, head.prev = torch.zeros(med.R, med.K, n, n, device=dev), None
    caught, landed, preds, rewards = torch.zeros(G, device=dev), torch.zeros(G, device=dev), [], []
    for _ in range(args.play):
        x = env.frame().clamp(0, 1)
        a = med.present(x, z1)
        kept = head.observe(x, a)
        env.mode = policy(env, kept)
        head.commit(env.mode)
        preds.append(head.value(kept, hold(env.mode, args)))
        z1 = med.sweep(a, hold(env.mode, args), 1)[:, 1]
        env.step()
        rewards.append(env.reward)
        if hasattr(env, "caught"):
            caught, landed = caught + env.caught.view(G, W).sum(1), landed + env.landed.view(G, W).sum(1)
    p, r = torch.stack(preds), torch.stack(rewards)
    ahead = torch.stack([r[i:i + H].sum(0) for i in range(len(r) - H)])
    x, y = p[:len(ahead)].flatten(), ahead.flatten()
    x, y = x - x.mean(), y - y.mean()
    corr = (x * y).sum() / (x.norm() * y.norm()).clamp(min=1e-9)
    catch = (caught / landed.clamp(min=1)).mean().item() if hasattr(env, "caught") else None
    return dict(reward=100 * r.mean().item(), catch=catch, corr=corr.item())


@torch.no_grad()
def main():
    p = parser()
    p.add_argument("--reward-rate", type=float, default=0.5, help="the reward weights' learning rate")
    p.add_argument("--own", choices=["agency", "cells", "known"], default="agency",
        help="own share: carried with the activity and earned by control evidence (agency), cells whose mode "
        "offsets are large (cells), or the bottom row (known)")
    p.add_argument("--agency", type=float, default=0.25, help="error contrast that counts as control")
    p.add_argument("--group", type=int, default=3, help="grouping passes: touching lit cells share ownership")
    p.add_argument("--agency-rate", type=float, default=0.05, help="how fast the own share follows the evidence")
    p.add_argument("--play", type=int, default=300, help="test steps per policy")
    p.add_argument("--policies", nargs="+", default=["plan", "contact", "random", "stay", "expert"])
    p.set_defaults(world="paddle", signal="bias", modes=3, threshold=0, conserve=1, name="agent")
    args = p.parse_args()
    start = time.time()
    torch.manual_seed(args.seed)
    med = Medium(args)
    head = Reward(args, med)
    train(med, args, head)
    med.report()
    print("  reward weights (gain; loss) over [ow, oo, ww, o, w, 1]: "
        + "; ".join(" ".join(f"{v:+.3f}" for v in head.V[:, k].mean(0).tolist()) for k in range(2)), flush=True)
    table = policies(med, head, args)
    out = {}
    for name in args.policies:
        out[name] = res = play(med, head, args, table[name])
        catch = f"  catch {res['catch']:.2f}" if res["catch"] is not None else ""
        print(f"  {name:7s} reward/100 {res['reward']:+6.2f}{catch}  value corr {res['corr']:+.2f}", flush=True)
    print(f"{args.name}: ({time.time() - start:.0f}s)", flush=True)
    path = ROOT / "results" / "grid" / f"{args.name}.json"
    path.write_text(json.dumps(dict(args=vars(args), scores=out), indent=1))


if __name__ == "__main__":
    main()
