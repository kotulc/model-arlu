"""Why do forecasts fail over a rollout: do they fade, spread, or land in the wrong place? One object per scene, so place is clear.
total: brightness / truth's. sharp: sum of squares / truth's. went: how far the centre moved along the true path, as a share.
err: squared error as a share of the truth's squares (an empty frame: 1). place: err left after the best shift. blur: err of the truth itself,
blurred to the forecast's sharpness. both: err between the shifted forecast and that blurred truth."""
import sys, torch; sys.path.insert(0, "scripts")
import flow as fl, video, scenes
from torch.nn.functional import conv2d, pad
def gauss(x, s):
    if s <= 0: return x
    r = torch.arange(-12, 13, device=x.device).float(); k = (-(r / s) ** 2 / 2).exp(); k = k / k.sum()
    return conv2d(conv2d(x, k.view(1, 1, 1, -1), padding=(0, 12)), k.view(1, 1, -1, 1), padding=(12, 0))
def move(x, a, b): return torch.roll(pad(x, (8, 8, 8, 8)), (a, b), (2, 3))[:, :, 8:-8, 8:-8]
def centre(x):
    n = x.shape[-1]; c = torch.arange(n, device=x.device).float(); m = x.sum((1, 2, 3)) + 1e-6
    return torch.stack([(x.sum((1, 3)) * c).sum(1) / m, (x.sum((1, 2)) * c).sum(1) / m], 1)
def measure(y, t, start):
    q = lambda v: v.pow(2).sum((1, 2, 3)); T = q(t)
    shifts = [(a, b) for a in range(-6, 7) for b in range(-6, 7)]
    errs = torch.stack([q(move(y, a, b) - t) for a, b in shifts]); best = errs.min(0)
    moved = torch.stack([move(y[i:i + 1], *shifts[j])[0] for i, j in enumerate(best.indices.tolist())])
    levels = [i * 0.25 for i in range(33)]; blurred = [gauss(t, s) for s in levels]
    gap = torch.stack([(q(b) - q(y)).abs() for b in blurred]).argmin(0); like = torch.stack([blurred[j][i] for i, j in enumerate(gap.tolist())])
    path = centre(t) - centre(start); went = ((centre(y) - centre(start)) * path).sum(1) / path.pow(2).sum(1).clamp(min=1)
    return dict(total=y.sum((1, 2, 3)) / t.sum((1, 2, 3)), sharp=q(y) / T, went=went, err=q(y - t) / T, place=best.values / T, blur=q(like - t) / T, both=q(moved - like) / T, sigma=torch.tensor(levels, device=y.device)[gap])
from scenes import MODES
TELL = [None]
old = fl.Level.observe
def observe(self, mem, mode=None):
    obs, act = old(self, mem, mode)
    if mode is not None:  # the mode's channels carry what is told, on the object's own nodes
        k = 2 * self.Z * self.args.slots * self.B; obs = torch.cat([obs[:, :k], TELL[0], obs[:, k + MODES:]], 1)
    return obs, act
fl.Level.observe = observe
def tell(w, kind):
    x = w.frame().flatten(2); on = (x > 0).float(); v, p = w.vel[:, 0], w.pos[:, 0]
    jump = (p + v).floor() - p.floor(); phase = p - p.floor()
    said = dict(nothing=0 * torch.cat([v, v], 1), speed=torch.cat([v, 0 * v], 1), both=torch.cat([v, phase], 1), jump=torch.cat([jump, 0 * v], 1))[kind]
    TELL[0] = torch.cat([said[:, :, None] * on, on], 1); return w.frame()
with torch.no_grad():
    for kind, extra in (("both", ""), ("jump", ""), ("nothing", "--copies 6"), ("nothing", "--copies 6 --slots 8")):
        out = []
        for seed in ("0", "10"):
            a = fl.parser().parse_args(("--size 28 --objects 1 --blocks 0 --texture 0 --steps 400 --worlds 16 --grow 0 --copies 0 --levels 1 --steer 1 --speed 0.4 1 --seed " + seed + " " + extra).split())
            net = fl.Medium(a, fl.grid(28, a.device)); a.steer = 0; w = scenes.Scene(64, a, a.seed); m0 = torch.zeros(64, dtype=torch.long, device=a.device)
            x = tell(w, kind); mem = net.start(x)
            for _ in range(400):
                mem = net.see(mem, x); _, mem, tape = net.step(mem, m0); w.step(); x = tell(w, kind); net.learn(tape, None, x)
            w = scenes.Scene(64, a, 99); x = tell(w, kind); mem = net.start(x); s = torch.zeros(3)
            for t in range(60):
                mem = net.see(mem, x); y, mem, _ = net.step(mem, m0); v = w.vel.sign().clone(); w.step(); n = tell(w, kind)
                if t > 12:
                    ok = (v == w.vel.sign()).flatten(1).all(1) & ~w.fresh; path = centre(n) - centre(x); go = centre(y.clamp(0, 1)) - centre(x)
                    s += torch.tensor([(go * path).sum(1)[ok].sum().item(), path.pow(2).sum(1)[ok].sum().item(), 0]); s[2] += ((y - n).pow(2).sum((1, 2, 3))[ok].sum() / n.pow(2).sum((1, 2, 3))[ok].sum()).item() / 47
                x = n
            out.append((round((s[0] / s[1]).item(), 2), round(s[2].item(), 2)))
        print(f"told {kind:8} {extra:12} way covered, error:", out, flush=True)
