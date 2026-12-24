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
def roll(net, frames, ok, warm, K, name):
    mem = net.start(frames[0])
    for t in range(warm):
        mem = net.see(mem, frames[t])
        if t < warm - 1: _, mem, _ = net.step(mem)
    rows = {}
    for k in range(K):
        y, mem, _ = net.step(mem); y = y.clamp(0, 1); mem = net.see(mem, y)
        rows[k + 1] = measure(y, frames[warm + k], frames[warm - 1])
    keys = list(rows[1]); print(name, "scenes", int(ok.sum()), "/", len(ok)); print("  step " + "".join(f"{k:>8}" for k in keys))
    for k in (1, 10):
        if k in rows: print(f"  {k:4} " + "".join(f"{rows[k][m][ok].mean().item():8.2f}" for m in keys), flush=True)
def world_frames(w, n, still=None):
    out, ok, v = [], torch.ones(w.R if hasattr(w, "R") else w.runs, dtype=torch.bool, device="cuda"), None
    for t in range(n):
        out.append(w.frame()); a = (w.v if hasattr(w, "v") else w.vel).sign().clone(); w.step(); b = (w.v if hasattr(w, "v") else w.vel).sign()
        if t >= still: ok &= (a == b).flatten(1).all(1); ok &= ~w.fresh if hasattr(w, "fresh") else True
    return out, ok
with torch.no_grad():
    for label, look in dict(whole_steps="", fractions="--speed 0.4 1", clutter="--texture 0.3 --blocks 2 --objects 2", clutter_grown="--texture 0.3 --blocks 2 --objects 2 --grow 1 --copies 6").items():
        s = "--size 28 --objects 1 --blocks 0 --texture 0 --steps 400 --worlds 16 --grow 0 --copies 0".split() + look.split()
        a = fl.parser().parse_args(s); net = fl.Medium(a, fl.grid(28, a.device)); fl.train(net, a)
        for tag, sp in dict(whole=["1", "1"], fractions=["0.4", "1"]).items():
            b = fl.parser().parse_args("--size 28 --objects 1 --blocks 0 --texture 0 --worlds 16 --speed".split() + sp)
            w = scenes.Scene(128, b, 99); f, ok = world_frames(w, 20, 8)
            roll(net, f, ok, 10, 10, f"trained {label}, tested {tag}")
