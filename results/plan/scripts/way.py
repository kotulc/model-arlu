"""One object at fractional speeds: how much of the first step's way the forecast covers, and its error (empty frame: 1).
Usage: way.py KIND [flow options]; KIND told: every node on the object is told its true last jumps."""
import sys, time; sys.path.insert(0, sys.argv[1]); sys.path.insert(1, "scripts")
import torch, flow as fl, scenes
kind, extra, t0 = sys.argv[2], sys.argv[3:], time.time()
def centre(x):
    c = torch.arange(x.shape[-1], device=x.device).float(); m = x.sum((1, 2, 3)) + 1e-6
    return torch.stack([(x.sum((1, 3)) * c).sum(1) / m, (x.sum((1, 2)) * c).sum(1) / m], 1)
class World(scenes.Scene):
    """A scene that remembers its object's last jumps (R, K, 2)."""
    past = None
    def step(self):
        before = self.pos[:, 0].floor().clone(); super().step(); jump = self.pos[:, 0].floor() - before
        self.past = torch.cat([jump[:, None], self.past[:, :-1]], 1); self.past[self.fresh] = 0
def look(net, w):
    x = w.frame()
    if kind == "told": net.top.told = w.past[..., None] * (x.flatten(2) > 0)[:, None]
    return x
def world(a, R, seed):
    w = World(R, a, seed); w.past = torch.zeros(R, max(a.trail, 1), 2, device=a.device); return w
with torch.no_grad():
    out = []
    for seed in (0, 10, 20):
        base = "--size 28 --objects 1 --blocks 0 --texture 0 --steps 400 --worlds 16 --seeds 4 --grow 0 --copies 0 --levels 1 --speed 0.4 1"
        a = fl.parser().parse_args(base.split() + ["--seed", str(seed)] + extra)
        net = fl.Medium(a, fl.grid(a.size, a.device)); w = world(a, 64, seed); x = look(net, w); mem = net.start(x)
        for _ in range(a.steps):
            mem = net.see(mem, x); _, mem, tape = net.step(mem); w.step(); n = look(net, w); net.learn(tape, None, n); x = n
        w = world(a, 64, 99); x = look(net, w); mem = net.start(x); s = [0, 0, 0, 0]; age = torch.zeros(2, max(a.trail, 1), device=a.device)
        for t in range(60):
            mem = net.see(mem, x)
            if a.trail and t > 12:  # how true the trail is on the object: error left, as a share of the jumps' squares
                on = (x.flatten(2) > 0)[:, None].float(); told = w.past[..., None] * on
                age[0] += ((mem[5] * on - told) ** 2).sum((0, 2, 3)); age[1] += (told ** 2).sum((0, 2, 3))
            y, mem, _ = net.step(mem); v = w.vel.sign().clone(); w.step(); n = look(net, w)
            if t > 12:
                ok = (v == w.vel.sign()).flatten(1).all(1) & ~w.fresh; path = centre(n) - centre(x); go = centre(y.clamp(0, 1)) - centre(x)
                for i, q in enumerate(((go * path).sum(1), path.pow(2).sum(1), (y - n).pow(2).sum((1, 2, 3)), n.pow(2).sum((1, 2, 3)))): s[i] = s[i] + q[ok].sum()
            x = n
        trust = [round(v, 2) for v in (age[0] / age[1]).tolist()]
        out.append((round((s[0] / s[1]).item(), 2), round((s[2] / s[3]).item(), 2)))
    print(f"{kind:7}{' '.join(extra):34} way, error: {out} trail error by age {trust}  {time.time() - t0:.0f} s", flush=True)
