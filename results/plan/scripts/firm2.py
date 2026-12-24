"""Without new training: what if values commit more to their best move while the medium runs blind? Shares are raised to a power."""
import sys, torch; sys.path.insert(0, "scripts")
import flow as fl, video, scenes
soft, power = fl.Graph.softmax, [1.0]
fl.Graph.softmax = lambda self, s, extra=None: soft(self, s * power[0], None if extra is None else extra * power[0])
def shapes(net, a, P, K=8):
    w = scenes.Scene(128, a, 1000); mem = net.start(w.frame()); hit = torch.zeros(K); n = 0
    for lap in range(4):
        for _ in range(12): x = w.frame(); mem = net.see(mem, x); _, mem, _ = net.step(mem); w.step()
        start = w.frame(); mem = net.see(mem, start); m = mem; whole = torch.ones(128, dtype=torch.bool, device=a.device)
        for k in range(K):
            power[0] = P if k else 1.0; y, m, _ = net.step(m); y = y.clamp(0, 1); m = net.see(m, y); power[0] = 1.0; w.step(); whole &= ~w.fresh
            both, moved = scenes.overlap(y, w.frame(), start); u = whole & moved; hit[k] += (both * u).sum().item() / u.sum().item() / 4
        mem = net.see(mem, w.frame())
    return [round(hit[k].item(), 3) for k in (0, 1, 3, 7)]
with torch.no_grad():
    for seed in (10, 20, 30):
        s = ["--seed", str(seed)]
        a = fl.parser().parse_args(["--steps", "600"] + s); net = fl.Medium(a, fl.grid(20, a.device)); fl.train(net, a)
        for P in (1, 2, 1000): print("shapes seed", seed, "power", P, shapes(net, a, P), flush=True)
    p = fl.parser(); p.add_argument("--mspeed", type=float, default=2.0); pool = video.digits("train", "cuda"); test = video.digits("test", "cuda")
    for seed in (1, 2):
        b = p.parse_args(["--worlds", "8", "--steps", "150", "--seed", str(seed)]); net = fl.Medium(b, fl.grid(64, b.device)); fl.train(net, b, video.Moving(32, pool, b, seed))
        for P in (1, 2, 1000):
            power[0] = P; e, h = video.score(net, b, test, windows=2); print("video seed", seed, "power", P, "err", [round(e[k].item()) for k in (0, 4, 9)], "overlap", [round(h[k].item(), 3) for k in (0, 4, 9)], flush=True)
        power[0] = 1.0
