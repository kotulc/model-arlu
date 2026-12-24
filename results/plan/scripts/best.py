"""The most of the way anyone could cover knowing the last K jumps of a value: the mean next jump per history."""
import sys, torch; sys.path.insert(0, "scripts")
import flow as fl, scenes
a = fl.parser().parse_args("--device cpu --size 28 --objects 1 --blocks 0 --texture 0 --speed 0.4 1".split())
torch.set_num_threads(4)
w = scenes.Scene(20000, a, 5); hist = torch.zeros(20000, 12, 2); H, J = [], []
for t in range(70):
    p, v = w.pos[:, 0].floor().clone(), w.vel[:, 0].sign().clone(); w.step(); j = w.pos[:, 0].floor() - p
    ok = (v == w.vel[:, 0].sign()).all(1) & ~w.fresh
    if t > 12: H.append(hist[ok].clone()); J.append(j[ok])
    hist = torch.cat([j[:, None], hist[:, :-1]], 1); hist[w.fresh] = 0
H, J = torch.cat(H), torch.cat(J); n = len(H) // 2
for K in (1, 2, 4, 6, 8, 12):
    code = ((H[:, :K] + 1).permute(0, 2, 1).reshape(-1, K) * 3 ** torch.arange(K).float()).sum(1).long(); y = J.reshape(-1)
    m = 3 ** K; half = 2 * n; s = torch.zeros(m).index_add_(0, code[:half], y[:half]); c = torch.bincount(code[:half], minlength=m)
    g = (s / c.clamp(min=1))[code[half:]]; q = y[half:]
    print(f"K {K:2}: way {(g * q).sum() / (q * q).sum():.2f}")
