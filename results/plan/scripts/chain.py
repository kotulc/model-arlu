"""Do the lookup puzzles survive the forecast lesson? Worst depth of 1 to 8."""
import sys, argparse, torch; sys.path.insert(0, "scripts"); import depth, noisy; from own import Own, D_
import own; from torch.nn.functional import normalize, one_hot
def chain(task, seed, teach, pace, steps=1000):
    a = argparse.Namespace(device="cpu", even=0, deaf=0, rate=5.0, rounds=2); n = depth.N; gen = torch.Generator().manual_seed(seed)
    if task == "noisy":
        o = argparse.Namespace(dims=16, extra=0, fold=0); w = torch.linalg.qr(torch.randn(16, 16, generator=gen))[0], None
        draw = lambda R, d: noisy.draw(o, w, 0.5, R, d, gen)[:2]
    else: draw = lambda R, d: depth.draw(R, d, gen)
    src, dst = torch.ones(n + 1, n + 1).nonzero(as_tuple=True); C = draw(1, 1)[0].shape[2]
    m = Own(a, C, depth.VALUES, src, dst, seed); asked = one_hot(torch.full((16,), n), n + 1).float()
    N = 16 * (n + 1); off = torch.arange(16)[:, None] * (n + 1)  # the 16 worlds as one graph
    f = Own(a, C, depth.VALUES, (src + off).flatten(), (dst + off).flatten(), seed); 
    for _ in range(steps):
        k = m.rounds(); x, Y = draw(16, k)
        if teach == "both":
            flat = x.reshape(1, N, C); f.look = m.look; f.setup(flat.clamp(min=0), "both", "use", pace, 64); f.foresee(flat, flat.clamp(min=0)); m.look = f.look
        m.teach = "both"; m.learn(*m.say(x, k), asked, Y[:, -1:].expand(-1, n + 1))
    x, Y = draw(1000, 8); return min((m.say(x, k + 1)[0][:, n].argmax(1) == Y[:, k]).float().mean().item() for k in range(8))
with torch.no_grad():
    torch.set_num_threads(1); t, teach, pace = sys.argv[1], sys.argv[2], float(sys.argv[3])
    print(t, teach, pace, [round(chain(t, s, teach, pace), 3) for s in range(3)])
