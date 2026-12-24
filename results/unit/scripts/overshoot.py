"""What does a high starting rate leave behind on mazes? Silent features, weight sizes, over learning."""
import sys, types
from concurrent.futures import ProcessPoolExecutor
import torch
import unit, whole, riddles


def job(j):
    rate, seed = j
    torch.set_num_threads(1)
    sys.argv = ["x"]
    p = unit.parser()
    p.set_defaults(grow=0, levels=1, seeds=1, rounds=7, copies=6, slots=0, sight=1, mix=48, make=1, match=1, tell=1, older=1,
        pace=1, shy=0.0, device="cpu", even=0.5, rate=rate, seed=seed)
    a = p.parse_args([])
    for k, v in dict(side=5, wait=11, delay=6, runs=16, doubt=a.sure).items():
        setattr(a, k, v)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    A, X, _ = whole.draw(a, "reach", 2, g)
    net = riddles.Solver(a, A, X.shape[3], 2)
    seen, real = [], torch.relu
    use = net.net.top.use
    def spy(s, name, *r):
        out = use(s, name, *r)
        if name == "F":
            seen.append((out > 0).float().mean((0, 2)).detach())
        return out
    lines = []
    for i in range(1500):
        net.play(*whole.draw(a, "reach", 16, g)[1:])
        if i + 1 in (50, 200, 500, 1500):
            net.net.top.use = spy
            net.play(whole.draw(a, "reach", 100, g)[1])
            net.net.top.use = use
            on = torch.stack(seen).mean(0); seen.clear()
            size = {k: round(w.abs().max().item(), 1) for k, w in net.net.maps.items()}
            lines.append(f"rate {rate} seed {seed} step {i + 1:5}: silent {(on < .001).float().mean():.2f} always on {(on > .999).float().mean():.2f} "
                f"largest weights {size} now {net.net.pace.rate:.3f} score {whole.grade(a, net, 'reach', g)[0]}")
    return "\n".join(lines)


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        print("\n".join(ex.map(job, [(r, s) for r in (0.3, 2.0) for s in (0, 1)])))
