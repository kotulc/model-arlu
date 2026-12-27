"""Small checks behind docs/theory.md: what a node must remember, and how fast answers can travel. Seconds on one CPU thread.
 echo    counting on trees and rings: b(t+1) = sum of the neighbors' b(t) - (links - 1) b(t-1) counts every node once
 ways    counting on a grid with loops: by direction, or by clusters
 loops   majority learned on a tree and on a torus
 says    majority on a tree: what is passed on, and how far errors travel back to teach it
 reach   rounds until every node of a ring knows the mean: plain averaging against averaging that remembers one round
 clock   majority taught every round: one rule for all rounds, with and without knowing which round it is
 phase   a value moves v pixels a step, 0 < v < 1, in whole jumps: the best guess of the next jump from the last K
 brief   the same from two running numbers instead of a record
 gain    one learning step for noisy and for exact lessons: fixed, falling, or set by how much of the error is signal
 chase   rounds to follow d links: one link a round, or by also passing on where the found node points
Usage: python scripts/theory.py NAME ... (without names: all that take seconds)"""
import math
import sys

import torch


torch.set_num_threads(1)


def tree(n, g):
    """A random tree: A (n, n)."""
    A = torch.zeros(n, n, dtype=torch.float64)
    for i in range(1, n):
        j = torch.randint(i, (1,), generator=g).item()
        A[i, j] = A[j, i] = 1
    return A


def ring(n):
    eye = torch.eye(n, dtype=torch.float64)
    return eye.roll(1, 0) + eye.roll(-1, 0)


def echo():
    g = torch.Generator().manual_seed(0)
    for name, A in (("random tree, 60 nodes", tree(60, g)), ("ring, 15 nodes", ring(15)), ("grid, 7 x 7", None)):
        if A is None:
            line = torch.diag(torch.ones(6, dtype=torch.float64), 1)
            line, eye = line + line.T, torch.eye(7, dtype=torch.float64)
            A = torch.kron(line, eye) + torch.kron(eye, line)
        n, links = len(A), A.sum(1)
        far = torch.full((n, n), 99.0, dtype=torch.float64)
        P = torch.eye(n, dtype=torch.float64)
        for d in range(n):
            far = torch.where((P > 0) & (far > d), float(d), far)
            P = ((P + A @ P) > 0).double()
        x = torch.randn(n, dtype=torch.float64, generator=g)
        before, now, out = torch.zeros(n, dtype=torch.float64), x, []
        for t in range(1, 9):
            new = A @ now + x if t == 1 else A @ now - (links - 1) * before
            before, now = now, new
            out.append((now - (far <= t).double() @ x).abs().max().item())
        print(f"echo   {name:24} largest miscount after rounds 1 to 8:", *(f"{e:.1e}" if e > 1e-9 else "0" for e in out))


def ways():
    """Two ways to count on a grid with loops, 8 x 8: by direction (rows, then columns), or up and down a tree of clusters.
    And a question that echoes can't spoil: the largest value."""
    n, g = 8, torch.Generator().manual_seed(0)
    x = torch.randn(n, n, dtype=torch.float64, generator=g)
    line = torch.diag(torch.ones(n - 1, dtype=torch.float64), 1)
    line = line + line.T
    links = line.sum(1, keepdim=True)

    def count(v):
        before, now = torch.zeros_like(v), v
        for t in range(n - 1):
            before, now = now, (line @ now + v if t == 0 else line @ now - (links - 1) * before)
        return now
    rows = count(count(x).T).T
    up, rounds = x, 0
    while up.numel() > 1:
        up, rounds = up.unfold(0, 2, 2).unfold(1, 2, 2).sum((2, 3)), rounds + 1
    most = x
    for _ in range(2 * n - 2):
        near = torch.nn.functional.pad(most, (1, 1, 1, 1), value=-99.0)
        most = torch.stack([most, near[:-2, 1:-1], near[2:, 1:-1], near[1:-1, :-2], near[1:-1, 2:]]).amax(0)
    print(f"ways   total on an 8 x 8 grid: by direction off by {(rows - x.sum()).abs().max():.0e} in {2 * n - 2} rounds, "
        f"by clusters off by {(up - x.sum()).abs().max():.0e} in {2 * rounds}; largest value off by {(most - x.max()).abs().max():.0e}")


def loops(name="torus", older=1, steps=1500, runs=64, rounds=10):
    """Majority taught every round, a network per round, on a tree of 31 nodes or a 5 x 5 torus. A node hears the sums over
    its neighbors, its number of links and, with older, what it said the round before the last."""
    if name == "tree":
        A = torch.zeros(31, 31)
        for i in range(1, 31):
            A[i, (i - 1) // 2] = A[(i - 1) // 2, i] = 1
    else:
        A = (torch.kron(ring(5), torch.eye(5, dtype=torch.float64)) + torch.kron(torch.eye(5, dtype=torch.float64), ring(5))).float()
    torch.manual_seed(0)
    n, links = len(A), A.sum(1)
    make = lambda: torch.nn.Sequential(torch.nn.Linear(5 + older, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(),
        torch.nn.Linear(64, 1))
    nets = torch.nn.ModuleList([make() for _ in range(rounds)])
    opt = torch.optim.Adam(nets.parameters(), 3e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def play(R):
        b = (torch.rand(R, n) < 0.3 + 0.4 * torch.rand(R, 1)).float()
        y, said, before, outs = (b.sum(1, keepdim=True) > n / 2).float(), 0 * b, 0 * b, []
        for net in nets:
            parts = [b, b @ A, said, said @ A, links.expand_as(b) / 4] + [before] * older
            outs.append(net(torch.stack(parts, 2))[..., 0])
            before, said = said, outs[-1].detach() / 4
        return torch.stack(outs), y
    for _ in range(steps):
        out, y = play(runs)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y.expand_as(out))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(nets.parameters(), 1.0)
        opt.step()
        plan.step()
    with torch.no_grad():
        out, y = play(4000)
        hit = (out > 0) == (y > 0.5)
        print(f"loops  {name:6}{'older' if older else 'plain':6}", *(f"{v:.3f}" for v in hit.float().mean((1, 2))), flush=True)


def says(hops=1, free=2, steps=1500, runs=64, rounds=10, seed=0):
    """What must nodes tell each other? Majority on the tree of 31 nodes, a network per round, every round taught the truth. Nodes
    pass on their answer and `free` numbers of their own choice. The error of a round teaches the free numbers of the last
    --hops rounds (0: never, 1: one round back, 9: all). hops -1: the exact (sum, how many) instead of free numbers."""
    A = torch.zeros(31, 31)
    for i in range(1, 31):
        A[i, (i - 1) // 2] = A[(i - 1) // 2, i] = 1
    torch.manual_seed(seed)
    n, links, exact = 31, A.sum(1), hops < 0
    k = 2 if exact else free
    make = lambda: torch.nn.Sequential(torch.nn.Linear(3 + 3 * (1 + k), 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
        torch.nn.ReLU(), torch.nn.Linear(64, 1 + (0 if exact else k)))
    nets = torch.nn.ModuleList([make() for _ in range(rounds)])
    opt = torch.optim.Adam(nets.parameters(), 3e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def play(R):
        b = (torch.rand(R, n) < 0.3 + 0.4 * torch.rand(R, 1)).float()
        y, outs = (b.sum(1, keepdim=True) > n / 2).float(), []
        fixed = [b, b @ A, links.expand_as(b) / 4]
        count = [torch.stack([2 * b - 1, torch.ones_like(b)])] * 2  # (sum, how many) now and a round before
        blank = [0 * b] * (1 + k)

        def ask(net, now, before):
            out = net(torch.stack(fixed + now + [v @ A for v in now] + before, 2))
            return [out[..., 0], *(torch.tanh(v) for v in out[..., 1:].unbind(2))]
        now, before, loose = blank, blank, blank  # loose: the last words, open to the error of the next round
        for t, net in enumerate(nets):
            if exact:
                old, last = count
                new = last @ A + last if t == 0 else last @ A - (links - 1) * old
                count = [last, new]
                now = [now[0], *(new / 16)]
            out = ask(net, loose if hops == 1 else now, before)
            outs.append(out[0])
            shut = lambda v: [v[0].detach() / 4, *(v[1:] if hops > 1 else [u.detach() for u in v[1:]])]
            if hops == 1:  # said again from closed inputs, so that the next error stops here
                again = ask(net, now, before)
                loose = [again[0].detach() / 4, *again[1:]]
            before, now = now, shut(out) if not exact else [out[0].detach() / 4, *now[1:]]
        return torch.stack(outs), y
    for _ in range(steps):
        out, y = play(runs)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y.expand_as(out))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(nets.parameters(), 1.0)
        opt.step()
        plan.step()
    with torch.no_grad():
        out, y = play(4000)
        name = {-1: "exact sum and number", 0: "free, never taught", 1: "free, one round back"}.get(hops, "free, all rounds back")
        print(f"says   {name:24}", *(f"{v:.3f}" for v in ((out > 0) == (y > 0.5)).float().mean((1, 2))), flush=True)


def reach():
    for n in (15, 31, 63, 127, 255):
        A = ring(n) / 2
        x = torch.zeros(n, dtype=torch.float64)
        x[0] = n
        plain, t1 = x, 0
        W = (torch.eye(n, dtype=torch.float64) + 2 * A) / 3
        while (plain - 1).abs().max() > 0.05:
            plain, t1 = W @ plain, t1 + 1
        gap = 1 - torch.linalg.eigvalsh(W)[-2].item()
        w = 2 / (1 + math.sqrt(1 - (1 - gap) ** 2))
        before, now, t2 = x, W @ x, 1
        while (now - 1).abs().max() > 0.05:
            before, now, t2 = now, w * (W @ now) + (1 - w) * before, t2 + 1
        print(f"reach  ring of {n:4}: averaging {t1:6} rounds, remembering one round {t2:4}, exact counting {n // 2:4}")


def clock(steps=2500, seeds=2, runs=64, kinds=(0, 1, 2)):
    """ceiling.py's majority, a small network of its own for this test; the clock is which round it is, 8 on/off inputs."""
    from argparse import Namespace
    from ceiling import draw, score
    args = Namespace(side=5, wait=11, delay=6)
    for name, kind in (("shared", 0), ("shared, told the round", 1), ("shared, passes on its count", 2)):
        if kind not in kinds:
            continue
        rows = []
        for seed in range(seeds):
            torch.manual_seed(seed)
            g, extra = torch.Generator().manual_seed(seed), dict(((0, 0), (1, 8), (2, 0)))[kind]
            net = torch.nn.Sequential(torch.nn.Linear(7 + extra, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(),
                torch.nn.Linear(64, 1))
            opt = torch.optim.Adam(net.parameters(), 3e-3)
            plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

            def play(b):
                near = lambda v: [v, v.roll(1, 1), v.roll(-1, 1)]
                said, before, outs = torch.zeros_like(b), torch.zeros_like(b), []
                for r in range(8):
                    if kind == 2:  # what is passed on is the exact count, not the answer
                        c = 2 * b - 1
                        new = c + c.roll(1, 1) + c.roll(-1, 1) if r == 0 else said.roll(1, 1) + said.roll(-1, 1) - before
                        new = c.sum(1, keepdim=True).expand_as(c) if r >= 6 else new
                        before, said = said if r else c, new
                        parts = near(b) + near(said / 4) + [before / 4]
                    else:
                        parts = near(b) + near(said) + [before]
                        tick = torch.zeros(*b.shape, 8)
                        tick[..., r] = 1
                    s = torch.stack(parts, 2)
                    outs.append(net(torch.cat([s, tick], 2) if kind == 1 else s)[..., 0])
                    if kind != 2:
                        before, said = said, torch.tanh(outs[-1].detach() / 4)
                return torch.stack(outs)

            for _ in range(steps):
                b, y = draw(args, runs, g)
                b = b.float()
                out = play(b)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y.float().expand_as(out))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                plan.step()
            with torch.no_grad():
                b, y = draw(args, 4000, g)
                rows.append([score((v > 0).long(), y) for v in play(b.float())])
        print(f"clock  {name:28}", *(f"{sum(c) / len(c):.3f}" for c in zip(*rows)), flush=True)


def phase(n=400000):
    """The next jump given the last K, for speeds and phases drawn evenly: how often the best guess is right."""
    g = torch.Generator().manual_seed(0)
    v, p = torch.rand(2, n, generator=g, dtype=torch.float64)
    jumps = lambda t: (torch.floor(p + (t + 1) * v) - torch.floor(p + t * v)).long()
    for K in (0, 1, 2, 3, 4, 6, 9, 12, 16):
        code = sum((jumps(t) << t for t in range(K)), torch.zeros(n, dtype=torch.long))
        _, code = torch.unique(code, return_inverse=True)
        on = torch.zeros(int(code.max()) + 1).index_add_(0, code, jumps(K).float())
        count = torch.bincount(code).float()
        chance = on / count
        gone = (chance * count).sum() / n
        covered = (chance ** 2 * count).sum() / n / gone  # share of the way covered by an even-handed forecast
        print(f"phase  last {K:2} jumps: {len(count):3} histories, next jump guessed {(torch.maximum(chance, 1 - chance) * count).sum() / n:.3f}, "
            f"left open {((chance > 0.001) & (chance < 0.999)).float().mul(count).sum() / n:.3f}, jumps foreseen {covered:.3f}")


def brief(n=400000):
    """The same guess from two running numbers a value could carry along: its mean jump so far, and the steps since its last."""
    g = torch.Generator().manual_seed(1)
    v, p = torch.rand(2, n, generator=g, dtype=torch.float64)
    for T in (6, 16, 32, 64):
        J = torch.stack([torch.floor(p + (t + 1) * v) - torch.floor(p + t * v) for t in range(T + 1)])
        ago = lambda what: torch.where(J[:T] == what, torch.arange(T)[:, None], -1).amax(0)
        code = (J[:T].sum(0).long() * (T + 1) + T - 1 - ago(1)) * (T + 1) + T - 1 - ago(0)
        _, code = torch.unique(code, return_inverse=True)
        on, count = torch.zeros(int(code.max()) + 1).index_add_(0, code, J[T].float()), torch.bincount(code).float()
        print(f"brief  mean and last jump after {T:2} steps: jumps foreseen {((on / count) ** 2 * count).sum() / on.sum():.3f}")


def gain(dim=20, steps=4000, runs=64):
    """A linear cell taught by the delta rule, steps divided by the input's size. The truth is exact or noisy, and all weights
    change halfway. Error in the weights, relative to knowing nothing, just before the change and at the end."""
    def job(noise, rule):
        g = torch.Generator().manual_seed(0)
        truth, w = torch.randn(runs, dim, generator=g), torch.zeros(runs, dim)
        m, v, rate = torch.zeros(runs, dim), torch.full((runs, dim), 1e-6), torch.ones(runs, 1)
        seen, slow, n, stat = 0, torch.zeros(runs, dim), torch.zeros(runs, 1), [torch.zeros(runs, 1), torch.zeros(runs, 1)]
        out, fast = [], []
        for t in range(steps):
            if t == steps // 2:
                truth = torch.randn(runs, dim, generator=g)
            x = torch.randn(runs, dim, generator=g)
            y = (truth * x).sum(1, keepdim=True) + noise * torch.randn(runs, 1, generator=g)
            e, es = y - (w * x).sum(1, keepdim=True), y - (slow * x).sum(1, keepdim=True)
            d = e * x / x.pow(2).sum(1, keepdim=True)
            if rule == "full":
                w = w + d
            elif rule == "falling":
                w = w + d / (1 + t / 50)
            elif rule == "signal":  # how alike this lesson and the usual one are: (mean lesson)^2 / mean squared lesson
                m, v = m + 0.05 * (d - m), v + 0.05 * (d * d - v)
                share = (m.pow(2).sum(1, keepdim=True) / v.sum(1, keepdim=True)).clamp(0, 1)
                rate = rate + 0.05 * ((dim * share).clamp(0.002, 1) - rate)
                w = w + rate * d
            elif rule == "twin":  # the same pair, but the better one hands its weights over and sets the rate: slow halves, fast doubles
                w, n = w + rate * d, n + 1
                slow = slow + (w - slow) / n
                gap, seen = e.pow(2) - es.pow(2), seen + 1
                stat[0], stat[1] = stat[0] + gap, stat[1] + gap ** 2
                if seen == 50:
                    mean = stat[0] / seen
                    sure = 2 * ((stat[1] / seen - mean ** 2).clamp(min=0) / seen).sqrt()
                    calm, new = (mean > sure).float(), (mean < -sure).float()
                    rate = (rate * (1 - calm / 2) * (1 + new)).clamp(max=1)
                    w, slow = calm * slow + (1 - calm) * w, new * w + (1 - new) * slow
                    n, seen, stat = n * (1 - calm) * (1 - new) + calm + new, 0, [0 * mean, 0 * mean]
            else:  # two: a fast learner and the mean of where it has been; the mean starts over once the fast one errs less
                new = w + d
                n = n + 1
                slow = slow + (new - slow) / n
                gap = e.pow(2) - es.pow(2)  # same step: the fast one's error less the mean's, before either learned from it
                for k in range(2):
                    stat[k] = stat[k] * 0.98 + (gap ** (k + 1)) * 0.02
                sure = ((stat[1] - stat[0] ** 2).clamp(min=0) * 0.01).sqrt()
                back = ((stat[0] < -2 * sure) & (n > 100)).float()
                slow, n = back * new + (1 - back) * slow, (1 - back) * n + back
                w = new
            says = slow if rule in ("two", "twin") else w
            if t in (steps // 2 - 1, steps - 1):
                out.append(((says - truth).pow(2).sum(1) / truth.pow(2).sum(1)).median().item())
            if t == steps // 2 + 200:
                fast.append(((says - truth).pow(2).sum(1) / truth.pow(2).sum(1)).median().item())
        return out[0], fast[0], out[1]

    print("gain   error left: before the change, 200 steps after it, at the end")
    for rule in ("full", "falling", "signal", "two", "twin"):
        print(f"gain   {rule:8}", "  |  ".join(f"{name} " + " / ".join(f"{e:.1e}" for e in job(noise, rule)) for name, noise in
            (("exact", 0.0), ("noisy", 3.0))), flush=True)


def chase(n=64):
    g = torch.Generator().manual_seed(0)
    order = torch.randperm(n, generator=g)
    to = torch.empty(n, dtype=torch.long)
    to[order[:-1]], to[order[-1]] = order[1:], order[-1]  # one long chain; its end points to itself
    end = order[-1]
    hop, t1 = to.clone(), 1
    while not (hop == end).all():
        hop, t1 = to[hop], t1 + 1
    leap, t2 = to.clone(), 1
    while not (leap == end).all():
        leap, t2 = leap[leap], t2 + 1
    print(f"chase  chain of {n}: one link a round {t1} rounds, passing on the pointer {t2}")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("echo", "ways", "reach", "phase", "brief", "gain", "chase"):
        if name[:-1] == "clock":  # clock0, clock1, clock2: one kind alone, to run them side by side
            clock(kinds=(int(name[-1]),))
        elif name[:5] == "loops" and name != "loops":  # loopstree0, loopstorus1: a graph, without or with the older round
            loops(name[5:-1], int(name[-1]))
        elif name[:4] == "says" and name != "says":  # says-1, says0, says1, says9, and says1:2 for seed 2
            hops, _, seed = name[4:].partition(":")
            says(int(hops), seed=int(seed or 0))
        else:
            globals()[name]()
