"""One unit for moving scenes and puzzles, on any graph.

Reading: a node hears its neighborhood through fixed looks (one per number that describes a link) and one learned look: the
match, a linked node found by comparing what both hold. Memory, none of it learned: its last changes, copies of what it was
shown, what brought its value here, its last forecast, the trail of its value's moves.
Deciding, every round: where its value goes and what it turns into, what it makes itself (its own answer or the match's), and
how much it doubts the result. Nodes hear each other's decisions in the next round.
Learning: one local error per node and round, truth * log(forecast) - forecast. No error passes between nodes, rounds or steps.
Levels: clusters of nodes form a coarser graph that runs the same unit.
Growth: levels, copies, making values, the tally (--tally) and rounds are added only once they have lowered the error twice in
a row; with --same 1, what doesn't pay goes again.
"""
import json
import sys
import time

import torch
from torch.nn.functional import one_hot, pad, relu

import flow as fl
from flow import parser as options
from scenes import MODES, test


class Step(torch.autograd.Function):
    """x (G, M, C) @ w (G, C, D). Its lesson: each example's step divided by the size of its input, each input's by its
    use ** even * mean use ** (1 - even): 1 lets rare inputs learn as fast as common ones, 0 treats all inputs alike."""

    @staticmethod
    def forward(ctx, x, w, even):
        ctx.save_for_backward(x, w)
        ctx.even = even
        return x @ w

    @staticmethod
    def backward(ctx, d):
        (x, w), even = ctx.saved_tensors, ctx.even
        size = x.pow(2).sum(2, keepdim=True) + 1
        learns = (d != 0).any(2, keepdim=True)  # only examples with something to learn count
        use = (x.pow(2) / size * learns).sum(1)[:, :, None]
        use = use ** even * use.mean(1, keepdim=True) ** (1 - even)
        return d @ w.transpose(1, 2), x.transpose(1, 2) @ (d / size) / (use + 1), None


def lead(p):
    """1 for the largest color, 0 for the others."""
    return torch.zeros_like(p).scatter_(1, p.argmax(1, keepdim=True), 1.0)


class Pace:
    """The learning rate. --pace 1: when the losses of --look lessons are not clearly lower than before, it tries half the rate
    and keeps it only if they then are; when they are clearly higher, it starts over."""

    def __init__(self, args):
        self.args, self.rate, self.losses, self.before, self.trial = args, args.rate, [], None, False

    def see(self, loss):
        self.losses.append(loss)
        if self.args.pace and len(self.losses) == self.args.look:
            now, self.losses = torch.tensor(self.losses), []
            old, gain = self.before, 0
            if old is not None:
                gain = (old.mean() - now.mean()) / ((old.var() + now.var()) / len(now) + 1e-12).sqrt()
            if self.trial and gain < 2:  # it didn't pay
                self.rate, self.trial = self.rate * 2, False
                return self.rate
            if gain < -4:  # the world has changed
                self.rate = self.args.rate
            elif old is not None:
                self.trial = not self.trial and bool(gain < 2)
                self.rate /= 1 + self.trial
            self.before = now
        return self.rate


class Twin:
    """The learning rate (--pace 2). Two sets of maps: the one that learns, and the slow one, the mean of where it has been, which
    answers. Every third lesson both are judged on the same step. After --look verdicts, if one clearly errs less, both
    go on from it: the slow one at half the rate (lessons are noisy), the learning one at double the rate (still far away)."""

    def __init__(self, args):
        self.args, self.rate, self.n, self.t, self.gaps = args, args.rate, 0, 0, []

    def due(self):
        self.t += 1
        return self.t % 3 == 0

    def see(self, gap, levels):
        """gap: how much more the learning maps erred than the slow ones, per unit of value."""
        self.gaps.append(gap)
        if len(self.gaps) < self.args.look:
            return
        v, self.gaps = torch.tensor(self.gaps), []
        sure = 2 * v.std() / len(v) ** 0.5
        if abs(v.mean()) <= sure:
            return
        calm = bool(v.mean() > 0)
        self.rate, self.n = min(self.rate * (0.5 if calm else 2), self.args.rate), 0
        for level in levels:
            for k, w in level.maps.items():
                a, b = (w, level.slow[k]) if calm else (level.slow[k], w)
                a.data.copy_(b)


class Links(fl.Graph):
    """Nodes linked by K kinds of links A (K, N, N), 1 where node i reads node j. Each kind is one number of a link, read as
    an average; a node also reads itself. There are no positions."""

    def __init__(self, A):
        own = torch.eye(A.shape[1], device=A.device)
        src, dst = (A.sum(0) + own > 0).nonzero(as_tuple=True)
        at = lambda a: a[..., src, dst]
        self.N, self.src, self.dst, self.own = len(own), src, dst, at(own)
        self.pos, self.rel = A.new_zeros(self.N, 2), A.new_zeros(len(src), 2)
        self.linked = at(A.sum(0)) > 0
        self.read = torch.stack([self.own, *at(A / A.sum(2, keepdim=True).clamp(min=1))], 1)
        self.score = torch.stack([self.own, *at(A)], 1)
        self.out, self.come = self.table(src), self.table(dst)
        self.near = torch.cat([dst, dst[:1]])[self.out]
        self.weigh = torch.cat([self.read, 0 * self.read[:1]])[self.out]


class Layer(fl.Level):
    """The unit at one level of the graph, for G seed groups. The world shows V channels, it forecasts Z colors."""

    def __init__(self, args, g, parent=None, child=False, V=None, Z=None):
        self.args, self.g, self.G, self.Z, self.up = args, g, args.seeds, Z or args.colors, parent
        self.link = self.look = self.tape = None  # which runs use the parent, the copies (None: all); the last forecasts
        self.linked, self.reads = parent is not None, args.copies  # is the parent computed; how many copies are read
        Z, B, V = self.Z, g.score.shape[1], V or self.Z
        self.V, self.B, self.H = V, B, (3 + Z) * args.move
        self.says = 2 * Z + 1 if args.tell else 0  # leading answer, shares, doubt
        self.D = V * (1 + args.copies) + Z  # what a node holds: what it is shown, its copies, its last forecast
        C = 1 + B * V * args.copies + B * (2 * V * args.slots + V * args.sight + Z) + MODES * args.steer + 4 * args.trail
        C += 2 * B * args.move + args.mix * child + self.H * (parent is not None)
        C += (V + 1) * args.tally
        C += B * self.H + (B + args.older) * self.says + (self.D + self.says) * args.match
        gen = torch.Generator(args.device).manual_seed(args.seed + g.N)
        draw = lambda *s: torch.randn(self.G, *s, generator=gen, device=args.device)
        zero, self.maps = lambda *s: torch.zeros(self.G, *s, device=args.device), {}
        self.maps["F"] = draw(C, args.mix) / C ** 0.5
        if args.move:  # where a value goes, what it turns into; the first input is the constant
            odds = lambda k: torch.log(torch.tensor(max(k - 1.0, 1.0))).item()
            W = self.maps["W"] = zero(C + args.mix, B + Z * Z + (parent is not None))
            W[:, 0, :B] = odds(len(g.src) / g.N) * torch.linalg.pinv(g.score, rtol=1e-4) @ g.own
            W[:, 0, B:B + Z * Z:Z + 1] = odds(Z)
        if args.make:  # amount made, how much to trust itself over the match, own colors
            self.maps["O"] = zero(C + args.mix, 2 + Z)
            self.maps["O"][:, 0, 0] = -args.shy
        if args.match:
            self.maps["look"], self.maps["take"] = 0.01 * draw(self.D, self.D), 0.01 * draw(self.D + self.says, Z)
        if args.tell:
            self.maps["doubt"] = zero(C + args.mix + Z, 1)
        for w in self.maps.values():
            w.requires_grad_()
        self.brew, self.making = None, args.make > 0  # which runs may make values (None: all), and whether any does
        self.counts, self.counting = None, args.tally > 0  # the same for hearing the tally
        self.rounds, self.gains, self.paid = 1 if args.grow else args.rounds, [], False
        self.slow, self.pace = {k: w.detach().clone() for k, w in self.maps.items()}, Pace(args)
        self.twin = None  # shared by all levels, set by the unit

    def use(self, s, name):
        """s w per seed group: (R, C, N) x (G, C, D) -> (R, D, N). Inputs of copies nobody reads are left out."""
        (R, C, N), w = s.shape, self.maps[name]
        gap = (self.args.copies - self.reads) * self.B * self.V if name in ("F", "W", "O", "doubt") else 0
        if gap:
            lo = 1 + self.reads * self.B * self.V
            w = torch.cat([w[:, :lo], w[:, lo + gap:]], 1)
        return Step.apply(s.transpose(1, 2).reshape(self.G, -1, C), w, self.args.even).view(R, N, -1).transpose(1, 2)

    # Memory: (past changes, value, carry, last shown, copies (R, K, V, N), trail (R, K, 2, N), what was sent, last forecast)
    def start(self, x, value=None):
        value, blank = x if value is None else value, lambda *s: x.new_zeros(len(x), *s, self.g.N)
        past, carry, copies = blank(2 * self.V * self.args.slots), blank(2 * self.B), blank(self.args.copies, self.V)
        return past, value, carry, x, copies, blank(self.args.trail, 2), None, value

    def see(self, mem, x, value=None):
        """Take in what the world shows; a node's value is that, unless given."""
        past, said, carry, last, copies, trail, sent, _ = mem
        if self.args.copies:
            source = torch.cat([last[:, None], copies[:, :-1]], 1)
            copies = torch.where(source.amax(2, keepdim=True) > 0, source, copies)
        if self.args.slots:
            past = torch.cat([past[:, 2 * self.V:], relu(x - last), relu(last - x)], 1)
        if self.args.trail and sent:
            trail = self.travel(trail, *self.settle(sent, x))
        return past, x if value is None else value, carry, x, copies, trail, None, said

    def observe(self, mem, mode=None):
        """What a node knows before the rounds: its inputs (R, C, N), what it holds, and where anything changed around it."""
        g, args, (past, x, carry, shown, copies, trail, _, said) = self.g, self.args, mem
        if self.look is not None:
            copies = copies * self.look[:, :, None, None]
        parts = [torch.ones_like(x[:, :1]), g.moments(copies[:, :self.reads].flatten(1, 2))]
        parts += [g.moments(past)] * (args.slots > 0) + [g.moments(shown)] * args.sight + [g.moments(said)]
        if args.steer:
            parts.append(one_hot(mode, MODES).float()[:, :, None].expand(-1, -1, g.N))
        if args.trail:
            own = trail.flatten(1, 2)  # one history per object: its own and its neighbors' sum say it all
            parts += [own, g.over(own[:, :, g.dst])]
        act = g.over(past.amax(1)[:, g.dst]) > 0 if args.slots else torch.ones_like(x[:, 0]) > 0
        return torch.cat(parts + [carry] * args.move, 1), torch.cat([shown, said, copies.flatten(1, 2)], 1), act

    def count(self, now, before):
        """The tally one round on: what the linked nodes counted, less what they heard from here: (links - 1) times what this
        node said the round before last. Exact on trees; with loops, things are counted more than once."""
        g = self.g
        heard = g.over((now[:, :, g.dst] * (g.src != g.dst)))
        if before is None:
            return heard + now
        links = g.over((g.src != g.dst).float())
        return heard - (links - 1) * before

    def route(self, x, seen, above=None, below=None):
        """Every round: features, shares over edges P (R, E), over the cluster move U (R, N), over colors Q (R, Z, Z, N), what
        is made (amount, answer) and doubt. `above`: the parent's intention; `below`: the children's mean features."""
        g, args, Z, B, (base, holds, act) = self.g, self.args, self.Z, self.B, seen
        R, one = len(x), torch.ones_like(x[:, :1])
        base = [base] + [below] * (below is not None)
        if self.up:
            base.append(x.new_zeros(R, self.H, g.N) if above is None else above)
        if args.match:  # one linked node, by all that both hold
            score = (self.use(holds, "look")[:, :, g.src] * holds[:, :, g.dst]).sum(1)
            if hasattr(g, "linked"):
                score = score.masked_fill(~g.linked, -1e9)
            share = g.softmax(score)[0].detach() * (score.detach() > -1e8)
        heard, tape, P, U, Q, made = x.new_zeros(R, self.H, g.N), [], None, None, None, None
        says = before = torch.cat([x.new_zeros(R, 2 * Z, g.N), one], 1) if args.tell else x[:, :0]
        tally, older = torch.cat([holds[:, :self.V], one], 1), None  # what is shown, summed up, and how many nodes that was
        for _ in range(self.rounds + 1):
            both = torch.cat([holds, says], 1)
            s = base + [g.moments(heard)] * args.move + [g.moments(says)] * args.tell + [before] * args.older
            s = torch.cat(s + ([g.over(share[:, None] * both[:, :, g.dst])] if args.match else []), 1)
            if args.tally:
                many = tally[:, -1:].clamp(min=1)
                news = torch.cat([(tally[:, :-1] / many).clamp(-2, 2), many.log() / 4], 1) * self.counting
                s = torch.cat([s, news if self.counts is None else news * self.counts[:, :, None]], 1)
                if self.counting:
                    tally, older = self.count(tally, older), tally
            h = relu(self.use(s, "F"))
            e, out = torch.cat([s, h], 1), 0 * x
            if args.move:
                a = self.use(e, "W")
                with_up = a[:, -1] if above is not None else None  # in a first pass the parent hasn't decided yet
                if above is not None and self.link is not None:
                    with_up = with_up.masked_fill(self.link[:, None] == 0, -1e9)
                P, U = g.softmax((a[:, :B, g.src] * g.score.T).sum(1), with_up)
                Q = a[:, B:B + Z * Z].view(R, Z, Z, g.N).softmax(2)
                P = torch.where(act[:, g.src], P, g.own)
                U = None if U is None else torch.where(act, U, 0.0)
                Q = torch.where(act[:, None, None], Q, torch.eye(Z, device=x.device)[None, :, :, None])
                heard = self.intent(P, Q, x).detach()
            if self.making:
                o = self.use(e, "O")
                own = o[:, 2:].softmax(1)
                if args.match:
                    mate, alone = g.softmax(score, o[:, 1])
                    own = g.over(mate[:, None] * self.use(both, "take").softmax(1)[:, :, g.dst]) + alone[:, None] * own
                made = o[:, :1].sigmoid() * (1 if self.brew is None else self.brew[:, :, None]), own
            doubt = one
            if args.tell:
                p = self.forecast(x, P, U, Q, self.above, made).detach()
                doubt, before = self.use(torch.cat([e.detach(), p], 1), "doubt").sigmoid(), says
                says = torch.cat([lead(p) * (doubt < args.sure), torch.tanh(torch.logit(p, 1e-4) / 4), doubt.detach()], 1)
            tape.append((h, P, U, Q, made, doubt))
        return tape

    def forecast(self, x, P, U, Q, Pc, made=None):
        """What a node will hold (R, Z, N): what arrives, or, by the amount made, its own answer in place of that."""
        out = super().forecast(x, P, U, Q, Pc) if self.args.move else 0 * x
        return out if made is None else (1 - made[0]) * out + made[0] * made[1]

    def settle(self, sent, true):
        """What each node should have sent, now that the truth is known: shares times truth / forecast, made to sum to 1
        again. Returns the mass on each edge (R, E) and on each jump of the cluster move, or None."""
        g, (x, P, U, Q, Pc, made) = self.g, sent
        turned, keep = (x[:, :, None] * Q).sum(1), 1 if made is None else 1 - made[0]
        i, land, e = self.up[3] if self.up else (None, None, None)
        for _ in range(fl.SETTLE):
            ratio = keep * (true.nan_to_num(0.0) + 1e-2) / (self.forecast(x, P, U, Q, Pc, made) + 1e-2)
            P = P * ((turned[:, :, g.src] * ratio[:, :, g.dst]).sum(1) + 1e-6)
            total = g.over(P)
            if U is not None:
                worth = (turned[:, :, i] * ratio[:, :, land]).sum(1) * Pc[:, e]
                U = U * (torch.zeros_like(U).index_add_(1, i, worth) + 1e-6)
                total = total + U
                U = U / total
            P = P / total[:, g.src]
        mass = turned.sum(1)
        return mass[:, g.src] * P, None if U is None else mass[:, i] * U[:, i] * Pc[:, e]

    def step(self, mem, mode=None, below=None):
        """Forecast the next frame, or answer. With a parent level, that decides first, after reading this level's features
        from a first pass. Returns the forecast (R, Z, N) and the new memory; keeps every round's forecast for learning."""
        own, top = mem if self.up else (mem, None)
        g, (past, x, carry, last, copies, trail, _, said), above, self.above = self.g, own, None, None
        seen = self.observe(own, mode)
        if self.linked:
            level, parent, count, _ = self.up
            with torch.no_grad():
                h = self.route(x, seen, None, below)[-1][0]
            feed = h.new_zeros(*h.shape[:2], level.g.N).index_add_(2, parent, h) / count
            _, top = level.step(mem[1], mode, feed)
            _, self.above, _, Qc, *_ = level.last
            above = level.intent(self.above, Qc, level.moved)[:, :, parent]
            above = above if self.link is None else above * self.link[:, None, None]
        rounds = self.route(x, seen, above, below)
        self.tape = [(self.forecast(x, P, U, Q, self.above, made), doubt) for _, P, U, Q, made, doubt in rounds]
        off = lambda v: v.detach() if torch.is_tensor(v) else v and tuple(w.detach() for w in v)
        _, P, U, Q, made, _ = self.last = [off(v) for v in rounds[-1]]
        self.moved, out, sent = x, self.tape[-1][0].detach(), None
        if self.args.move:  # the carry: the moments of the sender's intention and of the arrival direction, by mass
            flow, sent = (x[:, :, None] * Q).sum((1, 2))[:, g.src] * P, (x, P, U, Q, self.above, made)
            shape = g.over(P[:, None] * g.score.T[None])[:, :, g.src]
            carry = torch.cat([g.into(flow[:, None] * shape), g.into(flow[:, None] * g.score.T[None])], 1)
            carry = carry / (out.sum(1, keepdim=True) + 1e-3)
        own = (past, out, carry, last, copies, trail, sent, said)
        return out, ((own, top) if self.up else own)

    def deepen(self, gain):
        """One more round once the last one has clearly lowered the error over --span lessons, twice in a row."""
        self.gains.append(gain)
        if len(self.gains) == self.args.span:
            v, self.gains = torch.tensor(self.gains), []
            pays = bool(v.mean() > 2 * v.std() / len(v) ** 0.5)
            self.rounds = min(self.rounds + (pays and self.paid), self.args.rounds)
            self.paid = pays and not self.paid

    def learn(self, true):
        """Teach every round the truth (R, Z, N), NaN where the world shows none, and its doubt whether it was wrong; the parent
        level learns from its clusters' mean."""
        if self.linked and self.up[0].tape:
            level, parent, count, _ = self.up
            level.learn(fl.pool(true, parent, count))
        known, true, good = ~true.isnan(), true.nan_to_num(0.0), 0
        if not known.any():
            return
        worth = [((true * (out + 1e-2).log() - out) * known).sum() for out, _ in self.tape]
        if self.args.grow:
            self.deepen((worth[-1] - worth[-2]).item())
        for w, (out, doubt) in zip(worth, self.tape):
            good = good + w
            if self.args.tell:
                wrong = (out.argmax(1) != true.argmax(1)).float()[:, None]
                right = wrong * (doubt + 1e-6).log() + (1 - wrong) * (1 - doubt + 1e-6).log()
                good = good + (right * known.any(1, keepdim=True)).sum()
        good, names = good / len(self.tape), list(self.maps)
        steps = torch.autograd.grad(good, [self.maps[k] for k in names], allow_unused=True)
        rate, keep = self.args.rate, self.args.slow
        if self.twin:
            rate, keep = self.twin.rate, 1 - 1 / self.twin.n
        elif self.args.pace:
            rate = self.pace.see(-good.item() / known.any(1).sum().item())
        with torch.no_grad():
            for k, d in zip(names, steps):
                if d is not None:
                    self.maps[k] += rate * d
                self.slow[k].lerp_(self.maps[k], 1 - keep)


class Size:
    """How many parts of one kind to use, out of `most`, found by trials on the same step: some runs, drawn anew each step,
    work with the parts on trial, and each step of a trial's second half is also computed the other way, from the same memory. They pay
    if that shows a lower error with them by two standard errors.
    Grow: all parts left at once, since where only the fifth copy helps the first four look useless without it. They stay if
    they pay twice in a row; if not, the next trial takes twice as long.
    Trim: after every success. Half of the kept parts, the last ones, are on trial. They go if twice in a row they don't pay
    and help no more than the time before: what is still being learned gets its time. If they pay, half as many are tried. Once some parts are kept, each has a price, the error it must save
    per unit of value: a spare part always helps a little, and more so while the unit still learns.
    Then the two take turns, each time for twice as long. Parts that were all thrown out again pay their price from the start.
    Longer trials give parts more time to be learned, not more comparisons: those are as many as in the first, spread out.
    One number a step, the mean over the runs, so one run or many are judged alike."""

    least = 10  # steps a verdict needs

    def __init__(self, most, span, seed, device, price=0.02):
        self.most, self.kept, self.on, self.now, self.price = most, 0, None, span, price
        self.looks, self.known = max(span // 2, self.least), False  # comparisons per trial; were these parts thrown out before
        self.gen, self.last = torch.Generator(device).manual_seed(seed), 0.0
        self.begin(False, most)

    def begin(self, trim, n, once=False):
        """Put n parts on trial: kept ones to trim, or new ones. once: the last trial already spoke for the change."""
        self.trim, self.n, self.once, self.t, self.gains = trim, n, once, 0, []

    def mask(self):
        """The parts each run uses, by who has the ones on trial (R, most)."""
        rank, low = torch.arange(self.most, device=self.gen.device), self.kept - self.n * self.trim
        return ((rank < low) | (self.on[:, None] & (rank < low + self.n))).float()

    def draw(self, R):
        """Which runs use which parts (R, most)."""
        with_them = 0.875 if self.trim else 0.5  # few go without kept parts: enough to stay used to it, too few to slow learning
        self.on = torch.rand(R, generator=self.gen, device=self.gen.device) < with_them
        return self.mask()

    def used(self):
        """How many parts have to be computed: those kept and, while training, those on trial."""
        return self.kept + (0 if self.on is None or self.trim else self.n)

    def fixed(self):
        """The kept parts only, for every run: (1, most)."""
        self.on = None
        return (torch.arange(self.most, device=self.gen.device) < self.kept).float()[None]

    def judging(self):
        """Is the coming verdict's step one to compute both ways?"""
        half = self.now // 2
        due = self.looks * (self.t + 1 - half) / (self.now - half)
        return self.n > 0 and self.on is not None and len(self.gains) < due

    def judge(self, less=None):
        """less (R,): how much lower each run's error is with the parts, per unit of value; NaN where nothing was asked; None:
        not computed."""
        self.t += 1
        if less is not None and not less.isnan().all():
            self.gains.append(less.nanmean())
        if self.t < self.now or not self.n or len(self.gains) < self.least:
            return
        v = torch.stack(self.gains)
        price = self.price * self.n * (self.kept > 0 or self.known)  # new parts are free: they have yet to be learned
        pays = (v.mean() - price > 2 * v.std() / len(v) ** 0.5).item()
        last, self.last = self.last, v.mean().item()
        if pays != self.trim and (not self.once or self.trim and self.last > last):  # speaks for a change, but not yet clearly
            self.begin(self.trim, self.n, True)
        elif pays != self.trim:
            self.kept += -self.n if self.trim else self.n
            self.known = self.known or not self.kept
            self.rest() if not self.kept else self.begin(True, max(self.kept // 2, 1))
        elif self.trim and self.n > 1:
            self.begin(True, self.n // 2)
        else:
            self.rest()

    def rest(self):
        """Nothing more to change for now: the other kind of trial, for twice as long."""
        self.now *= 2
        left = self.most - self.kept
        if self.kept and (not self.trim or not left):
            self.begin(True, max(self.kept // 2, 1))
        else:
            self.begin(False, left)


class Unit(fl.Medium):
    """The levels of the unit on graph g, finest first: frames are (R, Z, n, n) on a grid or (R, Z, N) on any graph. In scenes
    a node's value is what it is shown; in puzzles it is given: its last answer."""

    def __init__(self, args, g, V=None, Z=None):
        self.args, self.n, graphs, links = args, None, [g], []
        for _ in range((1 if hasattr(g, "linked") else args.levels) - 1):
            if graphs[-1].N <= 9:  # one neighborhood: nothing left to group
                break
            up, *link = graphs[-1].coarse()
            graphs.append(up)
            links.append(link)
        self.top = Layer(args, graphs[-1], None, len(links) > 0, V, Z)
        for k in range(len(links) - 1, -1, -1):
            self.top = Layer(args, graphs[k], (self.top, *links[k]), k > 0, V, Z)
        most = dict(levels=len(links), copies=args.copies, make=args.make, tally=args.tally) if args.grow else {}
        self.same, self.asked = args.same, None
        self.twin = Twin(args) if args.pace == 2 else None
        for level in self.levels():
            level.twin = self.twin
        kinds = [(k, n, args.span, args.seed + i, args.device) for i, (k, n) in enumerate(most.items()) if n]
        self.grow = {k: Size(*rest, args.price) if args.same else fl.Trial(*rest) for k, *rest in kinds}

    maps = property(lambda self: self.top.maps, lambda self, maps: setattr(self.top, "maps", maps))
    slow, pace = property(lambda self: self.top.slow), property(lambda self: self.top.pace)

    def error(self, true):
        """Each run's error at the last step (R,), the same the maps learn from; NaN where nothing was asked."""
        known, out, true = ~true.isnan(), self.top.tape[-1][0].detach(), true.nan_to_num(0.0)
        err = ((out - true * (out + 1e-2).log()) * known).sum((1, 2))
        return torch.where(known.flatten(1).any(1), err, torch.nan)

    def levels(self):
        level = self.top
        while level:
            yield level
            level = level.up and level.up[0]

    def swap(self, maps=None):
        """Use these maps, one set per level, or the slow ones. Returns the ones used so far."""
        kept = [level.maps for level in self.levels()]
        for level, new in zip(self.levels(), maps or [level.slow for level in self.levels()]):
            level.maps = new
        return kept

    @torch.no_grad()
    def again(self, true):
        """Each run's error if the last step is done once more as the unit is set now; leaves no trace."""
        kept = [{k: getattr(level, k) for k in ("tape", "last", "above", "moved")} for level in self.levels()]
        self.top.step(*self.asked)
        err = self.error(true)
        for level, old in zip(self.levels(), kept):
            for k, v in old.items():
                setattr(level, k, v)
        return err

    @torch.no_grad()
    def compare(self, true):
        """For every kind whose trial is being judged: the last step once more, each run with the part if it was without it and the
        other way round. Changes neither memory nor what is learned. Returns how much lower each run's error is with it,
        per unit of value shown."""
        out, err, value = {}, None, true.nansum((1, 2)).mean().clamp(min=1e-6)
        if true.isnan().all():
            return out
        for kind, trial in self.grow.items():
            if trial.judging():
                err, on = self.error(true) if err is None else err, trial.on
                kept = trial.mask()
                trial.on = ~on
                self.mask(kind, trial, trial.mask())
                other = self.again(true)
                trial.on = on
                self.mask(kind, trial, kept)
                out[kind] = torch.where(on, other - err, err - other) / value
        return out

    def judge(self, true):
        """Every kind's trial hears each run's error, the same the maps learn from."""
        err = self.error(true)
        for trial in self.grow.values():
            if trial.on is not None:  # the first step after a start has nothing on trial
                trial.judge(err)

    def use(self, R=None):
        """Set the parts in use: the kept ones and, given a number of runs R, the ones on trial."""
        for kind, trial in self.grow.items():
            self.mask(kind, trial, trial.draw(R) if R else trial.fixed())

    def mask(self, kind, trial, mask):
        """Which runs use which parts of a kind (R, most)."""
        for k, level in enumerate(self.levels()):
            if kind == "copies":
                level.look, level.reads = mask, trial.used()
            elif kind == "make":
                level.brew, level.making = mask, trial.used() > 0
            elif kind == "tally":
                level.counts, level.counting = mask, trial.used() > 0
            elif level.up:
                level.link, level.linked = mask[:, k], k < trial.used()

    def start(self, x, value=None):
        x = self.flat(x)
        self.use()
        return self.top.start(x, value) if value is not None else self._start(self.top, x)

    def see(self, mem, x, value=None):
        x = self.flat(x)
        return self.top.see(mem, x, value) if value is not None else self._see(self.top, mem, x)

    def step(self, mem, mode=None):
        """Forecast; the tape holds every round's forecast and doubt."""
        self.asked = (mem, mode)
        calm = self.twin and not torch.is_grad_enabled()  # not learning: the slow maps answer
        kept = self.swap() if calm else None
        out, mem = self.top.step(mem, mode)
        if calm:
            self.swap(kept)
        return (out.view(*out.shape[:2], self.n, self.n) if self.n else out), mem, self.top.tape

    def learn(self, tape, value, true):
        true = self.flat(true)
        less = self.compare(true) if self.grow and self.same else {}  # before the maps change
        gap = None
        if self.twin and not true.isnan().all():
            if self.twin.due() and self.twin.n:
                kept = self.swap()
                slow = self.again(true)
                self.swap(kept)
                gap = ((self.error(true) - slow).nanmean() / true.nansum((1, 2)).mean().clamp(min=1e-6)).item()
            self.twin.n += 1
        self.top.learn(true)
        if gap is not None:
            self.twin.see(gap, list(self.levels()))
        if self.grow:
            if self.same:
                for kind, trial in self.grow.items():
                    if trial.on is not None:
                        trial.judge(less.get(kind))
            else:
                self.judge(true)
            self.use(len(true))

    def stop(self, tape):
        """The answer of the first round with little doubt, else of the last (R, Z, N), and which round that was (R, N)."""
        done = torch.stack([d[:, 0] < self.args.sure for _, d in tape])
        done[-1] = True
        at = done.long().argmax(0)
        outs = torch.stack([out for out, _ in tape]).detach()
        return outs.gather(0, at[None, :, None].expand(1, -1, self.top.Z, -1))[0], at


def chosen():
    """Is the unit asked for on the command line of a script that runs several models?"""
    return "unit" in sys.argv[1:]


def parser():
    p = options()
    p.set_defaults(rate=1.0, rounds=7, sight=1)
    if not torch.cuda.is_available() and torch.backends.mps.is_available():
        p.set_defaults(device="mps")  # Apple GPU: faster than its CPU on scenes, slower on small puzzles
    p.add_argument("--make", type=int, default=1, help="nodes can make values of their own")
    p.add_argument("--match", type=int, default=1, help="nodes look at one linked node, by content")
    p.add_argument("--even", type=float, default=0.5, help="how far each input's step is divided by its own use (0 to 1)")
    p.add_argument("--move", type=int, default=1, help="values can move and turn")
    p.add_argument("--tell", type=int, default=1, help="nodes say their answers and doubt every round")
    p.add_argument("--older", type=int, default=1, help="a node remembers what it said the round before the last")
    p.add_argument("--tally", type=int, default=0, help="nodes can also pass on a sum of what is shown and how many it counts")
    p.add_argument("--same", type=int, default=0, help="1: growth compares each step with and without the part, and trims (Size)")
    p.add_argument("--price", type=float, default=0.02, help="error each kept part must save per unit of value (--same 1)")
    p.add_argument("--sure", type=float, default=0.03, help="a node stops, and says its leading answer, below this doubt")
    p.add_argument("--pace", type=int, default=1, help="1: the rate falls when errors stall (Pace), 2: a slow and a fast set of maps decide (Twin)")
    p.add_argument("--look", type=int, default=100, help="how many lessons it looks back")
    p.add_argument("--slow", type=float, default=0.998, help="share the averaged maps keep each lesson")
    p.add_argument("--shy", type=float, default=0.0, help="how little a node makes at first (log odds)")
    return p


def main():
    args = parser().parse_args()
    start = time.time()
    net = Unit(args, fl.grid(args.size, args.device))
    with torch.enable_grad():
        fl.train(net, args)
    took = time.time() - start
    with torch.no_grad():
        out = test(net, args).mean(1)
    print(json.dumps(dict({f"k{k}": round(out[k - 1].item(), 3) for k in (1, 4, 8)}, grown=dict(net.grown(), rounds=net.top.rounds), train=round(took))), flush=True)


if __name__ == "__main__":
    main()
