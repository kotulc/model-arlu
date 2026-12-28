"""One unit for moving scenes and puzzles, on any graph.

Reading: a node hears its neighborhood through fixed looks (one per number that describes a link) and one learned look: the
match, a linked node found by comparing what both hold. Memory, none of it learned: its last changes, copies of what it was
shown, what brought its value here, its last forecast.
Deciding, every round: where its value goes and what it turns into, what it makes itself (its own answer or the match's), and
how much it doubts the result. Nodes hear each other's decisions in the next round.
Learning: one local error per node and round, truth * log(forecast) - forecast. No error passes between nodes, rounds or steps.
Levels: clusters of nodes form a coarser graph that runs the same unit.
Growth: levels, copies, making values and the tally are added only once they have lowered the error twice in a row; with --same 1, what doesn't pay goes again.
"""
import json
import sys
import time
from copy import copy

import torch
from torch.nn.functional import one_hot, relu

import flow as fl
from flow import parser as options
from scenes import MODES, test


def every(rounds):
    """Several rounds (G, M, C) as one set of examples of each model (G, t M, C)."""
    return torch.stack(list(rounds), 1).flatten(1, 2)


def squares(v):
    return v, v * v


def lead(p):
    """1 for the largest color, 0 for the others."""
    return torch.zeros_like(p).scatter_(1, p.argmax(1, keepdim=True), 1.0)


class Pace:
    """The learning rate of each of G models. --pace 1: when the losses of --look lessons are not clearly lower than before, it tries
    half the rate and keeps it only if they then are; when they are clearly higher, it starts over."""

    def __init__(self, args):
        self.args, self.losses, self.before = args, [], None
        self.rate, self.trial = torch.full((args.seeds,), float(args.rate)), torch.zeros(args.seeds, dtype=torch.bool)
        self.done = torch.zeros(args.seeds, dtype=torch.bool)  # models that learn no more
        self.set()

    def set(self):
        self.step = (self.rate * ~self.done).to(self.args.device)[:, None, None]

    def see(self, loss):
        """loss (G,), NaN where nothing was asked. Returns the step size (G, 1, 1)."""
        self.losses.append(loss)
        if not self.args.pace or len(self.losses) < self.args.look:
            self.losses = self.losses if self.args.pace else []
            return self.step
        now, self.losses = torch.stack(self.losses).cpu(), []
        many = (~now.isnan()).sum(0).clamp(min=2)
        mean = now.nanmean(0)
        now = mean, (now - mean).pow(2).nansum(0) / (many - 1) / many
        if self.before is not None:
            old, trial = self.before, self.trial
            gain = (old[0] - now[0]) / (old[1] + now[1] + 1e-12).sqrt()
            failed, worse = trial & (gain < 2), gain < -4  # half the rate didn't pay; the world has changed
            self.trial = ~trial & ~worse & (gain < 2)
            self.rate = torch.where(failed, 2 * self.rate, torch.where(worse, self.args.rate, self.rate / (1 + self.trial.float())))
            now = [torch.where(failed, a, b) for a, b in zip(old, now)]
            self.set()
        self.before = now
        return self.step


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
    """The unit at one level of the graph, for G models side by side. The world shows V channels, it forecasts Z colors.
    A node's inputs come in two blocks: C0 that stay the same through the rounds of a step, and C1 that change, followed by the
    features. So the first are read, and taught, once a step."""

    def __init__(self, args, g, parent=None, child=False, V=None, Z=None):
        self.args, self.g, self.G, self.Z, self.up = args, g, args.seeds, Z or args.colors, parent
        self.link = self.look = self.tape = None  # which runs use the parent, the copies (None: all); the last forecasts
        self.linked, self.reads = parent is not None, args.copies  # is the parent computed; how many copies are read
        Z, B, V = self.Z, g.score.shape[1], V or self.Z
        self.V, self.B, self.H = V, B, 3 + Z
        self.says = 2 * Z + 1  # leading answer, shares, doubt
        self.D = V * (1 + args.copies) + Z  # what a node holds: what it is shown, its copies, its last forecast
        self.C0 = 1 + B * (2 * V * args.slots + V + Z + 2) + MODES * args.steer + args.mix * child + B * V * args.copies
        self.C1 = self.H * (parent is not None) + B * self.H + (B + 2) * self.says + self.D + (V + 1) * args.tally
        C, gens = self.C0 + self.C1, [torch.Generator(args.device).manual_seed(args.seed + g.N + i) for i in range(self.G)]
        draw = lambda *s: torch.stack([torch.randn(*s, generator=gen, device=args.device) for gen in gens])
        zero = lambda *s: torch.zeros(self.G, *s, device=args.device)
        odds = lambda k: torch.log(torch.tensor(max(k - 1.0, 1.0))).item()
        # What a node decides: where its value goes and what it turns into; its doubt; what it makes: how much, how far to trust itself
        # over the match, and its own colors
        self.parts = [B, Z * Z, int(parent is not None), 1, 1, 1, Z]
        W = zero(C + args.mix, sum(self.parts))
        W[:, 0, :B] = odds(len(g.src) / g.N) * torch.linalg.pinv(g.score, rtol=1e-4) @ g.own  # the first input is the constant
        W[:, 0, B:B + Z * Z:Z + 1] = odds(Z)
        self.maps = dict(F=draw(C, args.mix) / C ** 0.5, W=W, look=0.01 * draw(self.D, self.D), take=0.01 * draw(self.D + self.says, Z))
        self.brew, self.making = None, args.make > 0  # which runs may make values (None: all), and whether any does
        self.counts, self.counting = None, args.tally > 0  # the same for hearing the tally
        self.rounds, self.taught = args.rounds, {k: torch.zeros_like(w[:, :, :1]) for k, w in self.maps.items()}
        self.slow, self.pace = {k: w.clone() for k, w in self.maps.items()}, Pace(args)

    def rows(self, v):
        """Per-node values (R, C, N) as examples of each model (G, M, C)."""
        return v.transpose(1, 2).reshape(self.G, -1, v.shape[1])

    def nodes(self, v):
        """The opposite of rows."""
        return v.view(-1, self.g.N, v.shape[2]).transpose(1, 2)

    # Memory: (past changes, value, carry, last shown, copies (R, K, V, N), last forecast)
    def start(self, x, value=None):
        value, blank = x if value is None else value, lambda *s: x.new_zeros(len(x), *s, self.g.N)
        return blank(2 * self.V * self.args.slots), value, blank(2 * self.B), x, blank(self.args.copies, self.V), value

    def see(self, mem, x, value=None):
        """Take in what the world shows; a node's value is that, unless given."""
        past, said, carry, last, copies, _ = mem
        if self.args.copies:
            source = torch.cat([last[:, None], copies[:, :-1]], 1)
            copies = torch.where(source.amax(2, keepdim=True) > 0, source, copies)
        if self.args.slots:
            past = torch.cat([past[:, 2 * self.V:], relu(x - last), relu(last - x)], 1)
        return past, x if value is None else value, carry, x, copies, said

    def observe(self, mem, mode, below):
        """What a node knows before the rounds: its inputs, those of copies nobody reads left out, what it holds, and where
        anything changed around it."""
        g, args, (past, x, carry, shown, copies, said) = self.g, self.args, mem
        if self.look is not None:
            copies = copies * self.look[:, :, None, None]
        parts = [torch.ones_like(x[:, :1]), g.moments(torch.cat([past, shown, said], 1)), carry]
        if args.steer:
            parts.append(one_hot(mode, MODES).float()[:, :, None].expand(-1, -1, g.N))
        parts += [below] * (below is not None) + [g.moments(copies[:, :self.reads].flatten(1, 2))]
        act = g.over(past.amax(1)[:, g.dst]) > 0 if args.slots else torch.ones_like(x[:, 0]) > 0
        return self.rows(torch.cat(parts, 1)), torch.cat([shown, said, copies.flatten(1, 2)], 1), act

    def count(self, now, before):
        """The tally one round on: what the linked nodes counted, less what they heard from here: (links - 1) times what this
        node said the round before last. Exact on trees; with loops, things are counted more than once."""
        g = self.g
        heard = g.over((now[:, :, g.dst] * (g.src != g.dst)))
        if before is None:
            return heard + now
        links = g.over((g.src != g.dst).float())
        return heard - (links - 1) * before

    def ask(self, h, mem, mode):
        """The parent level decides, after hearing its clusters' mean features: its intention for each node, and its memory."""
        level, parent, count, _ = self.up
        feed = self.nodes(h)
        feed = feed.new_zeros(*feed.shape[:2], level.g.N).index_add_(2, parent, feed) / count
        _, mem = level.step(mem, mode, feed)
        self.above, Qc = level.last
        above = level.intent(self.above, Qc, level.moved)[:, :, parent]
        return above if self.link is None else above * self.link[:, None, None], mem

    def step(self, mem, mode=None, below=None):
        """Forecast the next frame, or answer, in rounds. Each round a node decides its features, shares over edges P (R, E), over
        the cluster move U (R, N), over colors Q (R, Z, Z, N), what is made (amount, answer) and its doubt. The parent level
        decides after the first round. `below`: the children's mean features. Returns the forecast (R, Z, N) and the new memory.
        If gradients are on, it keeps what learning needs: every round's forecast, inputs, and what the maps said (`leaves`):
        errors go from the forecast back to those, never through a map to another round."""
        own, top = mem if self.up else (mem, None)
        g, args, Z, B, (past, x, carry, last, copies, _) = self.g, self.args, self.Z, self.B, own
        teach, w, C0, C1 = torch.is_grad_enabled(), self.maps, self.C0, self.C1
        leaf = lambda v: v.detach().requires_grad_(teach)
        fixed, holds, act = self.observe(own, mode, below)
        R, one, used, held = len(x), torch.ones_like(x[:, :1]), fixed.shape[2], self.rows(holds)
        base = {k: fl.times(fixed, w[k][:, :used]) for k in "FW"}
        read = lambda k, v, at=C0: fl.times(v, w[k][:, at:at + v.shape[2]])
        seek, known = leaf(fl.times(held, w["look"])), fl.times(held, w["take"][:, :self.D]) if self.making else None
        score = (g.start(self.nodes(seek)) * holds[:, :, g.dst]).sum(1)  # one linked node, by all that both hold
        score = score.masked_fill(~g.linked, -1e9) if hasattr(g, "linked") else score
        share = g.softmax(score.detach())[0] * (score.detach() > -1e8)
        above = x.new_zeros(R, self.H * (self.up is not None), g.N)
        self.above, self.tape, notes, asked = None, [], [], False
        heard, says = x.new_zeros(R, self.H, g.N), torch.cat([x.new_zeros(R, 2 * Z, g.N), one], 1)
        before, tally, older = says, torch.cat([holds[:, :self.V], one], 1), None  # what is shown, summed up, and of how many nodes
        found = g.over(share[:, None] * holds[:, :, g.dst])
        for _ in range(self.rounds + 1):
            s = [above, g.moments(torch.cat([heard, says], 1)), before, found, g.over(share[:, None] * says[:, :, g.dst])]
            if args.tally:
                many = tally[:, -1:].clamp(min=1)
                news = torch.cat([(tally[:, :-1] / many).clamp(-2, 2), many.log() / 4], 1) * self.counting
                s.append(news if self.counts is None else news * self.counts[:, :, None])
                if self.counting:
                    tally, older = self.count(tally, older), tally
            s = self.rows(torch.cat(s, 1))
            h = relu(base["F"] + read("F", s))
            s = torch.cat([s, h], 2)
            out = {"W": leaf(base["W"] + read("W", s))}
            a, turn, up, doubt, much, alone, mine = self.nodes(out["W"]).split(self.parts, 1)
            with_up = up[:, 0] if asked else None  # in the first round the parent hasn't decided yet
            if asked and self.link is not None:
                with_up = with_up.masked_fill(self.link[:, None] == 0, -1e9)
            P, U = g.softmax((g.start(a) * g.score.T).sum(1), with_up)
            Q = turn.reshape(R, Z, Z, g.N).softmax(2)
            P = torch.where(act[:, g.src], P, g.own)
            U = None if U is None else torch.where(act, U, 0.0)
            Q = torch.where(act[:, None, None], Q, torch.eye(Z, device=x.device)[None, :, :, None])
            heard, told = self.intent(P.detach(), Q.detach(), x), self.rows(says)
            p = self.forecast(x, P, U, Q, self.above)
            if self.making:  # by the amount made, its own answer or the match's in place of what arrives
                out["take"] = leaf(known + read("take", told, self.D))
                mate, alone = g.softmax(score, alone[:, 0])
                made = g.over(mate[:, None] * g.end(self.nodes(out["take"]).softmax(1))) + alone[:, None] * mine.softmax(1)
                much = much.sigmoid() * (1 if self.brew is None else self.brew[:, :, None])
                p = (1 - much) * p + much * made
            now = p.detach()
            doubt, before = doubt.sigmoid(), says
            sure = doubt.detach()
            says = torch.cat([lead(now) * (sure < args.sure), torch.tanh(torch.logit(now, 1e-4) / 4), sure], 1)
            self.tape.append((p, doubt))
            if teach:
                notes.append((s, told, out))
            if self.linked and not asked:
                above, top = self.ask(h, top, mode)
                asked = True
        self.notes = (fixed, held, seek, notes) if teach else None
        self.last, self.moved, out = (P.detach(), Q.detach()), x, now
        # The carry: the moments of the sender's intention and of the arrival direction, by mass
        flow = (x[:, :, None] * self.last[1]).sum((1, 2))[:, g.src] * self.last[0]
        shape = g.over(self.last[0][:, None] * g.score.T[None])[:, :, g.src]
        carry = torch.cat([g.into(flow[:, None] * shape), g.into(flow[:, None] * g.score.T[None])], 1)
        own = (past, out, carry / (out.sum(1, keepdim=True) + 1e-3), last, copies, out)
        return out, ((own, top) if self.up else own)

    def learn(self, true):
        """Teach every round the truth (R, Z, N), NaN where the world shows none, and its doubt whether it was wrong; the parent
        level learns from its clusters' mean."""
        if self.linked and self.up[0].tape:
            level, parent, count, _ = self.up
            level.learn(fl.pool(true, parent, count))
        known, true, good = ~true.isnan(), true.nan_to_num(0.0), 0
        if not known.any():
            return
        for out, doubt in self.tape:
            wrong = (out.argmax(1) != true.argmax(1)).float()[:, None]
            right = wrong * (doubt + 1e-6).log() + (1 - wrong) * (1 - doubt + 1e-6).log()
            good = good + ((true * (out + self.args.floor).log() - out) * known).sum((1, 2)) + (right * known.any(1, keepdim=True)).sum((1, 2))
        fixed, held, seek, notes = self.notes
        kinds = list(notes[0][2])
        d = iter(torch.autograd.grad(good.sum(), [n[2][k] for n in notes for k in kinds] + [seek] * self.making))
        with torch.no_grad():
            asked, T, C1 = known.any(1).view(self.G, -1).sum(1), len(notes), self.C1
            rate = self.pace.see(torch.where(asked > 0, -good.view(self.G, -1).sum(1) / T / asked, torch.nan))
            d, seek = [{k: next(d) for k in kinds} for _ in notes], next(d, None)
            told, fixed, held = {}, squares(fixed), squares(held)
            deep = max(1, self.args.batch // notes[0][0].numel())  # rounds taught at once: huge arrays are slow
            for t in range(0, T, deep):
                s, says = (every(n[i] for n in notes[t:t + deep]) for i in range(2))
                errs, h = {k: every(v[k] for v in d[t:t + deep]) / T for k in kinds}, s[:, :, C1:]
                cares = errs["W"].clone()  # features learn what moves and makes need, not what doubt needs
                cares[:, :, sum(self.parts[:3])] = 0
                back = fl.times(cares, self.maps["W"][:, self.C0 + C1:].transpose(1, 2)) * (h > 0)
                s = squares(s)
                lessons = [("F", back, fixed, [v[:, :, :C1] for v in s]), ("W", errs["W"], fixed, s)]
                if self.making:
                    lessons.append(("take", errs["take"], held, squares(says)))
                if self.making and not t:
                    lessons.append(("look", seek / T, held, None))  # the same in all rounds
                for k, *lesson in lessons:
                    new = self.lesson(*lesson, T if k != "look" else 1)
                    told[k] = [a + b for a, b in zip(told[k], new)] if k in told else new
            for k, (use, step) in told.items():
                self.teach(k, use, step, rate, (held if k in ("look", "take") else fixed)[0].shape[2])
            for k, w in self.maps.items():
                self.slow[k].lerp_(w, 1 - self.args.slow)

    # Learning from what comes later, as rewards do: the error is linear in the truth, so traces can carry it back in time
    def mark(self, at, keep):
        """Remember how the last forecast of node `at` (G,), in each color, depended on the maps; older traces fade to keep (G,)."""
        (fixed, held, seek, notes), lives = self.notes, torch.arange(self.G)
        kinds = list(notes[0][2])
        leaves = [n[2][k] for n in notes for k in kinds] + [seek] * self.making
        logs = sum((p[lives, :, at] + self.args.floor).log() for p, _ in self.tape) / len(self.tape)  # (G, Z)
        if not hasattr(self, "traces"):
            self.traces = {k: torch.zeros(self.G, self.Z, *w.shape[1:]) for k, w in self.maps.items()}
            self.use, self.seen = torch.zeros(self.G, self.maps["W"].shape[1]), 0
        for v in self.traces.values():
            v *= keep[:, None, None, None]
        reads = [torch.cat([fixed, s], 2) for s, _, _ in notes]
        self.seen += 1
        self.use += (sum(v.abs().mean(1) for v in reads) / len(reads) - self.use) / self.seen
        for z in range(self.Z):
            d = iter(torch.autograd.grad(logs[:, z].sum(), leaves, retain_graph=z < self.Z - 1))
            for v, (_, says, _) in zip(reads, notes):
                err = {k: next(d) for k in kinds}
                n = self.C0 + self.C1
                back = fl.times(err["W"], self.maps["W"][:, n:].transpose(1, 2)) * (v[:, :, n:] > 0)
                self.traces["W"][:, z] += v.transpose(1, 2) @ err["W"]
                self.traces["F"][:, z] += v[:, :, :n].transpose(1, 2) @ back
                if self.making:
                    self.traces["take"][:, z] += torch.cat([held, says], 2).transpose(1, 2) @ err["take"]
            if self.making:
                self.traces["look"][:, z] += held.transpose(1, 2) @ next(d)

    @torch.no_grad()
    def credit(self, d):
        """The truth was d (G, Z) more than what was forecast. Inputs that are rarely on move further; the step as a whole has the
        size of the error."""
        e = self.traces["W"] / (self.use + 1 / self.seen)[:, None, :, None]
        step = self.args.stride / (1e-6 + (e * self.traces["W"]).sum((1, 2, 3)) / self.Z)
        for k, w in self.maps.items():
            w += torch.einsum("g,gz,gzcd->gcd", step, d, e if k == "W" else self.traces[k])

    def lesson(self, d, fixed, more, T):
        """What some of the T rounds teach a map that should have said d more (G, t M, D), having read `fixed` (G, M, C), the same in
        all rounds, and `more` (G, t M, C'), both with their squares: how much each input was used, and its step. Each example's
        share is divided by the size of its input."""
        rounds = lambda v: v.view(self.G, -1, fixed[0].shape[1], v.shape[2])
        size = (1 + fixed[1].sum(2, keepdim=True)[:, None] + (rounds(more[1].sum(2, keepdim=True)) if more else 0)).view(self.G, -1, 1)
        learns = (T * d.abs() > 1e-5).any(2, keepdim=True) / size / T  # only examples with something to learn count, rounding aside
        d = d / size
        ask = lambda v, x: fl.times(v.transpose(1, 2), x)  # (D, C), turned at the end: up to 7 times faster on Apple GPUs than x^T v
        both = lambda i, v: torch.cat([ask(rounds(v).sum(1), fixed[i])] + ([ask(v, more[i])] if more else []), 2).transpose(1, 2)
        return both(1, learns), both(0, d)

    def teach(self, k, use, d, rate, n):
        """The learning rule: map k takes the step d (G, C, D), its first n inputs the fixed ones. Each input's step is divided by its
        use ** even * mean use ** (1 - even): 1 lets rare inputs learn as fast as common ones, 0 treats all alike.
        Then inputs that were taught much hold back for new ones (--keep): the least taught of those in use move most, the
        others less, by how much more they were taught; the step as a whole keeps its size."""
        mean = use.sum(1, keepdim=True) / self.maps[k].shape[1]  # over all inputs, also those not computed now: models don't notice each other
        d = d / (use ** self.args.even * mean ** (1 - self.args.even) + 1)
        gap = self.maps[k].shape[1] - d.shape[1]  # inputs of copies nobody reads
        part = lambda v: (v[:, :n], v[:, n + gap:])
        if self.args.keep:
            now = d.pow(2).sum(2, keepdim=True)
            for v, new in zip(part(self.taught[k]), now.split([n, now.shape[1] - n], 1)):
                v += new
            d = d * self.spare(now, torch.cat(part(self.taught[k]), 1) + 1e-30)
        for v, new in zip(part(self.maps[k]), (rate * d).split([n, d.shape[1] - n], 1)):
            v += new

    def spare(self, now, taught):
        """What share of its step (G, C, 1) each input takes, by the sizes of its step now and of all it was taught."""
        least = now.sum(1, keepdim=True) / (now / taught).sum(1, keepdim=True).clamp(min=1e-30)  # mean over inputs, by use
        share = (least / taught).clamp(max=1) ** self.args.keep
        return share * (now.sum(1, keepdim=True) / (now * share.pow(2)).sum(1, keepdim=True).clamp(min=1e-30)).sqrt()


class Size:
    """How many parts of one kind to use, out of `most`, found by trials on the same step: some runs, drawn anew each step,
    work with the parts on trial, and each step of a trial's second half is also computed the other way, from the same memory. They pay
    if that shows a lower error with them by two standard errors.
    Grow: all parts left at once, since where only the fifth copy helps the first four look useless without it. They stay if
    they pay twice in a row; if not, the next trial takes twice as long.
    Trim: after every success, for the last --span steps of a trial only; until then every run has the kept parts. Half of the kept parts, the last ones, are on trial. They go if twice in a row they don't pay
    and help no more than the time before: what is still being learned gets its time. If they pay, half as many are tried. Once some parts are kept, each has a price, the error it must save
    per unit of value: a spare part always helps a little, and more so while the unit still learns.
    Then the two take turns, each time for twice as long. Parts that were all thrown out again pay their price from the start.
    Longer trials give parts more time to be learned, not more comparisons: those are as many as in the first, spread out.
    One number a step, the mean over the runs, so one run or many are judged alike."""

    least = 10  # steps a verdict needs

    def __init__(self, most, span, seed, device, price=0.02):
        self.most, self.kept, self.on, self.now, self.price = most, 0, None, span, price
        self.span, self.looks, self.known = span, max(span // 2, self.least), False  # comparisons per trial; were these parts thrown out before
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
        if self.trim and self.t < self.now - self.span:  # a kept part has nothing to learn from a longer trial: wait
            with_them = 1.0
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
        half = self.now - self.span // 2 if self.trim else self.now // 2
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
        self.same, self.asked, self.G = args.same, None, args.seeds
        make = (lambda *a: Size(*a, args.price)) if args.same else (lambda *a: fl.Trial(*a, args.rest))
        self.grow = {k: [make(n, args.span, args.seed + i + 10 * g, "cpu") for g in range(self.G)] for i, (k, n) in enumerate(most.items()) if n}

    maps, pace = property(lambda self: self.top.maps), property(lambda self: self.top.pace)

    def grown(self):
        """Parts in use beyond one level without copies, by kind; a list if there are several models."""
        return {kind: ts[0].kept if self.G == 1 else [t.kept for t in ts] for kind, ts in self.grow.items()}

    def finish(self, g):
        """Model g learns and grows no more. Its averaged maps, which answer tests, are still behind: they take over what it learned."""
        for level in self.levels():
            level.pace.done[g] = True
            level.pace.set()
            for k, w in level.maps.items():
                level.slow[k][g] = w[g]
        for ts in self.grow.values():
            ts[g].begin(False, 0) if self.same else ts[g].begin(0, ts[g].span)  # nothing more on trial

    def only(self, g, slow=False):
        """Model g by itself, for tests; slow: with its averaged maps."""
        net = copy(self)
        net.G, net.grow, levels = 1, {k: [ts[g]] for k, ts in self.grow.items()}, []
        for level in self.levels():
            levels.append(copy(level))
            levels[-1].G, levels[-1].maps = 1, {k: w[g:g + 1] for k, w in (level.slow if slow else level.maps).items()}
        for level, up in zip(levels, levels[1:]):
            level.up = (up, *level.up[1:])
        net.top = levels[0]
        return net

    def error(self, true):
        """Each run's error at the last step (R,), the same the maps learn from; NaN where nothing was asked."""
        known, out, true = ~true.isnan(), self.top.tape[-1][0].detach(), true.nan_to_num(0.0)
        err = ((out - true * (out + self.args.floor).log()) * known).sum((1, 2))
        return torch.where(known.flatten(1).any(1), err, torch.nan)

    def levels(self):
        level = self.top
        while level:
            yield level
            level = level.up and level.up[0]

    @torch.no_grad()
    def again(self, true):
        """Each run's error if the last step is done once more as the unit is set now; leaves no trace."""
        kept = [dict(vars(level)) for level in self.levels()]
        self.top.step(*self.asked)
        err = self.error(true)
        for level, old in zip(self.levels(), kept):
            vars(level).update(old)
        return err

    @torch.no_grad()
    def compare(self, true):
        """For every kind with a trial being judged: the last step once more, each run with the part if it was without it and the
        other way round. Changes neither memory nor what is learned. Returns how much lower each run's error is with it,
        per unit of value shown."""
        out, value = {}, true.nansum((1, 2)).view(self.G, -1).mean(1).clamp(min=1e-6).repeat_interleave(len(true) // self.G)
        if true.isnan().all():
            return out
        err = None
        for kind, trials in self.grow.items():
            judged = [t for t in trials if t.judging()]
            if judged:
                err, flip = self.error(true) if err is None else err, lambda: [setattr(t, "on", ~t.on) for t in judged]
                on = torch.cat([t.on for t in trials]).to(err.device)
                flip()
                self.mask(kind, torch.cat([t.mask() for t in trials]))
                other = self.again(true)
                flip()
                self.mask(kind, torch.cat([t.mask() for t in trials]))
                out[kind] = torch.where(on, other - err, err - other) / value
        return out

    def judge(self, true):
        """Every trial hears the errors of its model's runs, the same the maps learn from."""
        less = self.less if self.same else {kind: self.error(true) for kind in self.grow}
        for kind, trials in self.grow.items():
            for g, (trial, mine) in enumerate(zip(trials, less[kind].view(self.G, -1) if kind in less else [None] * self.G)):
                if trial.on is not None and not self.pace.done[g]:  # the first step after a start has nothing on trial
                    trial.judge(mine if not self.same or trial.judging() else None)

    def use(self, R, trial=True):
        """Set the parts in use by R runs: the kept ones and, with trial, the ones on trial."""
        n = R // self.G
        for kind, trials in self.grow.items():
            self.mask(kind, torch.cat([t.draw(n) if trial else t.fixed().expand(n, -1) for t in trials]))

    def mask(self, kind, mask):
        """Which runs use which parts of a kind (R, most)."""
        used, mask = max(t.used() for t in self.grow[kind]), mask.to(self.args.device)
        for k, level in enumerate(self.levels()):
            if kind == "copies":
                level.look, level.reads = mask, used
            elif kind == "make":
                level.brew, level.making = mask, used > 0
            elif kind == "tally":
                level.counts, level.counting = mask, used > 0
            elif level.up:
                level.link, level.linked = mask[:, k], k < used

    def start(self, x, value=None):
        x = self.flat(x)
        self.use(len(x), trial=False)
        return self.top.start(x, value) if value is not None else self._start(self.top, x)

    def see(self, mem, x, value=None):
        x = self.flat(x)
        return self.top.see(mem, x, value) if value is not None else self._see(self.top, mem, x)

    def step(self, mem, mode=None):
        """Forecast; the tape holds every round's forecast and doubt."""
        self.asked = (mem, mode)
        out, mem = self.top.step(mem, mode)
        return (out.view(*out.shape[:2], self.n, self.n) if self.n else out), mem, self.top.tape

    def learn(self, tape, value, true):
        true = self.flat(true)
        self.less = self.compare(true) if self.grow and self.same else {}  # before the maps change
        self.top.learn(true)
        if self.grow:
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
    p.add_argument("--even", type=float, default=0.5, help="how far each input's step is divided by its own use (0 to 1)")
    p.add_argument("--tally", type=int, default=1, help="nodes can also pass on a sum of what is shown and how many it counts")
    p.add_argument("--same", type=int, default=0, help="1: growth compares each step with and without the part, and trims (Size)")
    p.add_argument("--price", type=float, default=0.02, help="error each kept part must save per unit of value (--same 1)")
    p.add_argument("--rest", type=float, default=1.0, help="how long growth rests after a round of failed trials, next to the round")
    p.add_argument("--keep", type=float, default=0.5, help="how far inputs that were taught much hold back for new ones (0 to 1)")
    p.add_argument("--floor", type=float, default=1e-2, help="added to a forecast in the error; amounts below it are hardly learned")
    p.add_argument("--sure", type=float, default=0.03, help="a node stops, and says its leading answer, below this doubt")
    p.add_argument("--pace", type=int, default=1, help="the rate falls when errors stall (0 / 1)")
    p.add_argument("--look", type=int, default=100, help="how many lessons it looks back")
    p.add_argument("--batch", type=int, default=2 * 10 ** 7, help="most numbers in an array of rounds taught at once")
    p.add_argument("--slow", type=float, default=0.998, help="share the averaged maps keep each lesson")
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
