"""Flow medium: the space-time medium on any graph whose nodes have positions, with optional coarser levels.

Every node holds a value per color. Each step it reads its neighborhood through moments over its edges (sum,
centre and spread of each signal), hears its neighbors' intentions the same way (where they send and what their
value turns into), and carries the moments of what brought its value here. Two maps shared by all nodes of a level
(F: features, W: scores) give coefficients on each edge's geometry (self, dy, dx, dy², dx², dy dx; whitened over the
graph's edges); a softmax over the node's edges gives its shares. Shares over colors say what a value turns into. Nodes
repeat this --rounds times, hearing each other's new intentions, then every value moves and turns. A node that sees no
change around it keeps its value: it neither decides nor learns.
Levels: nodes are grouped into clusters (about 4 nodes each) that form a coarser graph; it runs the same model on the
clusters' mean value and its children's mean features, and learns from their next mean value. A fine node hears its
cluster's intention and has one more move, "go with my cluster": that share travels by the cluster's shares, to the
node nearest to where its cluster sends it.
Memory: each node keeps its last --slots changes and a chain of --copies copies. The first shows the node's value a step
ago, each other one what the copy before it showed a step ago; while there is nothing to copy (all colors empty), a copy
keeps what it has. Nodes also read what they and their neighbors forecast a step ago for now. None of this is learned.
Trail (--trail K): a value takes the record of its last K moves along, by the shares that move it, once these are
corrected by what really came (shares times truth / forecast).
Growth (--grow 1): a medium starts with one level and no copies, and keeps a part only if it pays (see Trial).
Messages (--talk M): every round a node also says M values in 0..1; its neighbors hear their moments next round.
What a listener's lesson asks of what it heard goes one hop back and teaches the speaker.
Learning, every round, from the next frame only: truth / forecast where each value landed gives each node what
it should have sent; the delta rule corrects W, and F one layer back. Only messages' credit travels between
nodes (one hop). Each input's step is divided by its activity over the graph.
"""
import argparse
import base64
import json
import time

import torch
from torch.nn.functional import pad, relu

from grid import ROOT
from scenes import MODES, Scene, test


torch.set_flush_denormal(True)  # vanishing numbers make CPU steps many times slower
SETTLE = 4  # times the shares are corrected by what came, before the trail moves


def whiten(phi):
    """phi (E, k) made orthonormal over the graph's edges: phi G^-1/2 with G = phi^T phi / E."""
    vals, vecs = torch.linalg.eigh(phi.T @ phi / phi.shape[0])
    return phi @ vecs @ torch.diag(vals.clamp(min=1e-6) ** -0.5) @ vecs.T


class Graph:
    """Nodes with positions pos (N, 2) and directed edges src -> dst (self loops included), their offsets, and the
    edge bases: for reading moments (a constant first) and for scores (the self edge first)."""

    def __init__(self, pos, src, dst):
        self.pos, self.src, self.dst, self.N = pos, src, dst, pos.shape[0]
        self.rel = pos[dst] - pos[src]
        self.own = (src == dst).float()
        dy, dx = self.rel.unbind(1)
        shape = [dy, dx, dy * dy, dx * dx, dy * dx]
        self.read = whiten(torch.stack([torch.ones_like(dy)] + shape, 1))
        self.score = whiten(torch.stack([self.own] + shape, 1))
        self.out, self.come = self.table(src), self.table(dst)  # each node's edges, out and in
        self.near = torch.cat([dst, dst[:1]])[self.out]  # (N, K), any node where there is no edge: it weighs 0
        self.weigh = torch.cat([self.read, 0 * self.read[:1]])[self.out]  # (N, K, B)

    def table(self, ends):
        """The edges at each node (N, most edges at a node), filled up with E, an edge that isn't there."""
        count = torch.bincount(ends, minlength=self.N)
        order = torch.argsort(ends, stable=True)
        slot = torch.arange(len(ends), device=ends.device) - (count.cumsum(0) - count)[ends[order]]
        table = torch.full((self.N, int(count.max())), len(ends), device=ends.device)
        table[ends[order], slot] = order
        return table

    def over(self, v):
        """Sum of per-edge values (..., E) over each edge's source node: (..., N)."""
        return pad(v, (0, 1))[..., self.out].sum(-1)

    def into(self, v):
        """Sum of per-edge values (..., E) over each edge's destination node: (..., N)."""
        return pad(v, (0, 1))[..., self.come].sum(-1)

    def moments(self, v):
        """(R, C, N) -> (R, B C, N): each channel's B moments over each node's edges."""
        return torch.einsum("rcnk,nkb->rcbn", v[:, :, self.near], self.weigh).flatten(1, 2)

    def softmax(self, score, extra=None):
        """Shares over each node's edges (R, E), and over one extra option per node (R, N) if given."""
        top = pad(score, (0, 1), value=-1e9)[:, self.out].amax(2)
        top = top if extra is None else torch.maximum(top, extra)
        ex = (score - top[:, self.src]).exp()
        more = 0 if extra is None else (extra - top).exp()
        total = self.over(ex) + more
        return ex / total[:, self.src], None if extra is None else more / total

    def coarse(self):
        """Clusters twice the mean node spacing wide (about 4 nodes on a plane, 2 on a line): the coarser graph
        (an edge between clusters wherever one of their nodes links to the other), each node's cluster, and the
        jumps: for each node and each edge of its cluster, the node nearest to where that edge sends it."""
        size = self.pos.amax(0) - self.pos.amin(0)
        side = 2 * ((size + 1).prod() / self.N) ** (1 / max((size > 0).sum().item(), 1))
        cell = torch.floor(self.pos / side).long()
        keys, parent = torch.unique(cell, dim=0, return_inverse=True)
        count = torch.bincount(parent).float()
        centre = self.pos.new_zeros(len(keys), 2).index_add_(0, parent, self.pos) / count[:, None]
        src, dst = torch.unique(torch.stack([parent[self.src], parent[self.dst]]), dim=1)
        up = Graph(centre, src, dst)
        # Jumps: node i, cluster edge e from i's cluster, landing at the node nearest pos_i + rel_e
        edge = torch.arange(len(src), device=self.pos.device)
        pairs = (parent[:, None] == src[None]).nonzero(as_tuple=True)  # (node, cluster edge)
        aim = self.pos[pairs[0]] + up.rel[pairs[1]]
        land = torch.cat([torch.cdist(a, self.pos).argmin(1) for a in aim.split(4096)])  # in parts: less memory
        return up, parent, count, (pairs[0], land, edge[pairs[1]])


def grid(n, device):
    """The n × n grid as a graph: edges to the 3 × 3 neighbors inside the grid."""
    r, c = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    pos = torch.stack([r.flatten(), c.flatten()], 1).float().to(device)
    near = (pos[:, None] - pos[None]).abs().amax(-1) <= 1
    src, dst = near.nonzero(as_tuple=True)
    return Graph(pos, src, dst)


class Level:
    """One level of the medium on graph g: shared maps F and W for G seed groups, and the rules that use and
    teach them. With a parent level, nodes hear it and may go with it."""

    def __init__(self, args, g, parent=None, child=False):
        self.args, self.g, self.G, self.Z = args, g, args.seeds, args.colors
        self.link = self.look = None  # (R,), (R, copies): which runs use the parent, the copies; None: all
        if args.looks:
            gen = torch.Generator(args.device).manual_seed(args.seed + 7 + len(g.pos))
            self.geo = args.sharp * torch.randn(self.G, args.looks, g.score.shape[1], generator=gen, device=args.device)
        self.log = []
        self.linked, self.reads = parent is not None, args.copies  # is the parent computed; how many copies are read
        self.up = parent  # (Level, cluster of each node, cluster sizes, jumps) or None
        S = 2 * self.Z * args.slots  # change channels
        B = self.B = g.score.shape[1]  # terms of the edge basis
        assert args.looks in (0, B)
        H = self.H = 3 + self.Z  # a node's intention: where (dy, dx, stay) and what (colors it turns into)
        M = self.M = args.talk  # message channels
        extra = MODES * args.steer + B * (self.Z + 1) * args.sight
        self.head = B * S + extra  # inputs before the copies'
        extra += H * (parent is not None) + args.mix * child  # the parent's intention; the children's features, pooled
        extra += B * self.Z * (args.copies + 1) + 4 * args.trail
        self.C = B * S + 2 * B + extra + 1 + B * H + B * M
        self.out = B + self.Z ** 2 + (parent is not None)
        gen = torch.Generator(args.device).manual_seed(args.seed + len(g.pos))
        self.F = torch.randn(self.G, self.C, args.mix, generator=gen, device=args.device) / self.C ** 0.5
        self.W = torch.zeros(self.G, self.C + args.mix, self.out, device=args.device)
        self.Fm = torch.randn(self.G, self.C, M, generator=gen, device=args.device) / self.C ** 0.5
        # The constant starts each node at even odds: half its value stays, half keeps its color
        odds = lambda k: torch.log(torch.tensor(max(k - 1.0, 1.0))).item()
        stay = odds(len(g.src) / g.N) * torch.linalg.pinv(g.score, rtol=1e-4) @ g.own  # also for nodes on a line
        one = self.C - B * (H + M) - 1  # the constant input
        self.W[:, one, :B] = stay
        self.W[:, one, B:B + self.Z ** 2:self.Z + 1] = odds(self.Z)

    def shares(self):
        """Where each look looks: (G, looks, N, K), summing to the mean number of edges."""
        g = self.g
        score = pad(torch.einsum("glb,eb->gle", self.geo, g.score), (0, 1), value=-1e9)[:, :, g.out]
        share = score.softmax(3) * len(g.src) / g.N
        if self.args.unmix:  # independent over the graph's edges
            flat = share.flatten(2)
            vals, vecs = torch.linalg.eigh(flat @ flat.transpose(1, 2) / len(g.src))
            share = torch.einsum("gml,glnk->gmnk", vecs @ torch.diag_embed(vals.clamp(min=1e-6) ** -0.5) @ vecs.transpose(1, 2), share)
        return share

    def aim(self, ds, size, blocks):
        """Teach the looks: what the lesson asks of each thing heard, ds (R, C, N), is what each neighbor's share was worth."""
        g, share, worth = self.g, self.shares(), 0
        L, R = self.args.looks, ds.shape[0]
        for lo, v in blocks:
            ask = ds[:, lo:lo + v.shape[1] * L].view(self.G, -1, v.shape[1], L, g.N) / size.view(self.G, -1, 1, 1, g.N)
            near = v[:, :, g.near].view(self.G, -1, v.shape[1], *g.near.shape)
            worth = worth + torch.einsum("grcln,grcnk->glnk", ask, near)
        total = share.sum(3, keepdim=True)
        d = share * (worth - (share * worth).sum(3, keepdim=True) / total)
        phi = torch.cat([g.score, 0 * g.score[:1]])[g.out]
        return self.args.teach * torch.einsum("glnk,nkb->glb", d, phi) / ((1 / size).view(self.G, -1).sum(1)[:, None, None] + 1)

    def hear(self, v):
        """(R, C, N) -> (R, looks C, N): what each node reads of its neighborhood, through each of its looks."""
        g = self.g
        if not self.args.looks or not v.shape[1]:
            return g.moments(v)
        share = self.shares()
        self.log.append(v)
        near = v[:, :, g.near]
        near = near.view(self.G, -1, *near.shape[1:])
        return torch.einsum("grcnk,glnk->grcln", near, share).flatten(0, 1).flatten(1, 2)

    # Batched maps per seed group
    def read(self, s, W):
        """s W per seed group: (R, C, N) x (G, C, D) -> (R, D, N)."""
        R, C, N = s.shape
        flat = s.view(self.G, -1, C, N).transpose(2, 3).reshape(self.G, -1, C)
        return (flat @ W).view(self.G, R // self.G, N, -1).transpose(2, 3).reshape(R, -1, N)

    def live(self, W):
        """The rows of a map (G, C, D) whose inputs are in use: all but those of the copies nobody reads."""
        size = self.B * self.Z
        lo, hi = self.head + self.reads * size, self.head + self.args.copies * size
        return W if lo == hi else torch.cat([W[:, :lo], W[:, hi:]], 1)

    def spread(self, d):
        """The opposite of live: a step (G, C', D) with zeros for the inputs left out."""
        lo, gap = self.head + self.reads * self.B * self.Z, (self.args.copies - self.reads) * self.B * self.Z
        return d if not gap else torch.cat([d[:, :lo], d.new_zeros(self.G, gap, d.shape[2]), d[:, lo:]], 1)

    def write(self, s, d):
        """The delta rule s^T d, normalized by each node's |s|^2 + 1; each input's step divided by its
        activity."""
        N, size = s.shape[-1], s.pow(2).sum(1, keepdim=True) + 1
        a, b, size = (v.view(self.G, -1, v.shape[1], N).transpose(2, 3).reshape(self.G, -1, v.shape[1])
            for v in (s, d, size))
        use = (a.pow(2) / size).sum(1)[:, :, None]
        return self.args.rate * a.transpose(1, 2) @ (b / size) / (use + 1)

    # Memory: (past changes, value, carry, last frame, copies (R, K, Z, N),
    # trail (R, K, 2, N), what was sent, last forecast)
    def start(self, x):
        R = x.shape[0]
        blank = lambda *shape: x.new_zeros(R, *shape, self.g.N)
        past, carry = blank(2 * self.Z * self.args.slots), blank(2 * self.B)
        return past, x, carry, x, blank(self.args.copies, self.Z), blank(self.args.trail, 2), None, x

    def see(self, mem, x):
        past, said, carry, last, copies, trail, sent, _ = mem
        change = torch.cat([relu(x - last), relu(last - x)], 1)
        if self.args.copies:
            source = torch.cat([last[:, None], copies[:, :-1]], 1)
            copies = torch.where(source.amax(2, keepdim=True) > 0, source, copies)
        if self.args.trail and sent:
            trail = self.travel(trail, *self.settle(sent, x))
        return torch.cat([past[:, 2 * self.Z:], change], 1), x, carry, x, copies, trail, None, said

    def settle(self, sent, true):
        """What each node should have sent, now that the truth is known: shares times truth / forecast, made to sum
        to 1 again. Returns the mass on each edge (R, E) and on each jump of the cluster move, or None."""
        g, (x, P, U, Q, Pc) = self.g, sent
        turned = (x[:, :, None] * Q).sum(1)  # (R, Z, N)
        i, land, e = self.up[3] if self.up else (None, None, None)
        for _ in range(SETTLE):
            ratio = (true.nan_to_num(0.0) + 1e-2) / (self.forecast(x, P, U, Q, Pc) + 1e-2)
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

    def travel(self, trail, flow, jumps):
        """Move the trail with the values: the newest entry is the mean move of what arrived at a node, the others
        are the arrivals' own trails, one place older."""
        g, old = self.g, trail[:, :-1]
        total, new, moved = g.into(flow), g.into(flow[:, None] * g.rel.T), g.into(flow[:, None, None] * old[..., g.src])
        if jumps is not None:
            i, land, _ = self.up[3]
            total = total.index_add(1, land, jumps)
            new = new.index_add(2, land, jumps[:, None] * (g.pos[land] - g.pos[i]).T)
            moved = moved.index_add(3, land, jumps[:, None, None] * old[..., i])
        return torch.cat([new[:, None], moved], 1) / (total[:, None, None] + 1e-3)

    def intent(self, P, Q, x):
        """Each node's intention (R, H, N): where (displacement and stay share) and what (the colors its
        value turns into)."""
        g = self.g
        where = torch.stack([g.over(P * g.rel[:, 0]), g.over(P * g.rel[:, 1]), g.over(P * g.own)], 1)
        what = (x[:, :, None] * Q).sum(1) / (x.sum(1, keepdim=True) + 1e-3)
        return torch.cat([where, what], 1)

    def observe(self, mem, mode=None):
        """What each node can see for itself (R, D, N), its changes' moments first, and where anything changed
        around it (R, N)."""
        g, (past, x, _, _, copies, trail, _, said) = self.g, mem
        R, parts = x.shape[0], [self.hear(past)]
        if mode is not None:
            parts.append(torch.nn.functional.one_hot(mode, MODES).float()[:, :, None].expand(-1, -1, g.N))
        if self.args.sight:
            parts.append(self.hear(torch.cat([x, torch.ones_like(x[:, :1])], 1)))
        if self.reads:
            seen = copies[:, :self.reads]
            seen = seen if self.look is None else seen * self.look[:, :self.reads, None, None]
            parts.append(self.hear(seen.flatten(1, 2)))
        if self.args.trail:
            own = trail.flatten(1, 2)  # one history per object: its own and its neighbors' sum say it all
            parts += [own, g.over(own[:, :, g.dst])]
        return torch.cat(parts + [self.hear(said)], 1), g.over(past.amax(1)[:, g.dst]) > 0

    def route(self, mem, mode=None, above=None, below=None):
        """Every round: state, features, shares over edges P (R, E), over the cluster move U (R, N), over
        colors Q (R, Z, Z, N), and messages m (R, M, N). `above`: the parent's intention per node (R, H, N);
        `below`: the children's mean features."""
        g, (_, x, carry, *_) = self.g, mem
        self.log = []
        R, (obs, act) = x.shape[0], self.observe(mem, mode)
        seen, B = self.log, self.B
        spots = [(0, seen[0])] + ([(obs.shape[1] - B * sum(v.shape[1] for v in seen[1:]), seen[1])] if len(seen) > 2 else []) + [(obs.shape[1] - B * self.Z, seen[-1])] if seen else []
        parts = [obs, carry]
        if below is not None:
            parts.append(below)
        if self.up:
            parts.append(x.new_zeros(R, self.H, g.N) if above is None else above)
        base = torch.cat(parts + [torch.ones_like(x[:, :1])], 1)
        heard, m, tape = x.new_zeros(R, self.H, g.N), x.new_zeros(R, self.M, g.N), []
        F, Fm, W = self.live(self.F), self.live(self.Fm), self.live(self.W)
        for _ in range(self.args.rounds + 1):
            s = torch.cat([base, self.hear(heard), self.hear(m)], 1)
            blocks = spots + [(base.shape[1], heard)]
            m = self.read(s, Fm).clamp(0, 1)
            h = relu(self.read(s, F))
            a = self.read(torch.cat([s, h], 1), W)
            score = (a[:, :self.B, g.src] * g.score.T).sum(1)
            with_up = a[:, -1] if self.linked else None
            if self.linked and self.link is not None:
                with_up = with_up.masked_fill(self.link[:, None] == 0, -1e9)
            P, U = g.softmax(score, with_up)
            Q = a[:, self.B:self.B + self.Z ** 2].view(R, self.Z, self.Z, g.N).softmax(2)
            P = torch.where(act[:, g.src], P, g.own)
            U = None if U is None else torch.where(act, U, 0.0)
            Q = torch.where(act[:, None, None], Q, torch.eye(self.Z, device=x.device)[None, :, :, None])
            heard = self.intent(P, Q, x)
            tape.append((s, h, P, U, Q, m, blocks))
        return tape

    def forecast(self, x, P, U, Q, Pc):
        """What arrives (R, Z, N): values turn by Q, then move along edges by P, or with the cluster by U."""
        g, turned = self.g, (x[:, :, None] * Q).sum(1)  # (R, Z, N)
        out = g.into(turned[:, :, g.src] * P[:, None])
        if U is not None:
            i, land, e = self.up[3]
            out = out.index_add(2, land, turned[:, :, i] * (U[:, i] * Pc[:, e])[:, None])
        return out

    def step(self, mem, mode=None, below=None):
        """Move and turn every value; with a parent level, it decides first, after reading this level's
        features from a first pass. Returns the forecast (R, Z, N), the new memory, and the tape for learning."""
        g, (past, x, _, last, copies, trail, _, said) = self.g, mem[0] if self.up else mem
        above = Pc = top = ptape = None
        if self.linked:
            level, parent, count, _ = self.up
            blank = x.new_zeros(x.shape[0], self.H, g.N)
            h = self.route(mem[0], mode, blank, below)[-1][1]
            feed = h.new_zeros(*h.shape[:2], level.g.N).index_add_(2, parent, h) / count
            _, top, ptape = level.step(mem[1], mode, feed)
            Pc = ptape[0][-1][2]
            above = level.intent(Pc, ptape[0][-1][4], ptape[1])[:, :, parent]
            above = above if self.link is None else above * self.link[:, None, None]
        tape = self.route(mem[0] if self.up else mem, mode, above, below)
        _, _, P, U, Q, *_ = tape[-1]
        out = self.forecast(x, P, U, Q, Pc)
        # Carry: the moments of the sender's intention and of the arrival direction, mass-weighted
        flow = (x[:, :, None] * Q).sum((1, 2))[:, g.src] * P
        shape = g.over(P[:, None] * g.score.T[None])[:, :, g.src]
        carry = torch.cat([g.into(flow[:, None] * shape), g.into(flow[:, None] * g.score.T[None])], 1)
        carry = carry / (out.sum(1, keepdim=True) + 1e-3)
        own = (past, out, carry, last, copies, trail, (x, P, U, Q, Pc), said)
        tape = (tape, x, Pc, ptape)
        return out, ((own, top) if self.up else own), tape

    def learn(self, tape, true):
        """Teach every round with the next frame (R, Z, N); the parent level with its clusters' mean."""
        rounds, x, Pc, ptape = tape
        g, dW, dF, dM, M = self.g, 0, 0, 0, self.M
        if ptape:
            level, parent, count, (i, land, e) = self.up
            level.learn(ptape, pool(true, parent, count))
        for r, (s, h, P, U, Q, _, blocks) in enumerate(rounds):
            ratio = true / (self.forecast(x, P, U, Q, Pc) + 1e-2)  # (R, Z, N): > 1, more should have come
            ratio = ratio.nan_to_num(1.0)  # truth not observed here: nothing to learn
            turned = (x[:, :, None] * Q)  # (R, Z from, Z to, N)
            # The worth of each edge, of the cluster move, and of each turn, to the value that takes it
            t_src = turned.sum(1)[:, :, g.src]  # (R, Z to, E)
            move = (t_src * ratio[:, :, g.dst]).sum(1)  # (R, E)
            mean, land_ratio = g.over(P * move), 0
            if U is not None:
                jump = (turned.sum(1)[:, :, i] * ratio[:, :, land] * Pc[:, e][:, None]).sum(1)
                gu = torch.zeros_like(U).index_add_(1, i, jump)
                mean = mean + U * gu
                carried = ratio[:, :, land] * (U[:, i] * Pc[:, e])[:, None]
                land_ratio = torch.zeros_like(ratio).index_add_(2, i, carried)
            reach = g.over(P[:, None] * ratio[:, :, g.dst]) + land_ratio  # (R, Z to, N)
            gq = x[:, :, None] * reach[:, None]  # (R, Z from, Z to, N)
            dq = Q * (gq - (Q * gq).sum(2, keepdim=True))
            d = P * (move - mean[:, g.src])
            parts = [g.over(d[:, None] * g.score.T[None]), dq.flatten(1, 2)]  # (R, B, N), (R, Z Z, N)
            if self.up:  # nothing to learn about the cluster move while it is off
                parts.append(torch.zeros_like(x[:, :1]) if U is None else (U * (gu - mean))[:, None])
            da = torch.cat(parts, 1)
            back = (h > 0) * self.read(da, self.W[:, self.C:self.C + h.shape[1]].transpose(1, 2))
            dW = dW + self.write(torch.cat([s, h], 1), da)
            dF = dF + self.write(s, back)
            if self.args.looks and self.args.teach:
                C, live = s.shape[1], self.live(self.W)
                ds = self.read(da, live[:, :C].transpose(1, 2)) + self.read(back, self.live(self.F).transpose(1, 2))
                self.geo += self.aim(ds, s.pow(2).sum(1) + 1, blocks) / len(rounds)
            if M and r:  # the listeners tell last round's speakers what they should have said
                lo = self.C - self.B * M
                ask = self.read(da, self.W[:, lo:self.C].transpose(1, 2))
                ask = (ask + self.read(back, self.F[:, lo:].transpose(1, 2))).view(-1, M, self.B, g.N)
                worth = g.into((ask[:, :, :, g.src] * g.read.T[None, None]).sum(2))  # (R, M, N)
                s0, m0 = rounds[r - 1][0], rounds[r - 1][5]
                dM = dM + self.write(s0, ((m0 > 0) & (m0 < 1)) * worth)
        self.W += self.spread(dW) / len(rounds)
        self.F += self.spread(dF) / len(rounds)
        if M:
            self.Fm += self.spread(dM) / len(rounds)


def pool(v, parent, count):
    """Mean of node values per cluster (R, Z, N) -> (R, Z, clusters), over the members where it is known
    (NaN: unknown)."""
    known = (~v.isnan()).float()
    total = v.new_zeros(*v.shape[:-1], len(count)).index_add_(2, parent, v.nan_to_num(0.0))
    seen = v.new_zeros(*v.shape[:-1], len(count)).index_add_(2, parent, known)
    return torch.where(seen > 0, total / seen.clamp(min=1), torch.nan)


class Trial:
    """How many parts of one kind to use, out of `most`. The next ones are on trial: each step they work in a random
    half of the runs. They stay if, twice in a row, the runs with them erred less by two standard errors over the
    second half of `span` steps. If not, twice as many are tried; when all have been, one again, twice as long."""

    def __init__(self, most, span, seed, device):
        self.most, self.span, self.kept, self.on = most, span, 0, None
        self.gen = torch.Generator(device).manual_seed(seed)
        self.begin(1, span)

    def begin(self, extra, now, paid=False):
        self.extra, self.now, self.paid, self.t, self.errs = min(extra, self.most - self.kept), now, paid, 0, ([], [])

    def draw(self, R):
        """Which runs use which parts (R, most)."""
        self.on = torch.rand(R, generator=self.gen, device=self.gen.device) < 0.5
        rank = torch.arange(self.most, device=self.gen.device)
        return ((rank < self.kept) | (self.on[:, None] & (rank < self.kept + self.extra))).float()

    def used(self):
        """How many parts have to be computed: those kept and, while training, those on trial."""
        return self.kept + (0 if self.on is None else self.extra)

    def fixed(self):
        """The kept parts only, for every run: (1, most)."""
        self.on = None
        return (torch.arange(self.most, device=self.gen.device) < self.kept).float()[None]

    def judge(self, err):
        """err (R,): this step's error per run, NaN where nothing was asked."""
        self.t += 1
        if self.t > self.now // 2:
            for k, on in enumerate((self.on, ~self.on)):
                self.errs[k].append(err[on & ~err.isnan()])
        if self.t < self.now or not self.extra:
            return
        a, b = (torch.cat(e) for e in self.errs)
        less, noise = (b.mean() - a.mean()).item(), (a.var() / len(a) + b.var() / len(b)).sqrt().item()
        if less > 2 * noise and not self.paid:
            self.begin(self.extra, self.now, True)
        elif less > 2 * noise:
            self.kept += self.extra
            self.begin(1, self.span)
        elif self.kept + self.extra < self.most:
            self.begin(2 * self.extra, self.now)
        else:
            self.begin(1, 2 * self.now)


class Medium:
    """The levels of the medium on graph g, finest first, as the scenes' train and test use them:
    frames are (R, Z, n, n) on a grid or (R, Z, N) on any graph."""

    def __init__(self, args, g):
        self.n, graphs, links = None, [g], []
        for _ in range(args.levels - 1):
            if graphs[-1].N <= 9:  # one neighborhood: nothing left to group
                break
            up, *link = graphs[-1].coarse()
            graphs.append(up)
            links.append(link)
        self.top = Level(args, graphs[-1], child=len(links) > 0)
        for k in range(len(links) - 1, -1, -1):
            self.top = Level(args, graphs[k], (self.top, *links[k]), child=k > 0)
        most = dict(levels=len(links), copies=args.copies) if args.grow else {}
        self.grow = {k: Trial(n, args.span, args.seed + i, args.device) for i, (k, n) in enumerate(most.items()) if n}

    def grown(self):
        """Parts in use beyond one level without copies, by kind."""
        return {kind: trial.kept for kind, trial in self.grow.items()}

    def judge(self, tape, true):
        """Every kind's trial hears each run's error."""
        x, Pc, (_, _, P, U, Q, *_) = tape[1], tape[2], tape[0][-1]
        known = ~true.isnan()
        err = ((self.top.forecast(x, P, U, Q, Pc) - true.nan_to_num(0.0)).abs() * known).sum((1, 2))
        err = torch.where(known.flatten(1).any(1), err, torch.nan)
        for trial in self.grow.values():
            if trial.on is not None:  # the first step after a start has nothing on trial
                trial.judge(err)

    def use(self, R=None):
        """Set the parts in use: the kept ones and, given a number of runs R, the ones on trial. The others are not
        computed; a level that was off starts its memory anew."""
        for kind, trial in self.grow.items():
            mask = trial.draw(R) if R else trial.fixed()
            level, k = self.top, 0
            while level:
                if kind == "copies":
                    level.look, level.reads = mask, trial.used()
                elif level.up:
                    level.link, level.linked = mask[:, k], k < trial.used()
                level, k = level.up and level.up[0], k + 1

    def flat(self, x):
        if x.dim() == 4:
            self.n = x.shape[-1]
            return x.flatten(2)
        return x

    def start(self, x):
        x = self.flat(x)
        self.use()
        return self._start(self.top, x)

    def _start(self, level, x):
        own = level.start(x)
        if not level.up:
            return own
        up, parent, count, _ = level.up
        return own, self._start(up, pool(x, parent, count)) if level.linked else None

    def see(self, mem, x):
        return self._see(self.top, mem, self.flat(x))

    def _see(self, level, mem, x):
        if not level.up:
            return level.see(mem, x)
        up, parent, count, _ = level.up
        if not level.linked:
            return level.see(mem[0], x), None
        x, above = level.see(mem[0], x), pool(x, parent, count)
        return x, self._see(up, mem[1], above) if mem[1] else self._start(up, above)

    def step(self, mem, mode=None):
        out, mem, tape = self.top.step(mem, mode)
        return (out.view(*out.shape[:2], self.n, self.n) if self.n else out), mem, tape

    def learn(self, tape, value, true):
        self.top.learn(tape, self.flat(true))
        if self.grow:
            self.judge(tape, self.flat(true))
            self.use(len(true))


def train(net, args, world=None):
    """One pass over a stream of scenes, each frame used once."""
    world = world or Scene(args.seeds * args.worlds, args, args.seed)
    x = world.frame()
    mem = net.start(x)
    for _ in range(args.steps):
        mem = net.see(mem, x)
        _, mem, tape = net.step(mem, world.mode)
        world.step()
        x = world.frame()
        net.learn(tape, None, x)


def spec(net, args):
    """The first seed group's model as plain data, for the dashboard. Numbers are half precision, base64."""
    pack = lambda a: base64.b64encode(a.half().cpu().numpy().tobytes()).decode()
    levels, level = [], net.top
    while level:
        levels.append(dict(C=level.C, out=level.out, F=pack(level.F[0]), W=pack(level.W[0])))
        level = level.up and level.up[0]
    keys = ("slots", "copies", "mix", "rounds", "colors", "sight", "steps")
    return dict({k: getattr(args, k) for k in keys}, levels=levels)


def parser():
    """The command line: the model, then the scenes it is tried on."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--levels", type=int, default=9, help="most levels of nodes, finest first")
    p.add_argument("--talk", type=int, default=0, help="message channels a node says each round")
    p.add_argument("--slots", type=int, default=4, help="steps of change in memory")
    p.add_argument("--copies", type=int, default=6, help="chained copies of its value a node keeps")
    p.add_argument("--trail", type=int, default=0, help="last moves a value takes along (0: none)")
    p.add_argument("--looks", type=int, default=0)
    p.add_argument("--unmix", type=int, default=0)
    p.add_argument("--teach", type=float, default=0.0)
    p.add_argument("--sharp", type=float, default=1.0)
    p.add_argument("--grow", type=int, default=1, help="use levels and copies only where they pay (0: use all)")
    p.add_argument("--span", type=int, default=50, help="steps of a first trial")
    p.add_argument("--mix", type=int, default=64, help="features per node")
    p.add_argument("--rounds", type=int, default=2, help="times the nodes hear each other before moving")
    p.add_argument("--rate", type=float, default=2.0, help="step size")
    p.add_argument("--sight", type=int, default=0, help="the frame and the graph's edge join the state (0 / 1)")
    p.add_argument("--objects", type=int, default=2)
    p.add_argument("--sides", type=int, nargs=2, default=[2, 5], help="smallest and largest object side")
    p.add_argument("--fill", type=float, default=0.9, help="share of an object's box that is filled")
    p.add_argument("--skin", type=float, default=0.5, help="pattern strength on objects")
    p.add_argument("--speed", type=float, nargs=2, default=[1.0, 1.0], help="pixels a step, slowest and fastest")
    p.add_argument("--blocks", type=int, default=2, help="fixed obstacles")
    p.add_argument("--texture", type=float, default=0.3, help="background pattern strength")
    p.add_argument("--scroll", type=int, default=0, help="the background moves right 1 px a step (0 / 1)")
    p.add_argument("--steer", type=int, default=0, help="a control signal steers the first object (0 / 1)")
    p.add_argument("--colors", type=int, default=1, help="channels of a frame")
    p.add_argument("--switch", choices=["none", "hit", "always"], default="none",
        help="when an object takes the next color")
    p.add_argument("--size", type=int, default=20)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--test", type=int, default=100)
    p.add_argument("--export", default="", help="save the model for the dashboard: site/assets/flow/<name>.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


@torch.no_grad()
def main():
    args = parser().parse_args()
    start = time.time()
    net = Medium(args, grid(args.size, args.device))
    train(net, args)
    out = test(net, args).mean(1)
    row = {f"k{k}": round(out[k - 1].item(), 3) for k in (1, 4, 8)}
    row.update(dict(switch=round(out[-1].item(), 3)) if args.switch != "none" else {})
    if args.export:
        path = ROOT / "site" / "assets" / "flow" / f"{args.export}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(spec(net, args)))
    print(json.dumps(dict(domain="scenes", kind="flow", **row, grown=net.grown(),
        seconds=round(time.time() - start))), flush=True)


if __name__ == "__main__":
    main()
