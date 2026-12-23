"""Flow medium: the space-time medium on any graph whose nodes have positions, with optional coarser levels.

Every node holds a value per color. Each step it reads its neighborhood through moments over its edges (sum,
centre and spread of each signal), hears its neighbors' intentions the same way (where they send and what their
value turns into), and carries the moments of what brought its value here. Two maps shared by all nodes of a level (F: features, W: scores) give
coefficients on each edge's geometry (self, dy, dx, dy², dx², dy dx; whitened over the graph's edges); a softmax
over the node's edges gives its shares. Shares over colors say what a value turns into. Nodes repeat this
--rounds times, hearing each other's new intentions, then every value moves and turns. A node that sees no
change around it keeps its value: it neither decides nor learns.
Levels: nodes are grouped into clusters (about 4 nodes each) that form a coarser graph; it runs the
same model on the clusters' mean value and its children's mean features and codes, and learns from their next mean
value. A fine node hears its cluster's intention and has one more move, "go with my cluster": that share
travels by the cluster's shares, to the node nearest to where its cluster sends it.
Codes (--depth L): layers of competitive features under the decisions. Layer 1 matches what a node observes
against its prototypes (the nearest wins); layer k matches the moments of its neighbors' layer k-1 codes,
so codes compose over space. Each prototype is the running mean of the inputs it won: local, unsupervised.
Prototypes grow on demand: each step a random active input becomes a new one, until --protos are in use.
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
from torch.nn.functional import relu

from grid import ROOT
from scenes import MODES, Scene, test


torch.set_flush_denormal(True)  # vanishing numbers make CPU steps many times slower


def whiten(phi):
    """phi (E, k) made orthonormal over the graph's edges: phi G^-1/2 with G = phi^T phi / E."""
    vals, vecs = torch.linalg.eigh(phi.T @ phi / phi.shape[0])
    return phi @ vecs @ torch.diag(vals.clamp(min=1e-6) ** -0.5) @ vecs.T


class Graph:
    """Nodes with positions pos (N, 2) and directed edges src -> dst (self loops included), their offsets, and the
    edge bases: for reading moments (a constant first) and for scores (the self edge first). Optional static
    node signals attr (D, N), read like every other signal."""

    def __init__(self, pos, src, dst, attr=None):
        self.pos, self.src, self.dst, self.N, self.attr = pos, src, dst, pos.shape[0], attr
        self.rel = pos[dst] - pos[src]
        self.own = (src == dst).float()
        dy, dx = self.rel.unbind(1)
        shape = [dy, dx, dy * dy, dx * dx, dy * dx]
        self.read = whiten(torch.stack([torch.ones_like(dy)] + shape, 1))
        self.score = whiten(torch.stack([self.own] + shape, 1))
        self.dense = None  # graphs up to 4096 nodes read moments with one matmul: (B N, N)
        if self.N <= 4096:
            B = self.read.shape[1]
            self.dense = pos.new_zeros(B, self.N, self.N)
            for k in range(B):
                self.dense[k].index_put_((src, dst), self.read[:, k], accumulate=True)
            self.dense = self.dense.view(B * self.N, self.N)

    def over(self, v):
        """Sum of per-edge values (..., E) over each edge's source node: (..., N)."""
        return v.new_zeros(*v.shape[:-1], self.N).index_add_(v.dim() - 1, self.src, v)

    def into(self, v):
        """Sum of per-edge values (..., E) over each edge's destination node: (..., N)."""
        return v.new_zeros(*v.shape[:-1], self.N).index_add_(v.dim() - 1, self.dst, v)

    def moments(self, v):
        """(R, C, N) -> (R, B C, N): each channel's B moments over each node's edges."""
        R, C, _ = v.shape
        if self.dense is not None:
            return (v.reshape(R * C, self.N) @ self.dense.T).view(R, C * self.read.shape[1], self.N)
        out = self.over((v[:, :, self.dst, None] * self.read).transpose(2, 3))
        return out.reshape(R, C * self.read.shape[1], self.N)

    def softmax(self, score, extra=None):
        """Shares over each node's edges (R, E), and over one extra option per node (R, N) if given."""
        top = score.new_full((score.shape[0], self.N), -1e9)
        top = top.scatter_reduce(1, self.src.expand_as(score), score, "amax")
        top = top if extra is None else torch.maximum(top, extra)
        ex = (score - top[:, self.src]).exp()
        more = 0 if extra is None else (extra - top).exp()
        total = self.over(ex) + more
        return ex / total[:, self.src], None if extra is None else more / total

    def coarse(self):
        """Clusters of about 4 nodes (squares of twice the mean node spacing): the coarser graph (an edge
        between clusters wherever one of their nodes links to the other), each node's cluster, and the jumps:
        for each node and each edge of its cluster, the node nearest to where that edge sends it."""
        side = 2 * ((self.pos.amax(0) - self.pos.amin(0) + 1).prod() / self.N) ** 0.5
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
        land = torch.cdist(aim, self.pos).argmin(1)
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
        self.up = parent  # (Level, cluster of each node, cluster sizes, jumps) or None
        S = 2 * self.Z * args.slots  # change channels
        B = self.B = g.score.shape[1]  # terms of the edge basis
        H = self.H = 3 + self.Z  # a node's intention: where (dy, dx, stay) and what (colors it turns into)
        M = self.M = args.talk  # message channels
        extra = MODES * args.steer + B * (self.Z + 1) * args.sight + H * (parent is not None)
        extra += (args.mix + args.depth * args.protos) * child  # the children's features and codes, pooled
        extra += 0 if g.attr is None else B * len(g.attr)
        self.C = B * S + 2 * B + extra + 1 + B * H + B * M
        self.out = B + self.Z ** 2 + (parent is not None)
        L, P = args.depth, args.protos
        self.K = L * P  # code features the decisions read
        self.protos, self.wins, self.usual, self.seen = [None] * L, [None] * L, [None] * L, [None] * L
        self.alive = [None] * L  # prototypes in use per seed group
        gen = torch.Generator(args.device).manual_seed(args.seed + len(g.pos))
        self.F = torch.randn(self.G, self.C, args.mix, generator=gen, device=args.device) / self.C ** 0.5
        self.W = torch.zeros(self.G, self.C + args.mix + self.K, self.out, device=args.device)
        self.Fm = torch.randn(self.G, self.C, M, generator=gen, device=args.device) / self.C ** 0.5
        # The constant starts each node at even odds: half its value stays, half keeps its color
        odds = lambda k: torch.log(torch.tensor(max(k - 1.0, 1.0))).item()
        stay = torch.linalg.lstsq(g.score, odds(len(g.src) / g.N) * g.own[:, None]).solution[:, 0]
        one = self.C - B * (H + M) - 1  # the constant input
        self.W[:, one, :B] = stay
        self.W[:, one, B:B + self.Z ** 2:self.Z + 1] = odds(self.Z)

    # Batched maps per seed group
    def read(self, s, W):
        """s W per seed group: (R, C, N) x (G, C, D) -> (R, D, N)."""
        R, C, N = s.shape
        flat = s.view(self.G, -1, C, N).transpose(2, 3).reshape(self.G, -1, C)
        return (flat @ W).view(self.G, R // self.G, N, -1).transpose(2, 3).reshape(R, -1, N)

    def write(self, s, d):
        """The delta rule s^T d, normalized by each node's |s|^2 + 1; each input's step divided by its
        activity."""
        N, size = s.shape[-1], s.pow(2).sum(1, keepdim=True) + 1
        a, b, size = (v.view(self.G, -1, v.shape[1], N).transpose(2, 3).reshape(self.G, -1, v.shape[1])
            for v in (s, d, size))
        use = (a.pow(2) / size).sum(1)[:, :, None]
        return self.args.rate * a.transpose(1, 2) @ (b / size) / (use + 1)

    # Memory: (past changes, value, carry, last frame)
    def start(self, x):
        R = x.shape[0]
        zero = x.new_zeros(R, 2 * self.Z * self.args.slots, self.g.N)
        return zero, x, x.new_zeros(R, 2 * self.B, self.g.N), x

    def see(self, mem, x):
        past, _, carry, last = mem
        change = torch.cat([relu(x - last), relu(last - x)], 1)
        return torch.cat([past[:, 2 * self.Z:], change], 1), x, carry, x

    def intent(self, P, Q, x):
        """Each node's intention (R, H, N): where (displacement and stay share) and what (the colors its
        value turns into)."""
        g = self.g
        where = torch.stack([g.over(P * g.rel[:, 0]), g.over(P * g.rel[:, 1]), g.over(P * g.own)], 1)
        what = (x[:, :, None] * Q).sum(1) / (x.sum(1, keepdim=True) + 1e-3)
        return torch.cat([where, what], 1)

    def code(self, obs, act):
        """Each layer's one-hot code (R, P, N), from its input centered on the usual input and normalized:
        layer 1 reads what a node observes, layer k the moments of its neighbors' layer k-1 codes. Quiet
        nodes have no code."""
        layers, inp = [], obs
        for k in range(self.args.depth):
            if self.protos[k] is None and act.any():
                self.start_codes(k, inp, act)
            if self.protos[k] is None:  # nothing has changed yet: no codes
                zero = inp.new_zeros(inp.shape[0], self.args.protos, inp.shape[2])
                layers.append((inp, inp, zero, act))
                inp = self.g.moments(zero)
                continue
            a = inp - self.usual[k].repeat_interleave(inp.shape[0] // self.G, 0)[:, :, None]
            a = a / (a.norm(dim=1, keepdim=True) + 1e-6)
            unit = self.protos[k] / (self.protos[k].norm(dim=2, keepdim=True) + 1e-6)
            match = self.read(a, unit.transpose(1, 2))  # (R, P, N)
            dead = torch.arange(self.args.protos, device=a.device)[None] >= self.alive[k][:, None]  # (G, P)
            match = match.masked_fill(dead.repeat_interleave(a.shape[0] // self.G, 0)[:, :, None], -2.0)
            y = torch.nn.functional.one_hot(match.argmax(1), self.args.protos).transpose(1, 2).float() * act[:, None]
            layers.append((inp, a, y, act))
            inp = self.g.moments(y)
        return layers

    def flat(self, v):
        """(R, D, N) -> (G, runs x nodes, D): every node of a seed group as one row."""
        return v.view(self.G, -1, v.shape[1], v.shape[2]).transpose(2, 3).reshape(self.G, -1, v.shape[1])

    def start_codes(self, k, inp, act):
        """The usual input starts as the mean over active nodes; the first prototype is a random
        active node's centered input."""
        X, live = self.flat(inp), self.flat(act[:, None].float())
        self.seen[k] = live.sum(1)
        self.usual[k] = (X * live).sum(1) / self.seen[k].clamp(min=1)
        A = X - self.usual[k][:, None]
        A = A / (A.norm(dim=2, keepdim=True) + 1e-6)
        shape = (self.G, self.args.protos)
        self.protos[k] = A.new_zeros(*shape, A.shape[2])
        self.protos[k][:, 0] = self.draw(A, live)
        self.wins[k] = torch.ones(shape, device=inp.device)
        self.alive[k] = torch.ones(self.G, dtype=torch.long, device=inp.device)

    def draw(self, A, live):
        """One random active row per seed group: (G, rows, D), (G, rows, 1) -> (G, D)."""
        pick = torch.multinomial(live[:, :, 0] + 1e-9, 1)[:, 0]
        return A[torch.arange(self.G, device=A.device), pick]

    def learn_codes(self, layers):
        """Each prototype moves to the running mean of the (centered) inputs it won; the usual input to the
        running mean over active nodes. One random active input joins as a new prototype while there is
        room."""
        for k, (inp, a, y, act) in enumerate(layers):
            if self.protos[k] is None:
                continue
            live = self.flat(act[:, None].float())
            self.seen[k] += live.sum(1)
            self.usual[k] += ((self.flat(inp) - self.usual[k][:, None]) * live).sum(1) / self.seen[k].clamp(min=1)
            A, Y = self.flat(a), self.flat(y)
            won = Y.sum(1)  # (G, P)
            self.wins[k] += won
            self.protos[k] += (Y.transpose(1, 2) @ A - won[:, :, None] * self.protos[k]) / self.wins[k][:, :, None]
            room = (self.alive[k] < self.args.protos) & (live.sum((1, 2)) > 0)
            g = torch.arange(self.G, device=A.device)[room]
            self.protos[k][g, self.alive[k][room]] = self.draw(A, live)[room]
            self.alive[k] += room.long()

    def route(self, mem, mode=None, above=None, below=None, codes=None):
        """Every round: state, features, shares over edges P (R, E), over the cluster move U (R, N), over
        colors Q (R, Z, Z, N), and messages m (R, M, N). `above`: the parent's intention per node (R, H, N);
        `below`: the children's mean features."""
        g, (past, x, carry, _) = self.g, mem
        R = x.shape[0]
        mp = g.moments(past)
        parts = [mp, carry]
        act = g.over(past.amax(1)[:, g.dst]) > 0  # any change around the node (R, N)
        if mode is not None:
            parts.append(torch.nn.functional.one_hot(mode, MODES).float()[:, :, None].expand(-1, -1, g.N))
        if self.args.sight:
            parts.append(g.moments(torch.cat([x, torch.ones_like(x[:, :1])], 1)))
        if g.attr is not None:
            parts.append(g.moments(g.attr[None]).expand(R, -1, -1))
        obs = torch.cat([mp] + parts[2:], 1)  # what the node observes
        codes = self.code(obs, act) if codes is None else codes
        Y = torch.cat([c[2] for c in codes], 1) if codes else obs[:, :0]
        if below is not None:
            parts.append(below)
        if above is not None:
            parts.append(above)
        base = torch.cat(parts + [torch.ones_like(x[:, :1])], 1)
        heard, m, tape = x.new_zeros(R, self.H, g.N), x.new_zeros(R, self.M, g.N), []
        for _ in range(self.args.rounds + 1):
            s = torch.cat([base, g.moments(heard), g.moments(m)], 1)
            m = self.read(s, self.Fm).clamp(0, 1)
            h = relu(self.read(s, self.F))
            a = self.read(torch.cat([s, h, Y], 1), self.W)
            score = (a[:, :self.B, g.src] * g.score.T).sum(1)
            P, U = g.softmax(score, a[:, -1] if self.up else None)
            Q = a[:, self.B:self.B + self.Z ** 2].view(R, self.Z, self.Z, g.N).softmax(2)
            P = torch.where(act[:, g.src], P, g.own)
            U = None if U is None else torch.where(act, U, 0.0)
            Q = torch.where(act[:, None, None], Q, torch.eye(self.Z, device=x.device)[None, :, :, None])
            heard = self.intent(P, Q, x)
            tape.append((s, h, P, U, Q, m, Y))
        return tape, codes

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
        g, (past, x, _, last) = self.g, mem[0] if self.up else mem
        above = Pc = top = codes = None
        if self.up:
            level, parent, count, _ = self.up
            blank = x.new_zeros(x.shape[0], self.H, g.N)
            first, codes = self.route(mem[0], mode, blank, below)
            first = first[-1]
            h = torch.cat([first[1], first[6]], 1)
            feed = h.new_zeros(*h.shape[:2], level.g.N).index_add_(2, parent, h) / count
            _, top, ptape = level.step(mem[1], mode, feed)
            Pc = ptape[0][-1][2]
            above = level.intent(Pc, ptape[0][-1][4], ptape[1])[:, :, parent]
        tape, codes = self.route(mem[0] if self.up else mem, mode, above, below, codes)
        _, _, P, U, Q, _, _ = tape[-1]
        out = self.forecast(x, P, U, Q, Pc)
        # Carry: the moments of the sender's intention and of the arrival direction, mass-weighted
        flow = (x[:, :, None] * Q).sum((1, 2))[:, g.src] * P
        shape = g.over(P[:, None] * g.score.T[None])[:, :, g.src]
        carry = torch.cat([g.into(flow[:, None] * shape), g.into(flow[:, None] * g.score.T[None])], 1)
        carry = carry / (out.sum(1, keepdim=True) + 1e-3)
        own = (past, out, carry, last)
        tape = (tape, x, Pc, ptape if self.up else None, codes)
        return out, ((own, top) if self.up else own), tape

    def learn(self, tape, true):
        """Teach every round with the next frame (R, Z, N); the parent level with its clusters' mean."""
        rounds, x, Pc, ptape, codes = tape
        self.learn_codes(codes)
        g, dW, dF, dM, M = self.g, 0, 0, 0, self.M
        if self.up:
            level, parent, count, (i, land, e) = self.up
            level.learn(ptape, pool(true, parent, count))
        for r, (s, h, P, U, Q, _, Y) in enumerate(rounds):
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
            da = torch.cat(parts + ([(U * (gu - mean))[:, None]] if U is not None else []), 1)
            back = (h > 0) * self.read(da, self.W[:, self.C:self.C + h.shape[1]].transpose(1, 2))
            dW = dW + self.write(torch.cat([s, h, Y], 1), da)
            dF = dF + self.write(s, back)
            if M and r:  # the listeners tell last round's speakers what they should have said
                lo = self.C - self.B * M
                ask = self.read(da, self.W[:, lo:self.C].transpose(1, 2))
                ask = (ask + self.read(back, self.F[:, lo:].transpose(1, 2))).view(-1, M, self.B, g.N)
                worth = g.into((ask[:, :, :, g.src] * g.read.T[None, None]).sum(2))  # (R, M, N)
                s0, m0 = rounds[r - 1][0], rounds[r - 1][5]
                dM = dM + self.write(s0, ((m0 > 0) & (m0 < 1)) * worth)
        self.W += dW / len(rounds)
        self.F += dF / len(rounds)
        self.Fm += dM / len(rounds)


def pool(v, parent, count):
    """Mean of node values per cluster (R, Z, N) -> (R, Z, clusters), over the members where it is known
    (NaN: unknown)."""
    known = (~v.isnan()).float()
    total = v.new_zeros(*v.shape[:-1], len(count)).index_add_(2, parent, v.nan_to_num(0.0))
    seen = v.new_zeros(*v.shape[:-1], len(count)).index_add_(2, parent, known)
    return torch.where(seen > 0, total / seen.clamp(min=1), torch.nan)


class Medium:
    """The levels of the medium on graph g, finest first, as the scenes' train and test use them:
    frames are (R, Z, n, n) on a grid or (R, Z, N) on any graph."""

    def __init__(self, args, g):
        self.n, graphs, links = None, [g], []
        for _ in range(args.levels - 1):
            up, *link = graphs[-1].coarse()
            graphs.append(up)
            links.append(link)
        self.top = Level(args, graphs[-1], child=len(links) > 0)
        for k in range(len(links) - 1, -1, -1):
            self.top = Level(args, graphs[k], (self.top, *links[k]), child=k > 0)

    def flat(self, x):
        if x.dim() == 4:
            self.n = x.shape[-1]
            return x.flatten(2)
        return x

    def start(self, x):
        x = self.flat(x)
        return self._start(self.top, x)

    def _start(self, level, x):
        own = level.start(x)
        if not level.up:
            return own
        up, parent, count, _ = level.up
        return own, self._start(up, pool(x, parent, count))

    def see(self, mem, x):
        return self._see(self.top, mem, self.flat(x))

    def _see(self, level, mem, x):
        if not level.up:
            return level.see(mem, x)
        up, parent, count, _ = level.up
        return level.see(mem[0], x), self._see(up, mem[1], pool(x, parent, count))

    def step(self, mem, mode=None):
        out, mem, tape = self.top.step(mem, mode)
        return (out.view(*out.shape[:2], self.n, self.n) if self.n else out), mem, tape

    def learn(self, tape, value, true):
        self.top.learn(tape, self.flat(true))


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
    """The first seed group's model as plain data, for the dashboard. Numbers are half precision, base64. Of
    the codes only what picks the winner: unit prototypes, and their match with the usual input."""
    pack = lambda a: base64.b64encode(a.half().cpu().numpy().tobytes()).decode()
    levels, level = [], net.top
    while level:
        codes = []
        for k in range(args.depth):
            unit = level.protos[k][0, :level.alive[k][0]]
            unit = unit / (unit.norm(dim=1, keepdim=True) + 1e-6)
            codes.append(dict(count=len(unit), unit=pack(unit), bias=pack(unit @ level.usual[k][0])))
        levels.append(dict(C=level.C, out=level.out, F=pack(level.F[0]), W=pack(level.W[0]), codes=codes))
        level = level.up and level.up[0]
    keys = ("slots", "mix", "rounds", "colors", "sight", "depth", "protos", "steps")
    return dict({k: getattr(args, k) for k in keys}, levels=levels)


def parser():
    """The command line: the model, then the scenes it is tried on."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--levels", type=int, default=2, help="levels of nodes, finest first")
    p.add_argument("--depth", type=int, default=3, help="layers of competitive codes")
    p.add_argument("--protos", type=int, default=128, help="most prototypes a code layer keeps")
    p.add_argument("--talk", type=int, default=0, help="message channels a node says each round")
    p.add_argument("--slots", type=int, default=4, help="steps of change in memory")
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
    print(json.dumps(dict(domain="scenes", kind="flow", **row, seconds=round(time.time() - start))), flush=True)


if __name__ == "__main__":
    main()
