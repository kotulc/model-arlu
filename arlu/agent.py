"""Agent: a world model, a value, and a planner built from estimator layers, for any frames.

Frames are (C, H, W) channels of pixels (a ring: H 1), flattened; actions are A discrete
choices; `wrap` says whether the frame wraps at its edges (a ring or torus) or has borders
(reads past them see 0). Interface: `action = agent.step(frame, reward)`, the reward being
the one received on arriving at this frame. Everything learns online. The agent's state is
the frame and the `hist` frames before it, stacked as channels (motion is visible).

Parts (each a bank of `pools` candidate pools with varied traits, see Selection):
- world model: pools per action; a cell per pixel reads the (2 radius + 1)² patch at its
  position in its own channel, then in the others, in the frame and each earlier one; one
  weight set per channel. Only the acting action's pools learn (the action is their control
  signal), and after `warm` learning steps each only on frames familiar to it (at most
  `limit` of its active cells surprised; active: a patch pixel above `active`), so one-off
  events train nothing. Shared updates are pooled by surprise (`pooling`), so small objects
  in large frames are not diluted.
- objects (`shared` pools): pools that learn whatever the action, for objects it doesn't move.
  In each channel they compete (`arlu.routed.Contest`, the channel's recent error as evidence),
  so each can stand for one hidden motion; the current winner also predicts in imagined steps.
  Each action predicts each channel with its own pool or the shared winner, whichever has the
  lower recent error there.
- imagination (`dream`): the world pools also learn the same lesson from the frame the agent had
  imagined for this moment, in cells whose imagined patch came true (within `active`), so
  imagined objects fade less over a rollout.
- self: each channel's controllability, the advantage of knowing the action: how much better
  the acting pool predicted the actual next frame there than the other pools (model
  disagreement that actions don't explain averages out).
- value: maps, one cell per position reading the whole state relative to that position (one
  shared weight set, linear, starting at zero); read out and trained at the positions of
  controllable activity (activity above `active`, weighted by controllability). TD target
  r + gamma U(next), the reward attached to the frame it arrives in. Reward maps, the same
  but without bootstrapping, predict the reward itself.
- planner: from the state, imagine the next frame under each action, then `depth` - 1 greedy
  imagined steps (all roots advanced together, one batched call per depth); score = the
  n-step returns (predicted rewards on the way, then the discounted value at depth n)
  combined by `plan` (mean: a uniform lambda-return; max: optimistic). Frames
  with nothing controllable active (an imagined frame that lost the agent) have no value.
  Ties at random; a random action with probability `explore`.
- selection: every candidate learns; the one with the least recent error predicts (world:
  squared error on active cells; value: TD error; reward: reward error), and every `cull`
  uses the worst is replaced by a varied copy (weights included) of the best. Candidates
  beyond the first start with random traits (log-normal spread `spread` around the given).

Traits are the constructor's keyword arguments; `TRAITS` gives their defaults.
"""
import numpy as np
import torch

from arlu.bank import Bank
from arlu.routed import Contest


TRAITS = dict(radius=1, eta=1.0, theta=2.0, gamma=0.9, explore=0.1, depth=4, warm=200, limit=0.25,
    active=0.5, ctrl_rate=0.01, h=0.1, pooling="surprise", plan="mean", hist=0, pools=1, cull=1000,
    spread=1.0, shared=4, dream=True)


class Agent:
    """Estimator-layer agent for (C, H, W) frames and A actions."""

    def __init__(self, shape, actions, seed=0, wrap=False, **traits):
        t = self.t = TRAITS | traits
        self.shape, self.A, M = shape, actions, t["pools"]
        self.rng = np.random.default_rng(seed)
        gen = torch.Generator().manual_seed(seed)
        C, H, W = shape
        self.N, stack = C * H * W, (C * (1 + t["hist"]), H, W)
        self.idx, groups = self.patches(shape, t["radius"], wrap, t["hist"])
        self.rel = self.relative(stack, wrap)

        # Banks: world (slots a M .. (a + 1) M - 1 for action a, then the shared pools), value
        # and reward maps
        K = actions * M + t["shared"]
        self.world = Bank(self.idx.shape[1], self.N, K, groups, self.rng, k=1,
            eta=t["eta"], theta=t["theta"], pooling=t["pooling"], h=t["h"], gen=gen)
        self.value, self.reward = (Bank(self.rel.shape[1], H * W, M, None, self.rng, k=1,
            bound=None, eta=t["eta"], h=t["h"], gen=gen) for _ in range(2))
        for bank in (self.world, self.value, self.reward):
            for m in range(bank.M):
                if m % M and m < actions * M:  # the first candidate keeps the given traits
                    bank.vary(m, t["spread"])
        self.pick = np.arange(actions) * M  # each action's predicting world slot
        self.vpick, self.rpick = 0, 0
        self.werr, self.verr, self.rerr = np.zeros(K), np.zeros(M), np.zeros(M)
        self.cerr, self.chan = np.zeros((K, C)), torch.as_tensor(groups)  # per pool, channel
        self.contests = [Contest(t["shared"], torch.zeros(1, 1, dtype=torch.long), 0.0)
            for _ in range(C if t["shared"] else 0)]  # shared pools' contest in each channel
        self.serr = np.zeros(C)  # recent error of the shared winners

        self.ctrl = torch.zeros(C, dtype=torch.float64)
        self.used, self.acts = np.zeros(actions), np.zeros(actions, dtype=int)
        self.steps = 0
        self.dreamt = None  # this state as imagined from the last one
        self.prev = None  # (state, action, reward on arriving at it)
        self.S = torch.zeros(stack[0] * H * W, dtype=torch.float64)

    @staticmethod
    def place(shape, c, yy, xx, wrap):
        """Flat indices of pixels (c, yy, xx): wrapped, or past the edges the zero slot (index
        C H W, appended to every frame)."""
        C, H, W = shape
        if wrap:
            return c * H * W + (yy % H) * W + xx % W
        inside = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        return np.where(inside, c * H * W + yy.clip(0, H - 1) * W + xx.clip(0, W - 1), C * H * W)

    @classmethod
    def patches(cls, shape, r, wrap, hist=0):
        """Per-cell index sets (N, C (hist + 1) (2r+1)²) into the state (the frame and `hist`
        earlier ones), own channel first, and each cell's channel as its weight group."""
        C, H, W = shape
        stack = (C * (1 + hist), H, W)
        c, y, x = np.meshgrid(np.arange(C), np.arange(H), np.arange(W), indexing="ij")
        dy, dx = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1), indexing="ij")
        yy = y.reshape(-1, 1) + dy.reshape(1, -1)  # (N, (2r+1)²)
        xx = x.reshape(-1, 1) + dx.reshape(1, -1)
        own = c.reshape(-1, 1)
        idx = [cls.place(stack, l * C + (own + j) % C, yy, xx, wrap) for l in range(hist + 1)
            for j in range(C)]
        return torch.as_tensor(np.concatenate(idx, 1)), torch.as_tensor(c.reshape(-1))

    @classmethod
    def relative(cls, shape, wrap):
        """Per-position index sets (H W, n): the whole frame shifted so that the position is
        at its centre; wrapping (n = C H W), or padded so that every offset is distinct (n =
        C (2H - 1)(2W - 1))."""
        C, H, W = shape
        h, w = (H, W) if wrap else (2 * H - 1, 2 * W - 1)
        y, x = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        c, dy, dx = np.meshgrid(np.arange(C), np.arange(h) - h // 2, np.arange(w) - w // 2,
            indexing="ij")
        yy = y.reshape(-1, 1) + dy.reshape(1, -1)
        xx = x.reshape(-1, 1) + dx.reshape(1, -1)
        return torch.as_tensor(cls.place(shape, c.reshape(1, -1), yy, xx, wrap))

    @staticmethod
    def pad(S):
        """States (B, L) with the zero slot appended."""
        return torch.cat([S, S.new_zeros(len(S), 1)], 1)

    def advance(self, S, o):
        """States (B, L) after frames o (B, N): o, then the earlier frames minus the oldest."""
        return torch.cat([o, S[:, :S.shape[1] - self.N]], 1)

    def winners(self):
        """The shared pool (an index among them) that currently predicts each channel (C,)."""
        return np.array([int(c.seen[:, 0].argmin()) for c in self.contests])

    def predict(self, S):
        """Next frames (B, A, N) under each action, by the predicting pools; with shared pools,
        each channel by the action's pool or the shared winner, the lower recent error."""
        return self.combine(self.world.estimate(self.pad(S)[:, self.idx], self.leads()))

    def leads(self):
        """World slots that predict: each action's pick, then each channel's shared winner."""
        if not self.t["shared"]:
            return self.pick
        return np.concatenate([self.pick, self.A * self.t["pools"] + self.winners()])

    def combine(self, z):
        """Next frames (B, A, N) from the estimates z (B, len(leads), N) of the leads."""
        if not self.t["shared"]:
            return z
        theirs = z[:, self.A + self.chan, torch.arange(self.N)]  # (B, N)
        own = torch.as_tensor(self.cerr[self.pick] <= self.serr)[:, self.chan]  # (A, N)
        return torch.where(own, z[:, :self.A], theirs[:, None])

    def gate(self, S):
        """Map weights (B, H W): activity above `active`, weighted by controllability (all
        zero when nothing controllable is active)."""
        C, H, W = self.shape
        ctrl = self.ctrl.clamp(min=0)
        share = ctrl / ctrl.sum() if ctrl.sum() > 0 else torch.full((C,), 1.0 / C, dtype=S.dtype)
        act = (S[:, :self.N].reshape(-1, C, H * W) - self.t["active"]).clamp(min=0)
        g = (share[:, None] * act).sum(1)
        return g / g.sum(1, keepdim=True).clamp(min=1e-6)

    def read(self, bank, S, slots):
        """Map read-outs (B, len(slots)); NaN where nothing controllable is active (e.g. an
        imagined frame that lost the agent)."""
        g = self.gate(S)
        on = torch.nonzero(g.sum(0)).reshape(-1)  # only positions with a weight matter
        z = bank.estimate(self.pad(S)[:, self.rel[on]], slots)
        z = (g[:, None, on] * z).sum(-1)
        return torch.where(g.sum(1, keepdim=True) > 0, z, torch.nan)

    def scores(self, S):
        """Score of every action (A,): batched greedy rollouts, n-step returns combined by
        `plan`; -inf for an action whose imagined frame has no value."""
        A, gamma = self.A, self.t["gamma"]
        x = self.advance(S[None].expand(A, -1), self.predict(S[None])[0])  # (A, L)
        u, values, gain = self.read(self.value, x, [self.vpick])[:, 0], [], 0.0
        for d in range(self.t["depth"]):
            if d:  # every root takes its best next imagined step
                nxt = self.advance(x.repeat_interleave(A, 0), self.predict(x).reshape(A * A, -1))
                un = self.read(self.value, nxt, [self.vpick]).reshape(A, A)
                best = torch.nan_to_num(un, nan=-torch.inf).argmax(1)
                x, u = nxt.reshape(A, A, -1)[torch.arange(A), best], un[torch.arange(A), best]
            values.append(gain + gamma ** d * u)  # NaN once a root has lost the agent
            gain = gain + gamma ** d * self.read(self.reward, x, [self.rpick])[:, 0]
        V = torch.stack(values)
        V = torch.where(torch.isnan(V).cumsum(0) > 0, torch.nan, V)  # stop at the first loss
        out = V.nanmean(0) if self.t["plan"] == "mean" else torch.nan_to_num(V, nan=-torch.inf
            ).amax(0)
        return torch.nan_to_num(out, nan=-torch.inf).numpy()

    def select(self, errors, slots, count):
        """Slot of `slots` with the least error; every `cull` counts, the worst is replaced by
        a varied copy of the best (returns the pick and, if culled, (best, worst))."""
        best = slots[int(np.argmin(errors[slots]))]
        if len(slots) > 1 and count % self.t["cull"] == 0:
            worst = slots[int(np.argmax(errors[slots]))]
            errors[worst] = errors[best]
            return best, (best, worst)
        return best, None

    def familiar(self, slots, e2, cells):
        """Which pools `slots`, with squared errors e2 (len(slots), N), find a frame familiar: at
        most `limit` of the `cells` (a mask) surprised."""
        L = self.world.layer
        bar = (L.theta ** 2 * (L.v + L.eps)).reshape(-1, self.N)[slots]
        return ((e2 >= bar)[:, cells].double().mean(1) <= self.t["limit"]).double()

    def candidates(self, X, seen, a, o_next, active):
        """World model: the acting action's candidates learn, each on frames familiar to it; the
        best predicts, the worst is culled. Shared pools compete. Recent errors are kept per
        pool and per channel, on active cells. `seen`: every pool's drives for X."""
        M, C, rate = self.t["pools"], self.shape[0], self.t["ctrl_rate"]
        slots = np.arange(a * M, (a + 1) * M)
        every = (seen[1][0].T - o_next) ** 2  # (world pools, N)
        e2 = every[slots]
        learn = torch.zeros(self.world.M, self.N, dtype=torch.float64)
        learn[slots] = 1.0
        if active.any():
            self.werr[slots] += rate * (e2[:, active].mean(1).numpy() - self.werr[slots])
            for c in range(C):
                cells = active & (self.chan == c)
                if cells.any():
                    self.cerr[slots, c] += rate * (e2[:, cells].mean(1).numpy()
                        - self.cerr[slots, c])
            if self.used[a] >= self.t["warm"]:
                learn[slots] = self.familiar(slots, e2, active)[:, None]
        self.used[a] += float(learn[self.pick[a], 0])
        if self.t["shared"]:
            learn[self.A * M:] = self.compete(every[self.A * M:], active)
        self.world.step(X, o_next[None, None], learn[None], seen)
        if self.t["dream"] and self.dreamt is not None:
            D = self.pad(self.dreamt)[:, self.idx]  # the same lesson from the imagined frame,
            learn = learn * ((D - X).abs().amax(-1) < self.t["active"])  # where it came true
            self.world.step(D, o_next[None, None], learn[None])
        self.acts[a] += 1
        self.pick[a], cull = self.select(self.werr, slots, self.acts[a])
        if cull:
            self.world.clone(*cull)

    def compete(self, e2, active):
        """Learning gates (shared, N) of the shared pools, with squared errors e2 (shared,
        N): in each channel with activity the contest's choice learns the active cells, on frames
        familiar to it after warm-up; every pool learns the other cells."""
        slots = np.arange(self.A * self.t["pools"], self.world.M)
        gate = torch.ones_like(e2)
        for c, contest in enumerate(self.contests):
            cells = active & (self.chan == c)
            if not cells.any():
                continue
            err = e2[:, cells].mean(1, keepdim=True)
            self.serr[c] += self.t["ctrl_rate"] * (float(err[contest.winner().argmax()])
                - self.serr[c])
            chosen = contest.judge(err.sqrt(), torch.zeros(1, dtype=e2.dtype))
            if self.steps >= self.t["warm"] * len(slots):
                chosen = chosen * self.familiar(slots, e2, cells)[:, None]
            gate[:, cells] = chosen
        return gate

    def learn(self, S, a, r, S_next):
        """Controllability, world model (familiar frames only, after warm-up), value (TD) and
        reward maps, and selection, from a transition between states."""
        C, rate, M = self.shape[0], self.t["ctrl_rate"], self.t["pools"]
        o_next, B = S_next[:self.N], S[None]
        X = self.pad(B)[:, self.idx]
        seen = self.world.drive(X, range(self.world.M))
        z = self.combine(seen[1].transpose(1, 2)[:, self.leads()])[0]  # (A, N)
        dream, sq = self.advance(B, z[[a]]), (z - o_next) ** 2
        err = sq.reshape(self.A, C, -1).mean(2)
        others = (err.sum(0) - err[a]) / max(self.A - 1, 1)
        self.ctrl += rate * (others - err[a] - self.ctrl)

        active = X[0].amax(-1) > self.t["active"]
        self.candidates(X, seen, a, o_next, active)
        self.dreamt = dream  # the next state, as imagined before seeing it

        # Value (TD, each map bootstrapping from itself) and reward maps, selected by error
        Xm, g, every = self.pad(B)[:, self.rel], self.gate(B), np.arange(M)
        target = r + self.t["gamma"] * torch.nan_to_num(self.read(self.value, S_next[None],
            every), nan=0.0)  # (1, M)
        for bank, T, errors in ((self.value, target, self.verr),
                (self.reward, torch.full((1, M), float(r), dtype=torch.float64), self.rerr)):
            now = self.read(bank, B, every)
            if g.sum() > 0:
                errors += rate * (((T - now) ** 2)[0].numpy() - errors)
            bank.step(Xm, T[:, :, None], g[:, None, :])
        self.steps += 1
        self.vpick, cull = self.select(self.verr, every, self.steps)
        if cull:
            self.value.clone(*cull)
        self.rpick, cull = self.select(self.rerr, every, self.steps)
        if cull:
            self.reward.clone(*cull)

    def step(self, o, r):
        """Learn from the last transition, then pick the next action."""
        S = self.S = self.advance(self.S[None], o[None])[0]
        if self.prev is not None:
            self.learn(*self.prev[:2], self.prev[2], S)
        if self.rng.random() < self.t["explore"]:
            a = int(self.rng.integers(self.A))
        else:
            q = self.scores(S)
            a = int(self.rng.choice(np.flatnonzero(q == q.max())))
        self.prev = (S, a, r)
        return a
