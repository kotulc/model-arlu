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
- objects (`shared`): one more pool learns from every transition, whatever the action. Each
  action predicts each channel with its own pool or the shared one, whichever has the lower
  recent error there: objects the action doesn't move are learned A times as often, and
  imagined alike under every action.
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
  combined by `plan` (mean: a uniform lambda-return; max: optimistic), plus `bonus` (1 -
  skill of the action's pool) warm / (warm + uses): curiosity about actions it can't yet
  predict, fading with experience (an inherently unpredictable action is not a trap).
  Skill: 1 - the pool's squared error / that of predicting no change, on active cells. Frames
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


TRAITS = dict(radius=1, k=4, leak=0.1, eta=1.0, theta=2.0, gamma=0.9, explore=0.1, depth=4,
    bonus=0.5, warm=200, limit=0.25, active=0.5, ctrl_rate=0.01, h=0.1, pooling="surprise",
    plan="mean", hist=0, pools=1, cull=1000, spread=1.0, shared=False)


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

        # Banks: world (slots a M .. (a + 1) M - 1 for action a, then the shared pool), value
        # and reward maps
        K = actions * M + int(t["shared"])
        self.world = Bank(self.idx.shape[1], self.N, K, groups, self.rng, k=t["k"],
            leak=t["leak"], eta=t["eta"], theta=t["theta"], pooling=t["pooling"], h=t["h"],
            gen=gen)
        self.value, self.reward = (Bank(self.rel.shape[1], H * W, M, None, self.rng, k=1,
            bound=None, eta=t["eta"], h=t["h"], gen=gen) for _ in range(2))
        for bank in (self.world, self.value, self.reward):
            for m in range(bank.M):
                if m % M:  # the first candidate keeps the given traits, the rest are random
                    bank.vary(m, t["spread"])
        self.pick = np.arange(actions) * M  # each action's predicting world slot
        self.vpick, self.rpick = 0, 0
        self.werr, self.verr, self.rerr = np.zeros(K), np.zeros(M), np.zeros(M)
        self.cerr, self.chan = np.zeros((K, C)), torch.as_tensor(groups)  # per pool, channel

        self.ctrl = torch.zeros(C, dtype=torch.float64)
        self.used, self.err, self.base = np.zeros(actions), np.zeros(actions), np.zeros(actions)
        self.acts, self.steps = np.zeros(actions, dtype=int), 0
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

    def predict(self, S):
        """Next frames (B, A, N) under each action, by the predicting pools; with a shared
        pool, each channel by whichever of the action's pool and the shared pool has the
        lower recent error there."""
        X = self.pad(S)[:, self.idx]
        if not self.t["shared"]:
            return self.world.estimate(X, self.pick)
        z = self.world.estimate(X, np.append(self.pick, self.world.M - 1))  # (B, A + 1, N)
        own = torch.as_tensor(self.cerr[self.pick] <= self.cerr[-1])[:, self.chan]  # (A, N)
        return torch.where(own, z[:, :-1], z[:, -1:])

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
        z = bank.estimate(self.pad(S)[:, self.rel[on]], slots, on)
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

    def skill(self):
        """Each predicting pool's skill on active cells against predicting no change, 1 -
        error / change (0 before any data)."""
        return 1 - (self.err + 1e-9) / (self.base + 1e-9)

    def select(self, errors, slots, count):
        """Slot of `slots` with the least error; every `cull` counts, the worst is replaced by
        a varied copy of the best (returns the pick and, if culled, (best, worst))."""
        best = slots[int(np.argmin(errors[slots]))]
        if len(slots) > 1 and count % self.t["cull"] == 0:
            worst = slots[int(np.argmax(errors[slots]))]
            errors[worst] = errors[best]
            return best, (best, worst)
        return best, None

    def candidates(self, X, a, o_next, active):
        """World model: the acting action's candidates (and the shared pool) learn, each on
        frames familiar to it; the best candidate predicts, the worst is culled. Recent errors
        are kept per pool and per channel, on active cells."""
        M, C, rate = self.t["pools"], self.shape[0], self.t["ctrl_rate"]
        slots = np.arange(a * M, (a + 1) * M)
        every = np.append(slots, self.A * M) if self.t["shared"] else slots
        e2 = (self.world.estimate(X, every)[0] - o_next) ** 2  # (len(every), N)
        learn = torch.zeros(self.world.M, dtype=torch.float64)
        learn[every] = 1.0
        if active.any():
            self.werr[every] += rate * (e2[:, active].mean(1).numpy() - self.werr[every])
            act = active.reshape(C, -1).double()
            per = (e2.reshape(len(every), C, -1) * act).sum(2) / act.sum(1).clamp(min=1)
            seen = np.flatnonzero((act.sum(1) > 0).numpy())
            cell = np.ix_(every, seen)
            self.cerr[cell] += rate * (per.numpy()[:, seen] - self.cerr[cell])

            # After warm-up, each pool learns only frames familiar to it
            L, age = self.world.layer, np.where(every < self.A * M, self.used[a], self.steps)
            bar = (L.theta ** 2 * (L.v + L.eps)).reshape(-1, self.N)[every]
            familiar = ((e2 >= bar)[:, active].double().mean(1) <= self.t["limit"]).double()
            learn[every] = torch.where(torch.as_tensor(age >= self.t["warm"]), familiar, 1.0)
        self.used[a] += float(learn[self.pick[a]])
        self.world.step(X, o_next[None, None], learn[None, :, None])
        self.acts[a] += 1
        self.pick[a], cull = self.select(self.werr, slots, self.acts[a])
        if cull:
            self.world.clone(*cull)

    def learn(self, S, a, r, S_next):
        """Controllability, world model (familiar frames only, after warm-up), value (TD) and
        reward maps, and selection, from a transition between states."""
        C, rate, M = self.shape[0], self.t["ctrl_rate"], self.t["pools"]
        o, o_next, B = S[:self.N], S_next[:self.N], S[None]
        sq = (self.predict(B)[0] - o_next) ** 2  # (A, N)
        err = sq.reshape(self.A, C, -1).mean(2)
        others = (err.sum(0) - err[a]) / max(self.A - 1, 1)
        self.ctrl += rate * (others - err[a] - self.ctrl)

        # Skill of the acting pool against "nothing changes", on active cells
        X = self.pad(B)[:, self.idx]
        active = X[0].amax(-1) > self.t["active"]
        if active.any():
            self.err[a] += rate * (float(sq[a][active].mean()) - self.err[a])
            change = float(((o_next - o) ** 2)[active].mean())
            self.base[a] += rate * (change - self.base[a])

        self.candidates(X, a, o_next, active)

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
            fade = self.t["warm"] / (self.t["warm"] + self.used)
            q = q + self.t["bonus"] * (1 - self.skill()).clip(0, 1) * fade
            a = int(self.rng.choice(np.flatnonzero(q == q.max())))
        self.prev = (S, a, r)
        return a
