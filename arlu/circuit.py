"""Crowd: many small random circuits that learn the same thing side by side; the best one answers.

One recipe for any problem given as frames (C, H, W) of signals from -1 (off) to +1 (on); plain
inputs are the channels of a one-pixel frame. A circuit predicts one output channel.

- Cell: one bounded weighted sum. A circuit is up to `types` cells, present at every pixel with
  the same weights; cell 0 is the output.
- Reads: patches (`side` wide) of the frame, of the circuit's other cells now (settled over
  `passes`), and of its memory: the last frame and the cells' last outputs. Past the edges of a frame
  without `wrap` everything is off.
- Memory: an output keeps its own answer, unless it was wrong: then what really happened.
- Learns: the output by its error, every other cell by the errors in its patch, each with a random
  fixed sign. Errors below the circuit's tolerance count as none. A cell corrects what it does now
  and, with a delay, what it did that many steps ago. Normalized LMS, averaged over the pixels
  that learn.
- Draws: everything else is drawn at random within BOUNDS, per circuit (see `draw`).
- Selection: by recent squared error, before any tolerance, averaged over actions so that a
  habit can't hide what a circuit gets wrong elsewhere. `keep` drops circuits, `draw` renews them.
"""
import torch
import torch.nn.functional as F


BOUNDS = dict(  # one set for puzzles and grids (docs/studies/prune.md)
    size=(6, 12),  # cells
    eta=(0.35, 1.0),  # learning rate (log scale)
    scale=(0.2, 1.0),  # spread of the first weights (log scale)
    tol=(0.2, 0.4),  # tolerance
    recall=(0.5, 1.0),  # share of the hidden cells that read the memory
    far=(1, 6),  # longest delay of a hidden cell, in steps
    routed=(0.5, 0.5))  # chance of separate weights per action
LOG = ("eta", "scale")
R = 1.1  # outputs are squashed into -R to R


class Crowd:
    """M circuits over frames of `shape`; circuit m predicts output channel out[m]."""

    def __init__(self, shape, out, actions=1, wrap=False, side=3, passes=4, rate=0.002, bounds=None,
            gen=None):
        self.shape, self.wrap, self.side, self.passes, self.rate = shape, wrap, side, passes, rate
        self.bounds, self.gen = BOUNDS | (bounds or {}), gen
        self.out, M = torch.as_tensor(out), len(out)
        T = self.T = int(self.bounds["size"][1])
        (C, H, W), s = shape, side ** 2
        self.still = s * (2 * C + T)  # inputs that don't change while settling; then the cells now
        n = self.still + s * T
        self.w, self.b = torch.zeros(M, actions, T, n), torch.zeros(M, actions, T)
        self.mask, self.ear = torch.zeros(M, T, n), torch.zeros(M, T, s)
        self.alive, self.delay = torch.zeros(M, T), torch.zeros(M, T, dtype=torch.long)
        self.traits = {name: torch.zeros(M) for name in self.bounds}
        self.memory = torch.zeros(M, C + T, H, W)
        self.error, self.seen = torch.zeros(M, actions), torch.zeros(M, actions)
        self.age = torch.zeros(M, dtype=torch.long)
        self.lessons = []  # what was read and answered, latest first
        self.draw(torch.arange(M))

    def draw(self, i):
        """Circuits i start anew, with random traits, wiring, and weights."""
        m, T, C, s = len(i), self.T, self.shape[0], self.side ** 2
        rand = lambda *size: torch.rand(size, generator=self.gen)
        t = {}
        for name, (low, high) in self.bounds.items():
            u = rand(m)
            t[name] = low * (high / low) ** u if name in LOG else low + (high - low) * u
            if name in ("size", "far"):
                t[name] = (low + (high - low + 1) * u).floor().clamp(max=high)
            self.traits[name][i] = t[name]
        self.traits["routed"][i] = (rand(m) < t["routed"]).float()

        # Wiring: every cell reads the frame and the circuit's other cells, some the memory
        alive = (torch.arange(T) < t["size"][:, None]).float()
        recall = (rand(m, T) < t["recall"][:, None]).float()
        recall[:, 0] = 1.0
        frame, cells = torch.ones(m, T, C), alive[:, None].expand(-1, T, -1)
        mask = torch.cat([frame, frame * recall[..., None], cells * recall[..., None],
            cells * (1 - torch.eye(T))], 2)
        self.mask[i] = (mask * alive[..., None]).repeat_interleave(s, 2)
        self.alive[i] = alive

        # Weights, the sign each cell gives each error, delays (1 step with chance 1/2, 2 with 1/4, ...)
        n = self.mask[i].sum(2).clamp(min=1.0)[:, None, :, None]
        first = torch.randn(self.w[i].shape, generator=self.gen) * t["scale"][:, None, None, None]
        self.w[i], self.b[i] = first / n ** 0.5 * self.mask[i][:, None], 0.0
        self.ear[i] = torch.randn((m, T, s), generator=self.gen).sign()
        delay = (1 - rand(m, T).clamp(min=1e-9).log2()).floor().minimum(t["far"][:, None])
        delay[:, 0] = 0
        self.delay[i] = delay.long()
        self.memory[i], self.error[i], self.seen[i], self.age[i] = 0.0, 0.0, 0.0, 0

    def keep(self, i):
        """Drop every circuit but i."""
        for name in ("out", "w", "b", "mask", "ear", "alive", "delay", "memory", "error", "seen",
                "age"):
            setattr(self, name, getattr(self, name)[i])
        self.traits = {name: v[i] for name, v in self.traits.items()}
        self.lessons = [tuple(v[i] for v in lesson) for lesson in self.lessons]

    def score(self):
        """Recent squared error of every circuit, averaged over the actions seen."""
        mean = self.error / (1 - (1 - self.rate) ** self.seen).clamp(min=1e-9)
        return mean.sum(1) / (self.seen > 0).sum(1).clamp(min=1)

    def best(self, grace=0):
        """The circuit (an index) with the least error for each output channel, among those older
        than `grace` steps if there are any."""
        score = self.score() + 1e6 * (self.age <= grace)
        return torch.stack([torch.where(self.out == c, score, torch.inf).argmin()
            for c in self.out.unique()])

    def weights(self, i, a):
        """Weights and biases of circuits i under actions a."""
        a = (a * self.traits["routed"][i]).long()
        return a, self.w[i, a], self.b[i, a]

    def border(self, Z, off=-1.0):
        """Maps with a border for patches: wrapped, or off."""
        r = self.side // 2
        if not r:
            return Z
        return F.pad(Z, (r,) * 4, "circular") if self.wrap else F.pad(Z, (r,) * 4, value=off)

    def patches(self, Z, off=-1.0):
        """Patches (m, inputs, H W) of maps Z (m, channels, H, W)."""
        return F.unfold(self.border(Z, off), self.side)

    def sums(self, Z, w):
        """Weighted sums (m, T, H, W) of patches of maps Z with weights w (m, T, inputs)."""
        m, c = Z.shape[:2]
        Z = self.border(Z)
        return F.conv2d(Z.reshape(1, m * c, *Z.shape[2:]), w.reshape(m * self.T, c, self.side,
            self.side), groups=m).reshape(m, self.T, *self.shape[1:])

    def settle(self, x, memory, w, b):
        """Outputs (m, T, H, W) for frames x and memories (m, ...), and all that was read."""
        read = torch.cat([x, memory], 1)
        still = self.sums(read, w[..., :self.still]) + b[..., None, None]
        z = torch.zeros(len(x), self.T, *self.shape[1:])
        for _ in range(self.passes):
            now = z
            z = R * torch.tanh((still + self.sums(now, w[..., self.still:])) / R)
        return z, torch.cat([read, now], 1)

    def predict(self, x, a, i, memory):
        """Answers (m, H, W) of circuits i to frames x (m, C, H, W) under actions a (m,), given their
        memories, and the memories after it."""
        z, _ = self.settle(x, memory, *self.weights(i, a)[1:])
        return z[:, 0], torch.cat([x, z], 1)

    def learn(self, x, a, target):
        """Every circuit learns from frame x (C, H, W) under action a toward the targets (output
        channels, H, W), and remembers the step. Returns the answers from before learning."""
        every = torch.arange(len(self.out))
        s, w, b = self.weights(every, torch.full((len(every),), a))
        x = x[None].expand(len(every), -1, -1, -1)
        z, read = self.settle(x, self.memory, w, b)
        truth = target[self.out]
        e = truth - z[:, 0]
        self.error[:, a] += self.rate * ((e * e).sum((1, 2)) - self.error[:, a])
        self.seen[:, a] += 1
        self.age += 1

        # Cells with a delay correct an earlier step, then all the present one
        wrong = e.abs() >= self.traits["tol"][:, None, None]
        e = e * wrong
        heard = self.ear @ self.patches(e[:, None], 0.0)
        X = self.patches(read)
        lesson = s, X, 1 + self.mask @ (X * X), z.flatten(2)
        for d, past in enumerate(self.lessons, 1):
            late = self.delay == d
            i = torch.nonzero(late.any(1) & (self.age > d)).flatten()
            if len(i):
                self.correct(i, past, heard[i] * late[i][..., None])
        ask = heard * self.alive[..., None]
        ask[:, 0] = 0.0
        self.correct(every, lesson, ask, e.flatten(1))
        self.lessons = [lesson, *self.lessons][:int(self.delay.max())]
        self.memory = torch.cat([x, torch.where(wrong, truth, z[:, 0])[:, None], z[:, 1:]], 1)
        return z[:, 0]

    def correct(self, i, lesson, ask, e=None):
        """Circuits i change what they did in a lesson (weight set, inputs (M, n, pixels), their
        size, and answers (M, T, pixels)): hidden cells as asked, the outputs by the error e."""
        hit = ask.any(1) if e is None else ask.any(1) | (e != 0)
        at = torch.nonzero(hit.any(0)).flatten()  # pixels where anything is to change
        if not len(at):
            return
        s = lesson[0][i]
        X, size, z = (v.index_select(0, i).index_select(2, at) for v in lesson[1:])
        push = (1 - (z / R) ** 2) * ask[..., at]
        if e is not None:
            push[:, 0] = e[:, at]
        g = self.traits["eta"][i][:, None, None] * push / size
        count = (push != 0).float().sum(2).clamp(min=1.0)
        self.w[i, s] += g @ X.transpose(1, 2) * self.mask[i] / count[..., None]
        self.b[i, s] += g.sum(2) / count
