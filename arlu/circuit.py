"""Grid circuits: one small recurrent circuit per frame channel, predicting what moves by itself.

A type is one bounded linear cell with one weight set, present at every pixel. Each channel has
its own circuit: an output type (the channel's next frame) and `hidden` more. Signals are -1 (off)
to +1 (on); past the edges of a frame without wrap everything is off.

- Reads: 3 x 3 patches of every frame channel, of the other types of its circuit now (settled
  over `passes`), and of what the circuit remembers: the hidden types' last outputs and the last
  frame.
- Learns: online, without stored examples. Errors below `tol` count as none. The output type
  corrects its own error; a hidden type hears the output's errors in its patch, each with a random
  fixed sign.
- Predicts: outputs within `tol` of off or on count as off or on, so nothing faint builds up over
  imagined steps.
"""
import torch
import torch.nn.functional as F


class Circuits:
    """A circuit per channel for (C, H, W) frames of values 0 to 1, flattened to N."""

    def __init__(self, shape, wrap=False, hidden=12, eta=0.9, tol=0.3, passes=3, margin=0.1,
            scale=1.5, gen=None):
        C, H, W = self.shape = shape
        self.wrap, self.eta, self.tol, self.passes = wrap, eta, tol, passes
        self.r = 1 + margin  # outputs are squashed into -r to r
        T = self.T = 1 + hidden
        n, f = 9 * (C + 2 * T), 9 * C  # inputs: frame, circuit now, circuit remembered
        self.parts = (slice(0, f), slice(f, f + 9 * T), slice(f + 9 * T, n))

        # Every type reads everything but itself now
        self.mask = torch.ones(C, T, n)
        self.mask[:, :, self.parts[1]] = (1 - torch.eye(T)).repeat_interleave(9, 1)
        self.w = torch.randn(C, T, n, generator=gen) * scale / n ** 0.5 * self.mask
        self.b = torch.zeros(C, T)
        self.ear = torch.randn(C, T, 9, generator=gen).sign()  # how a type hears nearby errors
        self.last = torch.full((1, C, T, H, W), -1.0)  # memory: the last frame, hidden outputs

    def pad(self, Z):
        """Maps (B, channels, H, W) with a border: wrapped, or 0."""
        return F.pad(Z, (1, 1, 1, 1), mode="circular" if self.wrap else "constant")

    def drive(self, Z, w, groups=1):
        """Drives (B, C, T, H, W) of patch weights w (C, T, inputs) from maps Z (0 = off)."""
        C, T, n = w.shape
        out = F.conv2d(self.pad(Z), w.reshape(C * T, n // 9, 3, 3), groups=groups)
        return out.unflatten(1, (C, T))

    def patches(self, Z):
        """Patches (C, H W, 9 T) of maps Z (C, T, H, W), 0 past the edges."""
        return F.unfold(self.pad(Z), 3).transpose(1, 2)

    def settle(self, x, last):
        """Outputs (B, C, T, H, W) for frames x (B, C, H, W) in signals and the memory `last`,
        and the outputs they read (those of the pass before)."""
        C = len(self.w)
        frame, now, before = (self.w[..., p] for p in self.parts)
        still = (self.drive(x + 1, frame) + self.drive((last + 1).flatten(1, 2), before, C)
            + (self.b - self.w.sum(2))[..., None, None])  # every signal is 1 below its map
        z = torch.full_like(last, -1.0)
        for _ in range(self.passes):
            read = z
            z = self.r * torch.tanh((still + self.drive((read + 1).flatten(1, 2), now, C)) / self.r)
        return z, read

    def signal(self, o):
        """Frames (B, N) of values 0 to 1 as signals (B, C, H, W)."""
        return (2 * o - 1).float().reshape(-1, *self.shape)

    def keep(self, x, z):
        """The memory after a step: the frame x that was read, and the hidden outputs."""
        return torch.cat([x[:, :, None], z[:, :, 1:]], 2)

    def frame(self, z):
        """Next frames (B, N), in values 0 to 1, from outputs z."""
        y = z[:, :, 0].flatten(1)
        y = torch.where((y.abs() - 1).abs() < self.tol, y.sign(), y)
        return (y.double() + 1) / 2

    def predict(self, o, last):
        """Next frames (B, N) after frames o (B, N) given the memory `last`, and the new memory."""
        x = self.signal(o)
        z, _ = self.settle(x, last.expand(len(x), -1, -1, -1, -1))
        return self.frame(z), self.keep(x, z)

    def learn(self, o, o_next):
        """Learn from the step from frame o to o_next (N,) and remember it."""
        x, target = self.signal(o), self.signal(o_next)[0]
        z, read = self.settle(x, self.last)
        e = target - z[0, :, 0]
        e = torch.where(e.abs() < self.tol, 0.0, e)

        # What each type should change: the output its error, hidden types what they hear
        heard = self.ear @ self.patches(e[:, None]).transpose(1, 2)  # (C, T, H W)
        push = (1 - (z[0].flatten(2) / self.r) ** 2) * heard
        push[:, 0] = e.flatten(1)
        on = (heard != 0).float()
        on[:, 0] = (push[:, 0] != 0).float()

        # Normalized LMS, averaged over the pixels that learn
        X = torch.cat([self.patches(x + 1).expand(len(e), -1, -1), self.patches(read[0] + 1),
            self.patches(self.last[0] + 1)], 2) - 1
        g = self.eta * push * on / (1.0 + self.mask @ (X * X).transpose(1, 2))
        count = on.sum(2).clamp(min=1.0)
        self.w += (g @ X) * self.mask / count[..., None]
        self.b += g.sum(2) / count
        self.last = self.keep(x, z)
