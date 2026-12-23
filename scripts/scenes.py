"""Scene world: textured objects of mixed size and speed move over a textured background and bounce off the
walls and fixed obstacles; many runs at once as torch tensors. Frames are 0..1, one plane per color
(runs, colors, n, n). With --switch, an object takes the next color when it hits something, or every step."""
import torch
from torch.nn.functional import relu

SPAN = 5  # largest object side
MODES = 5  # control signal: stay, up, down, left, right


class Scene:
    """Each run draws its own background, obstacles and objects. An object is a random mask with its own
    pattern; it lives a drawn number of steps, then a new one starts (`fresh` marks the runs where one did)."""

    def __init__(self, runs, args, seed):
        self.runs, self.args, self.n, self.device = runs, args, args.size, args.device
        self.gen = torch.Generator(args.device).manual_seed(seed)
        n, m = self.n, args.objects
        self.back = args.texture * self.draw(runs, args.colors, n, n)
        self.block = self.obstacles()
        self.back = torch.where(self.block[:, None], 0.5, self.back)
        self.mask = torch.zeros(runs, m, SPAN, SPAN, dtype=torch.bool, device=self.device)
        self.skin = torch.zeros(runs, m, SPAN, SPAN, device=self.device)
        self.pos, self.vel = (torch.zeros(runs, m, 2, device=self.device) for _ in range(2))
        self.left = torch.zeros(runs, m, device=self.device)
        self.hue = torch.zeros(runs, m, dtype=torch.long, device=self.device)
        self.switched = torch.zeros(runs, m, dtype=torch.bool, device=self.device)
        self.mode = torch.zeros(runs, dtype=torch.long, device=self.device) if args.steer else None
        self.reset(torch.ones(runs, m, dtype=torch.bool, device=self.device))

    def draw(self, *shape, low=0.0, high=1.0):
        """Uniform draws in [low, high)."""
        return low + (high - low) * torch.rand(*shape, generator=self.gen, device=self.device)

    def obstacles(self):
        """(runs, n, n): fixed rectangles with sides 2..4, `--blocks` per run."""
        out = torch.zeros(self.runs, self.n, self.n, dtype=torch.bool, device=self.device)
        grid = torch.arange(self.n, device=self.device)
        for _ in range(self.args.blocks):
            side = self.draw(self.runs, 2, low=2, high=5).floor()
            top = (self.draw(self.runs, 2) * (self.n - side + 1)).floor()
            row, col = ((grid >= top[:, i, None]) & (grid < (top + side)[:, i, None]) for i in range(2))
            out |= row[:, :, None] & col[:, None, :]
        return out

    def cells(self, pos):
        """Flat pixel index of every object pixel (runs, objects, SPAN^2); n * n where the mask is off, and
        whether any of an object's pixels is off the grid."""
        r = torch.arange(SPAN, device=self.device)
        y, x = (pos[..., i, None].floor().long() + r for i in range(2))
        yy, xx = y[..., :, None].expand(self.mask.shape), x[..., None, :].expand(self.mask.shape)
        off = ((yy < 0) | (yy >= self.n) | (xx < 0) | (xx >= self.n)) & self.mask
        index = torch.where(self.mask & ~off, yy * self.n + xx, self.n * self.n)
        return index.flatten(2), off.flatten(2).any(2)

    def hits(self, pos):
        """Which objects would touch a wall or an obstacle at `pos`."""
        index, off = self.cells(pos)
        block = torch.cat([self.block.flatten(1), torch.zeros_like(self.block[:, 0, :1])], 1)
        return off | block.gather(1, index.flatten(1)).view(index.shape).any(2)

    def reset(self, new):
        """New objects where `new`: size, mask, pattern, speed, one of 8 directions, a free place."""
        a, shape = self.args, new.shape
        side = self.draw(*shape, 2, low=a.sides[0], high=a.sides[1] + 1).floor()
        r = torch.arange(SPAN, device=self.device)
        box = (r[:, None] < side[..., 0, None, None]) & (r < side[..., 1, None, None])
        mask = box & (self.draw(*shape, SPAN, SPAN) < a.fill)
        mask[..., 0, 0] = True
        way = torch.randint(8, shape, generator=self.gen, device=self.device)
        way = torch.where(way >= 4, way + 1, way)
        speed = self.draw(*shape, low=a.speed[0], high=a.speed[1])
        vel = speed[..., None] * torch.stack([way // 3 - 1, way % 3 - 1], -1)
        self.mask = torch.where(new[..., None, None], mask, self.mask)
        self.skin = torch.where(new[..., None, None], 1 - a.skin * self.draw(*shape, SPAN, SPAN), self.skin)
        self.vel = torch.where(new[..., None], vel, self.vel)
        self.left = torch.where(new, self.draw(*shape, low=40, high=80).floor(), self.left)
        if a.colors > 1:
            hue = torch.randint(a.colors, shape, generator=self.gen, device=self.device)
            self.hue = torch.where(new, hue, self.hue)
        for _ in range(20):  # draw places until free
            pos = self.draw(*shape, 2) * self.n
            self.pos = torch.where(new[..., None], pos, self.pos)
            new = new & self.hits(self.pos)
        self.fresh = torch.zeros(self.runs, dtype=torch.bool, device=self.device)

    def paint(self, base, values):
        """Objects' `values` over `base` (runs, n, n), later objects on top."""
        out = torch.cat([base.flatten(1), torch.zeros_like(base[:, 0, :1])], 1)
        index, _ = self.cells(self.pos)
        for k in range(index.shape[1]):
            out.scatter_(1, index[:, k], values[:, k].flatten(1))
        return out[:, :-1].view(base.shape)

    def frame(self):
        planes = [self.paint(self.back[:, c], self.skin * (self.hue == c)[..., None, None])
            for c in range(self.args.colors)]
        return torch.stack(planes, 1)

    def turned(self):
        """(runs, 1, n, n): pixels of the objects that switched color in the last step."""
        marks = self.switched[..., None, None].expand(self.skin.shape).float()
        return self.paint(torch.zeros_like(self.back[:, 0]), marks)[:, None]

    def labels(self):
        """Each pixel's object, 1..objects; 0 for the background."""
        ids = torch.arange(1, self.mask.shape[1] + 1, device=self.device, dtype=torch.float)
        return self.paint(torch.zeros_like(self.back[:, 0]), ids[None, :, None, None].expand(self.skin.shape))

    def step(self):
        """Move each object axis by axis; a blocked axis reverses and waits a step. With --steer, `mode` sets the
        first object's move, then changes with a chance of 0.15. The background rolls one pixel right with
        --scroll."""
        if self.mode is not None:
            ways = torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], device=self.device, dtype=torch.float)
            self.vel[:, 0] = ways[self.mode]
            other = torch.randint(MODES, self.mode.shape, generator=self.gen, device=self.device)
            self.mode = torch.where(self.draw(self.runs) < 0.15, other, self.mode)
        touch = torch.zeros_like(self.switched)
        for i in range(2):
            move = torch.zeros_like(self.vel)
            move[..., i] = self.vel[..., i]
            hit = self.hits(self.pos + move)[..., None]
            self.pos = torch.where(hit, self.pos, self.pos + move)
            self.vel = torch.where(hit & (move != 0), -self.vel, self.vel)
            touch |= hit[..., 0]
        self.switched = dict(none=touch & False, hit=touch, always=touch | True)[self.args.switch]
        self.hue = (self.hue + self.switched) % self.args.colors
        if self.args.scroll:
            self.back = self.back.roll(1, 3)
        self.left = self.left - 1
        new = self.left <= 0
        self.reset(new)
        self.fresh = new.any(1)


def overlap(hat, true, start):
    """How much of the value arriving since `start` lands where it should (R,), and whether anything moved."""
    a, b = relu(hat - start).flatten(1), relu(true - start).flatten(1)
    return 2 * torch.minimum(a, b).sum(1) / (a.sum(1) + b.sum(1)).clamp(min=1e-6), b.sum(1) > 0.1


def test(net, args, K=8):
    """Overlap after 1..K steps of rollout per seed group, mean over windows where no object is replaced; last,
    one step ahead on the objects that switch color: (K + 1, G)."""
    world = Scene(args.seeds * args.worlds, args, args.seed + 1000)
    mem, log = net.start(world.frame()), []
    for _ in range(args.test):
        x, mode = world.frame(), world.mode
        mem = net.see(mem, x)
        world.step()
        log.append((x, mode, mem, world.fresh, world.turned()))
        _, mem, _ = net.step(mem, mode)
    hit, count = torch.zeros(2, K + 1, args.seeds, device=args.device)

    def score(k, both, use):
        hit[k] += (both * use).view(args.seeds, -1).sum(1)
        count[k] += use.view(args.seeds, -1).sum(1)

    for t in range(args.slots, args.test - K, 4):
        start, _, mem, *_ = log[t]
        whole = torch.ones_like(world.fresh)
        for k in range(K):
            x, mem, _ = net.step(mem, log[t + k][1])
            x = x.clamp(0, 1)
            mem = net.see(mem, x)
            whole = whole & ~log[t + k][3]
            both, moved = overlap(x, log[t + k + 1][0], start)
            score(k, both, whole & moved)
    if args.switch != "none":
        for t in range(args.slots, args.test - 1):
            start, mode, mem, fresh, spot = log[t]
            x = net.step(mem, mode)[0].clamp(0, 1)
            both, moved = overlap(x * spot, log[t + 1][0] * spot, start)
            score(K, both, moved & ~fresh)
    return hit / count
