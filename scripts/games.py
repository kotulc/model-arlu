"""Small pixel games on a 10 x 10 screen, many lives at once: a step from the tiny worlds (worlds.py) towards Atari.
A frame is (B, channels, 10, 10) of zeros and ones. Every game goes on for good: a lost life starts the next one at once.
catch: a ball falls with a sideways drift, +1 caught, -1 missed. avoid: rocks fall, -1 when hit. chase: walk to the food, +1.
breakout: +1 a brick, -1 and a new wall if the ball is lost, a new wall too when few are left; a trail shows where the ball was. cross: walk up through traffic
that sends you back, +1 at the top.
Run it to print what random and hand-written players score."""
import torch

N = 10


class Game:
    actions = 3  # left, stay, right

    def __init__(self, B, gen):
        self.B, self.gen, self.I = B, gen, torch.arange(B)
        self.start()

    def int(self, n, shape=None):
        return torch.randint(0, n, shape or (self.B,), generator=self.gen)

    def blank(self):
        return torch.zeros(self.B, self.channels, N, N)


class Catch(Game):
    channels = 2

    def start(self):
        self.me, self.x, self.y, self.v = self.int(N), self.int(N), self.int(N - 1), self.int(3) - 1

    def see(self):
        f = self.blank()
        for d in (-1, 0, 1):
            f[self.I, 0, N - 1, (self.me + d).clamp(0, N - 1)] = 1
        f[self.I, 1, self.y, self.x] = 1
        return f

    def step(self, a):
        self.me = (self.me + a - 1).clamp(0, N - 1)
        x = self.x + self.v
        self.v = torch.where((x < 0) | (x >= N), -self.v, self.v)
        self.x, self.y = self.x + self.v, self.y + 1
        down = self.y == N - 1
        r = down * (2.0 * ((self.x - self.me).abs() <= 1) - 1)
        self.y = torch.where(down, 0, self.y)
        self.x, self.v = torch.where(down, self.int(N), self.x), torch.where(down, self.int(3) - 1, self.v)
        return self.see(), r

    def expert(self):
        left, x, v = N - 1 - self.y, self.x.clone(), self.v.clone()
        for t in range(N):
            go = t < left
            flip = go & ((x + v < 0) | (x + v >= N))
            v = torch.where(flip, -v, v)
            x = x + v * go
        return (x - self.me).sign() + 1


class Avoid(Game):
    channels = 2

    def start(self):
        self.me, self.rocks = self.int(N), torch.zeros(self.B, N, N)

    def see(self):
        f = self.blank()
        f[self.I, 0, N - 1, self.me], f[:, 1] = 1, self.rocks
        return f

    def step(self, a):
        self.me = (self.me + a - 1).clamp(0, N - 1)
        self.rocks = torch.cat([torch.zeros(self.B, 1, N), self.rocks[:, :-1]], 1)
        new = torch.rand(self.B, generator=self.gen) < 0.5
        self.rocks[self.I, 0, self.int(N)] = new.float()
        return self.see(), -self.rocks[self.I, N - 1, self.me]

    def expert(self):
        safe = torch.stack([self.rocks[self.I, N - 2, (self.me + d).clamp(0, N - 1)] + 0.5 * self.rocks[self.I, N - 3, (self.me + d).clamp(0, N - 1)] + 0.01 * abs(d) for d in (-1, 0, 1)], 1)
        return safe.argmin(1)


class Chase(Game):
    channels, actions = 2, 5  # stay, up, down, left, right
    moves = torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])

    def start(self):
        self.me, self.food = self.int(N, (self.B, 2)), self.int(N, (self.B, 2))

    def see(self):
        f = self.blank()
        f[self.I, 0, self.me[:, 0], self.me[:, 1]] = f[self.I, 1, self.food[:, 0], self.food[:, 1]] = 1
        return f

    def step(self, a):
        self.me = (self.me + self.moves[a]).clamp(0, N - 1)
        got = (self.me == self.food).all(1)
        self.food = torch.where(got[:, None], self.int(N, (self.B, 2)), self.food)
        return self.see(), got.float()

    def expert(self):
        d = self.food - self.me
        return torch.where(d[:, 0] != 0, torch.where(d[:, 0] < 0, 1, 2), torch.where(d[:, 1] < 0, 3, 4))


class Breakout(Game):
    channels = 4  # paddle, ball, trail, bricks

    def start(self):
        self.me, self.wall = self.int(N), torch.zeros(self.B, N, N)
        self.wall[:, 1:4] = 1
        self.serve(torch.ones(self.B, dtype=torch.bool), first=True)

    def serve(self, new, first=False):
        side = self.int(2)
        s = (torch.full_like(side, 3), side * (N - 1), 1 - 2 * side, torch.ones_like(side))
        if first:
            self.y, self.x, self.vx, self.vy = s
            self.oy, self.ox = self.y, self.x
            return
        self.y, self.x, self.vx, self.vy = (torch.where(new, a, b) for a, b in zip(s, (self.y, self.x, self.vx, self.vy)))
        self.wall[new] = 0
        self.wall[new, 1:4] = 1

    def see(self):
        f = self.blank()
        f[self.I, 0, N - 1, self.me] = f[self.I, 1, self.y, self.x] = f[self.I, 2, self.oy, self.ox] = 1
        f[:, 3] = self.wall
        return f

    def step(self, a):
        self.me = (self.me + a - 1).clamp(0, N - 1)
        self.oy, self.ox = self.y, self.x
        x = self.x + self.vx
        self.vx = torch.where((x < 0) | (x >= N), -self.vx, self.vx)
        x, y = self.x + self.vx, self.y + self.vy
        top = y < 0
        self.vy, y = torch.where(top, 1, self.vy), torch.where(top, 0, y)
        hit = self.wall[self.I, y, x] > 0
        self.wall[self.I, y, x] = 0
        self.vy, y = torch.where(hit, -self.vy, self.vy), torch.where(hit, self.y, y)
        low = y == N - 1
        met = low & ((x == self.me) | (self.x == self.me))
        self.vy, y = torch.where(met, -1, self.vy), torch.where(met, self.y, y)
        self.vx = torch.where(met, 2 * self.int(2) - 1, self.vx)  # the paddle sends it left or right by chance
        self.x, self.y = x, y
        empty = self.wall.sum((1, 2)) < 10  # the last ones would take forever
        self.wall[empty, 1:4] = 1
        lost = low & ~met
        self.serve(lost)
        return self.see(), hit.float() - lost.float()

    def expert(self):
        """Go where the ball will come down, by playing it forward."""
        x, y, vx, vy, wall = self.x.clone(), self.y.clone(), self.vx.clone(), self.vy.clone(), self.wall.clone()
        down = torch.zeros(self.B, dtype=torch.bool)
        for _ in range(2 * N + 4):
            vx = torch.where((x + vx < 0) | (x + vx >= N), -vx, vx)
            nx, ny = x + vx, y + vy
            vy, ny = torch.where(ny < 0, 1, vy), ny.clamp(min=0)
            hit = wall[self.I, ny.clamp(max=N - 1), nx] > 0
            wall[self.I, ny.clamp(max=N - 1), nx] *= down.float()
            vy, ny = torch.where(hit, -vy, vy), torch.where(hit, y, ny)
            x, y = torch.where(down, x, nx), torch.where(down, y, ny)
            down = down | (y == N - 1)
        return (x - self.me).sign() + 1


class Cross(Game):
    channels = 3  # walker, cars, where the cars were
    actions = 3  # up, stay, down

    def start(self):
        self.y = torch.full((self.B,), N - 1)
        self.speed = torch.tensor([1, 2, 1, 3, 1, 2, 1, 2])  # steps per move of each lane
        self.way = torch.tensor([1, -1, 1, 1, -1, -1, 1, -1])
        self.cars, self.t = self.int(N, (self.B, 8)), 0
        self.were = self.cars.clone()

    def see(self):
        f, lanes = self.blank(), torch.arange(1, 9)
        f[self.I, 0, self.y, 4] = 1
        f[self.I[:, None], 1, lanes, self.cars] = f[self.I[:, None], 2, lanes, self.were] = 1
        return f

    def step(self, a):
        self.t += 1
        self.y = (self.y + a - 1).clamp(0, N - 1)
        go = self.t % self.speed == 0
        self.were = self.cars
        self.cars = (self.cars + self.way * go) % N
        lane = (self.y - 1).clamp(0, 7)
        hit = (self.y > 0) & (self.y < N - 1) & (self.cars[self.I, lane] == 4)
        top = self.y == 0
        self.y = torch.where(hit | top, N - 1, self.y)
        return self.see(), top.float()

    def expert(self):
        def safe(y):
            lane = (y - 1).clamp(0, 7)
            at = (self.cars + self.way * ((self.t + 1) % self.speed == 0)) % N
            return (y == 0) | (y == N - 1) | (at[self.I, lane] != 4)
        return torch.where(safe(self.y - 1), 0, torch.where(safe(self.y), 1, 2))


GAMES = dict(catch=Catch, avoid=Avoid, chase=Chase, breakout=Breakout, cross=Cross)
# reward per step of a random and of a hand-written player: 0 and 1 of the scores
SCORES = dict(catch=(-0.049, 0.111), avoid=(-0.051, 0.0), chase=(0.003, 0.152), breakout=(-0.0952, 0.1844), cross=(0.001, 0.100))


def play(name, player, steps=2000, B=64):
    gen = torch.Generator().manual_seed(1)
    g, total = GAMES[name](B, gen), 0.0
    for _ in range(steps):
        a = g.expert() if player else torch.randint(0, g.actions, (B,), generator=gen)
        total += g.step(a)[1].mean().item()
    return total / steps


if __name__ == "__main__":
    for name in GAMES:
        print(name, [round(play(name, p), 4) for p in (0, 1)])
