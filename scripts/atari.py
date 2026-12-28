"""Atari games as frames of zeros and ones, for core.py: the screen has 21 x 21 cells, and one is on in a channel if it shows that color where the
still background doesn't. Background and colors come from a first stretch of random play. An action is held for 4 frames, and the
emulator repeats the last one a quarter of the time, so games can't be learned by heart. Rewards count as -1, 0 or +1;
`lost` tells who lost a life.
Needs ale-py (the emulator and its games)."""
import numpy as np
import torch
from ale_py import ALEInterface, LoggerMode, roms
from numba import njit

LOOK = 600  # steps of random play


# points a game of random play and of a person (table 4 of arxiv.org/abs/2007.05929): 0 and 1 on the usual scale
PEOPLE = dict(Pong=(-20.7, 14.6), Breakout=(1.7, 30.5), Freeway=(0.0, 29.6), Asterix=(210.0, 8503.3), Krull=(1598.0, 2665.5), Boxing=(0.1, 12.1),
    Seaquest=(68.4, 42054.7), Hero=(1027.0, 30826.4), Assault=(222.4, 742.0), Qbert=(163.9, 13455.0), Kangaroo=(52.0, 3035.0),
    CrazyClimber=(10780.5, 35829.4), RoadRunner=(11.5, 7845.0), Jamesbond=(29.0, 302.8), Gopher=(257.6, 2412.5), MsPacman=(307.3, 6951.6))


@njit(cache=True)
def draw(s, back, kind, f, things):
    """The screen s as cells (K, N, N) that are on; with things, neighbors of a color are one thing and only the cell at its center is on."""
    K, N, _ = f.shape
    n, at = np.zeros((K, N, N)), np.zeros((K, N, N, 2))
    for y in range(210):
        for x in range(160):
            if s[y, x] != back[y, x]:
                k, i, j = kind[s[y, x]], y * N // 210, x * N // 160
                n[k, i, j] += 1
                at[k, i, j, 0] += y
                at[k, i, j, 1] += x
    if not things:
        f[:] = n > 0
        return
    todo = np.zeros((N * N, 2), np.int64)
    for k in range(K):
        for i in range(N):
            for j in range(N):
                if n[k, i, j] == 0:
                    continue
                todo[0], m, size, y, x = (i, j), 1, 0.0, 0.0, 0.0
                size, n[k, i, j] = n[k, i, j], 0
                y, x = at[k, i, j]
                while m:
                    m -= 1
                    u, v = todo[m]
                    for p in range(max(u - 1, 0), min(u + 2, N)):
                        for q in range(max(v - 1, 0), min(v + 2, N)):
                            if n[k, p, q]:
                                size += n[k, p, q]
                                y += at[k, p, q, 0]
                                x += at[k, p, q, 1]
                                n[k, p, q] = 0
                                todo[m] = p, q
                                m += 1
                f[k, int(y / size * N / 210), int(x / size * N / 160)] = 1


class Atari:
    def __init__(self, name, B, gen, cells=21, colors=4, things=0):
        ALEInterface.setLoggerMode(LoggerMode.Error)
        self.B, self.gen, self.all, self.N, self.channels, self.things = B, gen, [], cells, colors, things
        for _ in range(B):
            ale = ALEInterface()
            ale.setInt("random_seed", int(torch.randint(0, 2 ** 30, (1,), generator=gen)))
            ale.setFloat("repeat_action_probability", 0.25)
            ale.loadROM(roms.get_rom_path(name))
            self.all.append(ale)
        self.acts = self.all[0].getMinimalActionSet()
        names = [a.name for a in self.acts]  # of each action: left or right, up or down, fire, each a number of its own
        self.sticks = [(("RIGHT" in v) + 2 * ("LEFT" in v), 3 + ("UP" in v) + 2 * ("DOWN" in v), 6 + ("FIRE" in v)) for v in names]
        self.actions, self.points, self.games = len(self.acts), np.zeros(B), [[] for _ in range(B)]
        seen = []
        for _ in range(LOOK):
            self.play(torch.randint(0, self.actions, (B,), generator=gen))
            seen.append(self.all[0].getScreen().copy())
        seen = np.stack(seen)
        flat = seen[::4].reshape(len(seen[::4]), -1)
        self.back = np.apply_along_axis(lambda v: np.bincount(v, minlength=256).argmax(), 0, flat).reshape(210, 160)
        colors, n = np.unique(seen[seen != self.back], return_counts=True)
        self.kind = np.full(256, self.channels - 1)  # the commonest colors have a channel each, all others share the last
        for k, c in enumerate(colors[n.argsort()[::-1]][:self.channels - 1]):
            self.kind[c] = k
        for ale in self.all:
            ale.reset_game()
        self.points[:], self.games = 0, [[] for _ in range(B)]

    def keep(self):
        self.kept = [ale.cloneState() for ale in self.all], self.points.copy(), [len(g) for g in self.games]

    def back_to(self):
        """Back to where it was at keep, as after a try in a copy of the game."""
        states, self.points, n = self.kept
        for ale, state in zip(self.all, states):
            ale.restoreState(state)
        self.games = [g[:k] for g, k in zip(self.games, n)]

    def blank(self):
        return torch.zeros(self.B, self.channels, self.N, self.N)

    def play(self, a):
        r = np.zeros(self.B)
        self.lost = np.zeros(self.B)
        for i, ale in enumerate(self.all):
            had = ale.lives()
            for _ in range(4):
                r[i] += ale.act(self.acts[int(a[i])])
            self.points[i] += r[i]
            self.lost[i] = ale.lives() < had
            if ale.game_over():
                self.games[i].append(self.points[i])
                self.points[i] = 0
                ale.reset_game()
        return r

    def see(self):
        f = np.zeros((self.B, self.channels, self.N, self.N), dtype=np.float32)
        for i, ale in enumerate(self.all):
            s = ale.getScreen()
            draw(s, self.back, self.kind, f[i], self.things)
        return torch.from_numpy(f)

    def step(self, a):
        r = self.play(a)
        return self.see(), torch.from_numpy(np.sign(r)).float()
