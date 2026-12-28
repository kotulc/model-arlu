"""Atari games as frames of zeros and ones, for quick.py: the screen has 21 x 21 cells, and one is on in a channel if it shows that color where
the still background doesn't, on one of the last two frames (things may flicker). Background and colors come from a first stretch of random play.
A move is held for 4 frames; with sticky, the emulator repeats the last one that often instead. Games start after up to 30 idle steps.
Rewards count as -1, 0 or +1; `lost` tells who lost a life. Needs ale-py (the emulator and its games)."""
import numpy as np
import torch
from ale_py import ALEInterface, LoggerMode, roms
from numba import njit

LOOK = 600  # steps of random play


@njit(cache=True)
def draw(s, back, kind, f):
    """Switches on the cells (K, N, N) where the screen s differs from the background."""
    N = f.shape[1]
    for y in range(210):
        for x in range(160):
            if s[y, x] != back[y, x]:
                f[kind[s[y, x]], y * N // 210, x * N // 160] = 1


class Atari:
    def __init__(self, name, B, gen, cells=21, colors=4, sticky=0.0):
        ALEInterface.setLoggerMode(LoggerMode.Error)
        self.B, self.gen, self.all, self.N, self.channels = B, gen, [], cells, colors
        for _ in range(B):
            ale = ALEInterface()
            ale.setInt("random_seed", int(torch.randint(0, 2 ** 30, (1,), generator=gen)))
            ale.setFloat("repeat_action_probability", sticky)
            ale.loadROM(roms.get_rom_path(name))
            self.all.append(ale)
        self.acts = self.all[0].getMinimalActionSet()
        self.actions, self.points, self.games = len(self.acts), np.zeros(B), [[] for _ in range(B)]
        self.before = [ale.getScreen().copy() for ale in self.all]
        seen = []
        for _ in range(LOOK):
            self.play(torch.randint(0, self.actions, (B,), generator=gen))
            seen.append(self.all[0].getScreen().copy())
        seen = np.stack(seen)
        self.back = np.apply_along_axis(lambda v: np.bincount(v, minlength=256).argmax(), 0, seen[::4].reshape(len(seen[::4]), -1)).reshape(210, 160)
        colors, n = np.unique(seen[seen != self.back], return_counts=True)
        self.kind = np.full(256, self.channels - 1)  # the commonest colors have a channel each, all others share the last
        for k, c in enumerate(colors[n.argsort()[::-1]][:self.channels - 1]):
            self.kind[c] = k
        self.restart()

    def restart(self):
        """New games for all, and none counted so far."""
        self.points, self.games = np.zeros(self.B), [[] for _ in range(self.B)]
        for ale in self.all:
            self.begin(ale)

    def begin(self, ale):
        ale.reset_game()
        for _ in range(4 * int(torch.randint(0, 8, (1,), generator=self.gen))):
            ale.act(0)

    def blank(self):
        return torch.zeros(self.B, self.channels, self.N, self.N)

    def play(self, a):
        r, self.lost = np.zeros(self.B), np.zeros(self.B, bool)
        for i, ale in enumerate(self.all):
            had = ale.lives()
            for k in range(4):
                if k == 3:
                    ale.getScreen(self.before[i])
                r[i] += ale.act(self.acts[int(a[i])])
            self.points[i] += r[i]
            self.lost[i] = ale.lives() < had or ale.game_over()
            if ale.game_over():
                self.games[i].append(self.points[i])
                self.points[i] = 0
                self.begin(ale)
        return r

    def see(self):
        f = np.zeros((self.B, self.channels, self.N, self.N), dtype=np.float32)
        for i, ale in enumerate(self.all):
            draw(ale.getScreen(), self.back, self.kind, f[i])
            draw(self.before[i], self.back, self.kind, f[i])
        return torch.from_numpy(f)

    def step(self, a):
        r = self.play(a)
        return self.see(), torch.from_numpy(np.sign(r)).float()
