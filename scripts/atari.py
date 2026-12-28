"""Atari games as frames of zeros and ones, for core.py: a cell of 10 x 8 pixels is on in a channel if it shows that color where the
still background doesn't. Background and colors come from a first stretch of random play. An action is held for 4 frames, and the
emulator repeats the last one a quarter of the time, so games can't be learned by heart. Rewards count as -1, 0 or +1.
Needs ale-py (the emulator and its games)."""
import numpy as np
import torch
from ale_py import ALEInterface, LoggerMode, roms

N, LOOK = 21, 600  # cells a side; steps of random play


class Atari:
    channels = 4

    def __init__(self, name, B, gen):
        ALEInterface.setLoggerMode(LoggerMode.Error)
        self.B, self.gen, self.all = B, gen, []
        for _ in range(B):
            ale = ALEInterface()
            ale.setInt("random_seed", int(torch.randint(0, 2 ** 30, (1,), generator=gen)))
            ale.setFloat("repeat_action_probability", 0.25)
            ale.loadROM(roms.get_rom_path(name))
            self.all.append(ale)
        self.acts = self.all[0].getMinimalActionSet()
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

    def blank(self):
        return torch.zeros(self.B, self.channels, N, N)

    def play(self, a):
        r = np.zeros(self.B)
        for i, ale in enumerate(self.all):
            for _ in range(4):
                r[i] += ale.act(self.acts[int(a[i])])
            self.points[i] += r[i]
            if ale.game_over():
                self.games[i].append(self.points[i])
                self.points[i] = 0
                ale.reset_game()
        return r

    def see(self):
        f = np.zeros((self.B, self.channels, N, N), dtype=np.float32)
        for i, ale in enumerate(self.all):
            s = ale.getScreen()
            y, x = (s != self.back).nonzero()
            f[i, self.kind[s[y, x]], y // 10, x // 8] = 1
        return torch.from_numpy(f)

    def step(self, a):
        r = self.play(a)
        return self.see(), torch.from_numpy(np.sign(r)).float()
