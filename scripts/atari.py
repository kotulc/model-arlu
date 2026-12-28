"""Atari games as frames of zeros and ones, for quick.py: the screen has 21 x 21 cells, and one is on in a channel if it shows that color where
the still background doesn't, on one of the last two frames (things may flicker). Background and colors come from a first stretch of random play.
A move is held for 4 frames; with sticky, the emulator repeats the last one that often instead. Games start after up to 30 idle steps.
Rewards count as -1, 0 or +1; `lost` tells who lost a life. Needs ale-py (the emulator and its games)."""
import numpy as np
import torch
from ale_py import ALEInterface, LoggerMode, roms
from numba import njit

LOOK = 600  # steps of random play
GAMES = dict(  # points a game: random play, a person, the deep Q-learner DER and SPR after 100,000 steps (table 4 of arxiv.org/abs/2007.05929)
    Alien=(227.8, 7127.7, 739.9, 801.5), Amidar=(5.8, 1719.5, 188.6, 176.3), Assault=(222.4, 742, 431.2, 571),
    Asterix=(210, 8503.3, 470.8, 977.8), BankHeist=(14.2, 753.1, 51, 380.9), BattleZone=(2360, 37187.5, 10124.6, 16651),
    Boxing=(0.1, 12.1, 0.2, 35.8), Breakout=(1.7, 30.5, 1.9, 17.1), ChopperCommand=(811, 7387.8, 861.8, 974.8),
    CrazyClimber=(10780.5, 35829.4, 16185.3, 42923.6), DemonAttack=(152.1, 1971, 508, 545.2), Freeway=(0, 29.6, 27.9, 24.4),
    Frostbite=(65.2, 4334.7, 866.8, 1821.5), Gopher=(257.6, 2412.5, 349.5, 715.2), Hero=(1027, 30826.4, 6857, 7019.2),
    Jamesbond=(29, 302.8, 301.6, 365.4), Kangaroo=(52, 3035, 779.3, 3276.4), Krull=(1598, 2665.5, 2851.5, 3688.9),
    KungFuMaster=(258.5, 22736.3, 14346.1, 13192.7), MsPacman=(307.3, 6951.6, 1204.1, 1313.2), Pong=(-20.7, 14.6, -19.3, -5.9),
    PrivateEye=(24.9, 69571.3, 97.8, 124), Qbert=(163.9, 13455, 1152.9, 669.1), RoadRunner=(11.5, 7845, 9600, 14220.5),
    Seaquest=(68.4, 42054.7, 354.1, 583.1), UpNDown=(533.4, 11693.2, 2877.4, 28138.5))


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
