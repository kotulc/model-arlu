"""One module for circuits that predict, remember, and act: a population of small random circuits.

A population answers one or more questions about a stream of frames (C, H, W) of signals from -1
to +1; plain inputs are the channels of a one-pixel frame. Every step: `step(x, a)` gives the
answers for frame x under action a, then `correct(truth)` teaches every circuit what they should
have been. `ask(x)` gives the answers for every action without taking a step, to choose one.

- Cell: one bounded weighted sum, at every pixel with the same weights. A circuit is SIZE cells;
  cell 0 is its answer to its one question.
- Reads: patches of the channels now and one step ago, of the circuit's own last outputs, and of its
  other cells now. Channels: the frame, the last answers to all questions (as they should have
  been), and the answers of kept circuits.
- Learns: see `learn`. Errors below an eighth of the truth's typical jump (its largest change in a
  step) count as none. A cell hears the answer's error with the sign of the answer's weight on it,
  for what it does now and did `delay` steps ago.
- Renews: while a circuit is wrong and stuck (or has copies to build on), the hidden cell that its
  answer uses least starts anew.
- Population: answers like a cell that reads its circuits, the council: a weighted sum, bounded,
  corrected by its error. The circuit with the least recent error leads: where the truth is the
  population's own forecast, as for values, it should be the leader's (see `ask`).
- Grows: now and then the worst such circuit starts anew, unless it leads. A copy of the best is
  kept once it is good enough, frozen; it is heard too, and half of the circuits can read it.
"""
from collections import namedtuple

import numpy as np
from numba import njit


SIZE, FAR, PASSES, R = 12, 6, 4, 1.1  # cells, longest delay, settling passes, bound of the outputs
ETA = (0.35, 1.0)  # learning rates are drawn in between: problems want different ones
LOOSE = (0.8, 1.6)  # so are tolerances, as multiples of TOL
TOL = 0.125  # errors below this share of the truth's typical jump count as none
JUMP = 0.001  # rate at which each question's typical jump is followed
RECALL, SCALE = 0.75, 0.5  # share of cells with memory, spread of weights
GOOD = 0.0625  # squared error that counts as solved
FAINT = 0.02  # weights of the answer below this don't tell a cell its sign
YOUNG, RENEW, SELECT = 1000, 250, 300  # steps: until a cell is old; between renewals; selections
GRACE = 1500  # steps before a circuit can be replaced
STUCK = 0.8  # recent error over longer error; above this, a circuit hardly improves any more
TRUST = 0.1  # learning rate of the council: slower than any circuit
USE, QUICK, SLOW = 0.005, 0.01, 0.002  # rates: a cell's use; error to speak; error to be kept
PAST = FAR + 2  # steps remembered for learning

# One row per circuit (m); then weight sets (one per action, or only the first), cells, pixels.
# w, b, mask, ear, delay: weights, biases, wiring, random signs, delays
# born, use: age and use of cells; split: whether the circuit has weights per action
# z, now, memory: per remembered step, the outputs, and what was read of other cells and of memory
# after: the last outputs for the next step; x, did: channels and action per remembered step
# quick, slow: recent squared error per action; near: pixels of every patch; tol, eta: traits
Circuits = namedtuple("Circuits", "w b mask ear delay born use split z now memory after x did "
    "quick slow near tol eta")
STATE = ("z", "now", "memory", "after", "x", "did")  # what changes without learning
CIRCUIT = [k for k in Circuits._fields if k not in ("x", "did", "near")]  # one row per circuit


def create(M, channels, actions, shape, side, wrap):
    """M empty circuits on frames of a shape (H, W); their cells are still to be drawn."""
    (h, w), s, r = shape, side ** 2, side // 2
    n, P, T = s * 2 * (channels + SIZE), h * w, SIZE
    near = np.full((P, s), -1)  # the pixels of every patch; -1 past the edges
    for p in range(P):
        for k in range(s):
            y, x = p // w + k // side - r, p % w + k % side - r
            if wrap or (0 <= y < h and 0 <= x < w):
                near[p, k] = y % h * w + x % w
    return Circuits(w=np.zeros((M, actions, T, n)), b=np.zeros((M, actions, T)),
        mask=np.zeros((M, T, n), bool), ear=np.ones((M, T, s)), delay=np.zeros((M, T), int),
        born=np.zeros((M, T), int), use=np.zeros((M, T)), split=np.zeros(M, int),
        z=np.zeros((M, PAST, T, P)), now=np.zeros((M, PAST, T, P)),
        memory=np.zeros((M, PAST, T, P)), after=np.zeros((M, T, P)),
        x=np.zeros((PAST, channels, P)), did=np.zeros(PAST, int),
        quick=np.ones((M, actions)), slow=np.ones((M, actions)), near=near, tol=np.full(M, TOL),
        eta=np.ones(M))


@njit(cache=True)
def seeded(seed):
    """Seed the generator of the compiled code."""
    np.random.seed(seed)


@njit(cache=True)
def sprout(c, m, j, reads):
    """Cell j of circuit m starts anew; it may read the channels marked in `reads`."""
    C, s = len(reads), c.near.shape[1]
    recall = j == 0 or np.random.random() < RECALL
    for i in range(2 * (C + SIZE)):  # channels now, channels last, cells last, cells now
        if i < 2 * C:
            on = reads[i % C] and (i < C or recall)
        else:
            on = recall if i < 2 * C + SIZE else i != 2 * C + SIZE + j
        c.mask[m, j, i * s:(i + 1) * s] = on
    n = c.mask[m, j].sum()
    for a in range(c.w.shape[1]):
        for i in range(c.w.shape[3]):
            c.w[m, a, j, i] = np.random.standard_normal() * SCALE / np.sqrt(n) * c.mask[m, j, i]
    for k in range(s):
        c.ear[m, j, k] = 1.0 if np.random.random() < 0.5 else -1.0
    far = int(np.floor(1 - np.log2(max(np.random.random(), 1e-9))))  # 1 with chance 1/2, 2 with 1/4
    c.delay[m, j] = min(far, FAR) if j else 0
    c.b[m, :, j], c.use[m, j], c.born[m, j] = 0.0, 0.0, 0


@njit(cache=True)
def draw(c, m, reads, split):
    """Circuit m starts anew: a tolerance near TOL, weights per action by chance `split`."""
    for j in range(SIZE):
        sprout(c, m, j, reads)
    c.split[m] = np.random.random() < split
    c.eta[m] = ETA[0] * (ETA[1] / ETA[0]) ** np.random.random()
    c.tol[m] = TOL * np.random.uniform(*LOOSE)
    c.after[m], c.quick[m], c.slow[m] = 0.0, 1.0, 1.0


@njit(cache=True)
def gather(v, near, off, out, at):
    """Write patches of maps v (channels, pixels) into out (pixels, reads) from column `at`."""
    s = near.shape[1]
    for i in range(len(v)):
        for p in range(len(near)):
            for k in range(s):
                q = near[p, k]
                out[p, at + i * s + k] = v[i, q] if q >= 0 else off


@njit(cache=True, fastmath=True)
def dot(v, w):
    """Sum of v * w."""
    out = 0.0
    for i in range(len(v)):
        out += v[i] * w[i]
    return out


@njit(cache=True, fastmath=True)
def settle(c, m, x, last, memory, a, z, now):
    """Write the outputs of circuit m into z (cells, pixels), given channels x, the last ones, its
    memory, and action a; and what the cells read of each other into `now`."""
    C, s, P = len(x), c.near.shape[1], len(c.near)
    w, b, K = c.w[m, a * c.split[m]], c.b[m, a * c.split[m]], s * (2 * C + SIZE)
    r, still = np.empty((P, K + s * SIZE)), np.empty((P, SIZE))
    gather(x, c.near, -1.0, r, 0)
    gather(last, c.near, -1.0, r, s * C)
    gather(memory, c.near, -1.0, r, s * 2 * C)
    for p in range(P):
        for j in range(SIZE):
            still[p, j] = b[j] + dot(w[j, :K], r[p, :K])
    z[:] = 0.0
    for _ in range(PASSES):
        now[:] = z
        gather(now, c.near, -1.0, r, K)
        for p in range(P):
            for j in range(SIZE):
                v = still[p, j] + dot(w[j, K:], r[p, K:])
                z[j, p] = R * np.tanh(v / R)


@njit(cache=True)
def advance(c, m, t, a):
    """Circuit m answers the channels of step t under action a, and remembers its outputs."""
    h, C, s = t % PAST, c.x.shape[1], c.near.shape[1]
    c.memory[m, h] = c.after[m]
    settle(c, m, c.x[h], c.x[(t - 1) % PAST], c.memory[m, h], a, c.z[m, h], c.now[m, h])
    c.after[m] = c.z[m, h]
    w = c.w[m, a * c.split[m], 0]
    for j in range(SIZE):
        size = np.abs(w[s * (2 * C + j):s * (2 * C + j + 1)]).sum()
        size += np.abs(w[s * (2 * C + SIZE + j):s * (2 * C + SIZE + j + 1)]).sum()
        c.use[m, j] += USE * (size * np.abs(c.z[m, h, j]).mean() - c.use[m, j])
        c.born[m, j] += 1


@njit(cache=True, fastmath=True)
def learn(c, m, t, truth, jump):
    """Circuit m corrects step t toward the truth (pixels,), and remembers it where it was wrong:
    off by more than its tolerance times the truth's typical jump.

    The answer is corrected by its error, every hidden cell by the errors in its patch: with the
    sign of the answer's weight on what the cell does now, or did one step ago; with a random sign
    where that weight is about 0, and for longer delays. Normalized LMS, the mean over pixels."""
    h, C, s, P = t % PAST, c.x.shape[1], c.near.shape[1], len(c.near)
    a, n = c.did[h], c.w.shape[3]
    e = truth - c.z[m, h, 0]
    mean = (e * e).mean()
    c.quick[m, a] += QUICK * (mean - c.quick[m, a])
    c.slow[m, a] += SLOW * (mean - c.slow[m, a])
    wrong = np.abs(e) >= c.tol[m] * jump
    if not wrong.any():
        return
    out, r = c.w[m, a * c.split[m], 0].copy(), np.empty((P, n))
    for d in range(FAR + 1):
        late, ready = (t - d) % PAST, False
        for j in range(SIZE):
            if (d and c.delay[m, j] != d) or c.born[m, j] <= d:
                continue
            if not ready:  # what was read at that step
                gather(c.x[late], c.near, -1.0, r, 0)
                gather(c.x[(t - d - 1) % PAST], c.near, -1.0, r, s * C)
                gather(c.memory[m, late], c.near, -1.0, r, s * 2 * C)
                gather(c.now[m, late], c.near, -1.0, r, s * (2 * C + SIZE))
                ready = True
            k0 = c.did[late] * c.split[m]
            step, count, shift, mask = np.zeros(n), 0, 0.0, c.mask[m, j]
            at = s * (2 * C + (1 - d) * SIZE + j)  # the answer's weights on this cell
            for p in range(P):
                push = e[p] * wrong[p]
                if j:
                    push = 0.0
                    for k in range(s):
                        q = c.near[p, k]
                        if q >= 0 and wrong[q]:
                            v = out[at + s - 1 - k] if d < 2 else 0.0  # seen from there: mirrored
                            push += e[q] * (np.sign(v) if abs(v) > FAINT else c.ear[m, j, k])
                    push *= 1 - (c.z[m, late, j, p] / R) ** 2
                if push == 0.0:
                    continue
                read, size = r[p], 1.0
                for i in range(n):
                    size += mask[i] * read[i] * read[i]
                push *= c.eta[m] / size
                for i in range(n):
                    step[i] += push * read[i]
                shift += push
                count += 1
            if count:
                for i in range(n):
                    c.w[m, k0, j, i] += step[i] / count * mask[i]
                c.b[m, k0, j] += shift / count
    c.after[m, 0] = np.where(wrong, truth, c.after[m, 0])


@njit(cache=True)
def renew(c, m, reads):
    """The old hidden cell of circuit m that its answer uses least starts anew."""
    least = 0
    for j in range(1, SIZE):
        if c.born[m, j] > YOUNG and (not least or c.use[m, j] < c.use[m, least]):
            least = j
    if least:
        sprout(c, m, least, reads)
        C, s = len(reads), c.near.shape[1]
        for i in (2 * C + least, 2 * C + SIZE + least):
            c.w[m, :, :, i * s:(i + 1) * s] = 0.0


@njit(cache=True, fastmath=True)
def council(z, who, trust, bias):
    """Answers (questions, pixels) of cells that read the circuits' answers z (circuits, pixels)."""
    out = np.empty((len(bias), z.shape[1]))
    for q in range(len(bias)):
        out[q] = bias[q]
    for m in range(len(who)):
        if who[m] >= 0:
            out[who[m]] += trust[m] * z[m]
    return R * np.tanh(out / R)


@njit(cache=True, fastmath=True)
def learn_council(z, who, trust, bias, e):
    """Correct the council by its errors e (questions, pixels; 0 where they don't count): normalized
    LMS, the mean over the pixels that learn."""
    power = np.ones(e.shape)
    for m in range(len(who)):
        if who[m] >= 0:
            power[who[m]] += z[m] ** 2
    for q in range(len(bias)):
        push = TRUST * e[q] / power[q] / max((e[q] != 0).sum(), 1)
        bias[q] += push.sum()
        for m in np.flatnonzero(who == q):
            trust[m] += (push * z[m]).sum()


@njit(cache=True)
def leaders(c, who, Q):
    """The circuit with the least recent error for each question. `who`: the question of each
    circuit, -1 for unused room."""
    lead, least = np.zeros(Q, np.int64), np.full(Q, np.inf)
    for m in range(len(who)):
        error = c.quick[m].mean()
        if who[m] >= 0 and error < least[who[m]]:
            lead[who[m]], least[who[m]] = m, error
    return lead


@njit(cache=True)
def advance_all(c, t, a, M, kept):
    """Every circuit answers step t. Kept ones first, in order: later ones may read earlier ones."""
    c.did[t % PAST], room = a, len(c.w) - M
    for k in range(kept):
        advance(c, M + k, t, a)
        c.x[t % PAST, c.x.shape[1] - room + k] = c.z[M + k, t % PAST, 0]
    for m in range(M):
        advance(c, m, t, a)


@njit(cache=True)
def peek(c, t, x, a, M, kept):
    """Answers (circuits, pixels) all would give to channels x as step t."""
    room, P = len(c.w) - M, x.shape[1]
    out, z, now = np.zeros((M + room, P)), np.empty((SIZE, P)), np.empty((SIZE, P))
    for k in range(kept):
        settle(c, M + k, x, c.x[(t - 1) % PAST], c.after[M + k], a, z, now)
        out[M + k] = x[len(x) - room + k] = z[0]
    for m in range(M):
        settle(c, m, x, c.x[(t - 1) % PAST], c.after[m], a, z, now)
        out[m] = z[0]
    return out


@njit(cache=True)
def learn_all(c, t, truth, known, who, M, kept, jump):
    """Every learning circuit corrects step t, if the truth of its question is known; the recent
    error of kept ones is followed."""
    for m in range(M):
        if known[who[m]]:
            learn(c, m, t, truth[who[m]], jump[who[m]])
    for m in range(M, M + kept):
        if known[who[m]]:
            e, a = truth[who[m]] - c.z[m, t % PAST, 0], c.did[t % PAST]
            c.quick[m, a] += QUICK * ((e * e).mean() - c.quick[m, a])


class Population:
    """`circuits` learning circuits per question, and room for `room` kept ones.

    split: chance that a circuit has weights per action; 1 to choose by the answers.
    share: whether all read the last answers to all questions (by default if there are several)."""

    def __init__(self, shape, questions=1, actions=1, circuits=8, room=0, side=3, wrap=False,
            seed=0, split=0.5, share=None):
        self.shape, self.Q, self.A, self.M = shape, questions, actions, circuits * questions
        self.room, self.kept, self.time, self.split = room, 0, 0, split * (actions > 1)
        self.wrap = wrap
        self.share = questions > 1 if share is None else share
        self.own = shape[0] + questions * self.share  # channels but the copies
        self.c = create(self.M + room, self.own + room, actions, shape[1:], side, wrap)
        self.who = np.r_[np.repeat(np.arange(questions), circuits), np.full(room, -1)]
        seeded(seed)
        for m in range(self.M):
            draw(self.c, m, self.reads(m), self.split)
        self.lead, self.said = np.zeros(questions, int), np.zeros((questions, shape[1] * shape[2]))
        self.trust, self.bias = (self.who >= 0) / circuits, np.zeros(questions)
        self.truth, self.jump = None, np.full(questions, 2.0)  # the last truths; typical jump

    def reads(self, m):
        """Channels that new cells of circuit m may read: every other circuit reads the copies."""
        return np.arange(self.own + self.room) < self.own + self.kept * (m % 2 == 0)

    def channels(self, x, out):
        """Write the channels for frame x into out; those of the kept circuits come later."""
        C = self.shape[0]
        out[:C], out[C:] = np.asarray(x).reshape(C, -1), 0.0
        if self.share:
            out[self.own - self.Q:self.own] = self.said
        return out

    def step(self, x, a=0):
        """Answers (questions, H, W) to frame x under action a."""
        t, self.time = self.time, self.time + 1
        self.channels(x, self.c.x[t % PAST])
        advance_all(self.c, t, a, self.M, self.kept)
        self.lead = leaders(self.c, self.who, self.Q)
        self.said = council(self.c.z[:, t % PAST, 0], self.who, self.trust, self.bias)
        return self.said.reshape(self.Q, *self.shape[1:])

    def ask(self, x):
        """Answers (actions, questions, H, W) to frame x under every action, to choose one; and
        those of the leaders, to forecast with: a council following its own forecast goes astray."""
        lead, x = leaders(self.c, self.who, self.Q), self.channels(x, np.empty(self.c.x.shape[1:]))
        z = [peek(self.c, self.time, x, a, self.M, self.kept) for a in range(self.A)]
        answers = [council(v, self.who, self.trust, self.bias) for v in z]
        return [np.stack(v).reshape(self.A, self.Q, *self.shape[1:])
            for v in (answers, [v[lead] for v in z])]

    def correct(self, truth, known=None):
        """Learn what the last answers should have been: truth (questions, H, W), where known."""
        truth = np.asarray(truth, float).reshape(self.Q, -1)
        known = np.ones(self.Q, bool) if known is None else np.asarray(known)
        self.follow(truth, known)
        e, t = truth - self.said, self.time - 1
        wrong = (np.abs(e) >= TOL * self.jump[:, None]) & known[:, None]
        learn_council(self.c.z[:, t % PAST, 0], self.who, self.trust, self.bias, e * wrong)
        learn_all(self.c, t, truth, known, self.who, self.M, self.kept, self.jump)
        self.said = np.where(wrong, truth, self.said)
        self.select()

    def select(self):
        """Now and then: renew cells of circuits that may grow, keep copies, replace."""
        if self.time % RENEW == 0:
            for m in np.flatnonzero(self.growing()):
                renew(self.c, m, self.reads(m))
        if self.time % SELECT == 0:
            self.keep()
            self.replace()

    def follow(self, truth, known):
        """Follow the typical jump of each question's truth: its largest change in a step, where it
        changes; the largest, so that noise in the truth doesn't make it small."""
        if self.truth is not None:
            jump = np.abs(truth - self.truth).max(1)
            self.jump += JUMP * (known & (jump > 0)) * (jump - self.jump)
        last = truth if self.truth is None else self.truth
        self.truth = np.where(known[:, None], truth, last)

    def growing(self):
        """Which learning circuits may change: those still wrong, and either stuck or with copies to
        build on. Others are left to learn."""
        quick, slow = (v[:self.M].mean(1) for v in (self.c.quick, self.c.slow))
        return (quick > GOOD) & ((quick >= STUCK * slow) | (self.kept > 0))

    def keep(self):
        """Per question: a frozen copy of the best circuit, if it is good and no copy is now."""
        c = self.c
        quick, slow = c.quick.mean(1), c.slow.mean(1)
        for q in range(self.Q):
            mine = np.flatnonzero(self.who[:self.M] == q)
            copies = self.M + np.flatnonzero(self.who[self.M:] == q)
            best = mine[slow[mine].argmin()]
            if self.kept < self.room and slow[best] < GOOD and not (quick[copies] < GOOD).any():
                to = self.M + self.kept
                for name in CIRCUIT:
                    getattr(c, name)[to] = getattr(c, name)[best]
                self.who[to], self.kept = q, self.kept + 1

    def replace(self):
        """Per question: the worst old circuit that may grow starts anew, unless it leads."""
        old = self.growing() & (self.c.born[:self.M, 0] > GRACE)
        error = np.where(old, self.c.quick[:self.M].mean(1), 0.0)
        error[self.lead[self.lead < self.M]] = 0.0
        for q in range(self.Q):
            m = np.where(self.who[:self.M] == q, error, 0.0).argmax()
            if error[m]:
                draw(self.c, m, self.reads(m), self.split)

    def twin(self, rest=False):
        """A copy whose steps leave this population alone: to imagine what follows or, with an empty
        memory, for tests. It isn't meant to learn."""
        twin = object.__new__(Population)
        twin.__dict__ = dict(self.__dict__)
        twin.c = self.c._replace(use=self.c.use.copy(), born=self.c.born.copy(),
            **{k: getattr(self.c, k) * (not rest) for k in STATE})
        twin.said = self.said * (not rest)
        return twin
