"""The forecast-taught match has its own weights, used only if it forecasts a node's hidden half better than even weights (2 standard errors)."""
import sys, time, argparse, torch; sys.path.insert(0, "scripts")
import cora, depth, noisy
from torch.nn.functional import normalize, one_hot
from match import Match
class Pay(Match):
    def setup(self, pace, asks=64):
        D = self.look.shape[0]; self.pace, self.asks, self.own, self.gain = pace, asks, torch.zeros(D, D, device=self.look.device), torch.zeros(3, device=self.look.device)
        self.answers = self.look; return self
    def pays(self):
        n, s, q = self.gain.tolist()
        return n > 1 and s / n > 2 * ((q / n - (s / n) ** 2) / n) ** 0.5
    def say(self, x, rounds):
        self.look = self.answers + self.own * self.pays(); return super().say(x, rounds)
    def learn(self, said, tape, asked, y):
        self.look = torch.zeros_like(self.answers); super().learn(said, tape, asked, y)  # the change alone
        self.answers = self.answers + self.look
    def foresee(self, x, src, dst):
        """x (N, D) >= 0, all nodes of all runs; src -> dst without self loops."""
        N, D = x.shape; d = x.device
        pick = torch.randperm(N, generator=self.gen, device=d)[:self.asks]; n = len(pick)
        hide = torch.rand(n, D, generator=self.gen, device=d) < 0.5
        place = torch.full((N,), -1, device=d); place[pick] = torch.arange(n, device=d)
        e = (place[src] >= 0).nonzero()[:, 0]; s, t = place[src[e]], dst[e]
        share = lambda v: v / v.sum(1, keepdim=True).clamp(min=1e-6)
        mine, goal, held = normalize(x[pick] * ~hide, dim=1), share(x[pick] * hide), normalize(x, dim=1)[t]
        tips = 0.8 * share(x)[t] + 0.2 * share(x).mean(0)
        score = ((mine @ self.own)[s] * held).sum(1)
        top = score.new_full((n,), -1e9).scatter_reduce(0, s, score, "amax"); a = (score - top[s]).exp()
        a = a / a.new_zeros(n).index_add_(0, s, a)[s]; even = 1 / torch.bincount(s, minlength=n).clamp(min=1).float()[s]
        guess = lambda w: torch.zeros(n, D, device=d).index_add_(0, s, w[:, None] * tips)
        said, plain = guess(a), guess(even)
        diff = (goal * ((said + 1e-9).log() - (plain + 1e-9).log())).sum(1)[(goal.sum(1) > 0) & (plain.sum(1) > 0)]
        self.gain = 0.98 * self.gain + torch.stack([torch.tensor(float(len(diff)), device=d), diff.sum(), diff.pow(2).sum()])
        credit = a * (tips * (goal / (said + 1e-9))[s]).sum(1) - a * goal.sum(1)[s]
        step = mine.T @ torch.zeros(n, D, device=d).index_add_(0, s, credit[:, None] * held)
        self.own += self.pace * step / (mine.pow(2).sum(0)[:, None] + 1)
A = lambda dev: argparse.Namespace(device=dev, even=0, deaf=0, rate=5.0, rounds=2)
def run_cora(split, wrong, pace):
    d = "cuda"; words, topic, link = cora.load(d); train, test = cora.split(topic, split); N = len(words)
    g = torch.Generator().manual_seed(split); more = torch.randint(0, N, (2, int(wrong * link.shape[1] / 2)), generator=g).to(d); more = more[:, more[0] != more[1]]
    link = torch.cat([link, more, more.flip(0)], 1); loops = torch.arange(N, device=d).expand(2, -1); x = normalize(words, dim=1)[None]
    m = Pay(A(d), x.shape[2], 7, *torch.cat([link, loops], 1), split).setup(pace)
    for _ in range(12):
        for i in train[torch.randperm(len(train), generator=m.gen, device=d)].split(8):
            m.foresee(words, *link); m.learn(*m.say(x, m.rounds()), torch.zeros(1, N, device=d).index_fill_(1, i, 1), topic[None])
    return round((m.say(x, 2)[0][0].argmax(1) == topic)[test].float().mean().item(), 3), bool(m.pays())
def run_chain(task, seed, pace, steps=1000):
    n, gen = depth.N, torch.Generator().manual_seed(seed)
    if task == "noisy":
        o = argparse.Namespace(dims=16, extra=0, fold=0); w = torch.linalg.qr(torch.randn(16, 16, generator=gen))[0], None; draw = lambda R, k: noisy.draw(o, w, 0.5, R, k, gen)[:2]
    else: draw = lambda R, k: depth.draw(R, k, gen)
    src, dst = torch.ones(n + 1, n + 1).nonzero(as_tuple=True); m = Pay(A("cpu"), draw(1, 1)[0].shape[2], depth.VALUES, src, dst, seed).setup(pace)
    asked = one_hot(torch.full((16,), n), n + 1).float(); off = torch.arange(16)[:, None] * (n + 1); far = src != dst; used = 0
    fs, ft = (src[far] + off).flatten(), (dst[far] + off).flatten()
    for _ in range(steps):
        k = m.rounds(); x, Y = draw(16, k); m.foresee(x.reshape(-1, x.shape[2]).clamp(min=0), fs, ft); used += m.pays()
        m.learn(*m.say(x, k), asked, Y[:, -1:].expand(-1, n + 1))
    x, Y = draw(1000, 8); return round(min((m.say(x, k + 1)[0][:, n].argmax(1) == Y[:, k]).float().mean().item() for k in range(8)), 3), used
with torch.no_grad():
    for line in sys.argv[1:]:
        task, a, b, pace = line.split(","); t = time.time()
        torch.set_num_threads(1)
        print(line, [run_cora(int(s), float(b), float(pace)) if task == "cora" else run_chain(task, int(s), float(pace)) for s in a.split("+")], round(time.time() - t), flush=True)
