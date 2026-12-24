"""Joint rule: the match learns from answers (labels), from forecasting the node's own hidden half (own), or both."""
import sys, time, argparse; sys.path.insert(0, "scripts")
import torch, cora, depth, noisy
from torch.nn.functional import normalize, one_hot
from match import Match
D_ = "cuda" if torch.cuda.is_available() else "cpu"

class Own(Match):
    """Adds the forecast lesson. scale: 'plain' (rate / askers) or 'use' (each input's step divided by its activity)."""
    def setup(self, x, teach, scale, pace, asks):
        self.teach, self.scale, self.pace, self.asks = teach, scale, pace, asks
        self.plain = x / x.sum(2, keepdim=True).clamp(min=1e-6); self.common = self.plain.mean((0, 1))
        return self
    def shares(self, x_ask, x, use=None):
        score = ((x_ask @ self.look)[:, self.src] * x[:, self.dst]).sum(2)
        top = score.new_full((len(x), x.shape[1]), -1e9).scatter_reduce(1, self.src.expand_as(score), score, "amax")
        s = (score - top[:, self.src]).exp()
        return s / s.new_zeros(len(x), x.shape[1]).index_add_(1, self.src, s)[:, self.src]
    def foresee(self, x, words):
        """x (1, N, D) as compared, words (1, N, D) as counted. Nodes don't read themselves."""
        R, N, D = x.shape
        pick = torch.randperm(N, generator=self.gen, device=x.device)[:self.asks]
        hide = torch.rand(len(pick), D, generator=self.gen, device=x.device) < 0.5
        place = torch.full((N,), -1, device=x.device); place[pick] = torch.arange(len(pick), device=x.device)
        e = ((place[self.src] >= 0) & (self.src != self.dst)).nonzero()[:, 0]
        s, d, n = place[self.src[e]], self.dst[e], len(pick)
        mine, goal = normalize(words[0, pick] * ~hide, dim=1), words[0, pick] * hide
        goal = goal / goal.sum(1, keepdim=True).clamp(min=1)
        score = ((mine @ self.look)[s] * x[0, d]).sum(1)
        top = score.new_full((n,), -1e9).scatter_reduce(0, s, score, "amax"); a = (score - top[s]).exp()
        a = a / a.new_zeros(n).index_add_(0, s, a)[s]
        tips = 0.8 * self.plain[0, d] + 0.2 * self.common
        said = torch.zeros(n, D, device=x.device).index_add_(0, s, a[:, None] * tips)
        credit = a * (tips * (goal / (said + 1e-9))[s]).sum(1) - a * goal.sum(1)[s]
        back = torch.zeros(n, D, device=x.device).index_add_(0, s, credit[:, None] * x[0, d])
        step = mine.T @ back
        self.look += self.pace * (step / n if self.scale == "plain" else step / (mine.pow(2).sum(0)[:, None] + 1))
    def learn(self, said, tape, asked, y):
        keep = self.look.clone()
        super().learn(said, tape, asked, y)
        if self.teach == "own": self.look = keep

def corarun(split, wrong, teach, scale, pace, per=1, warm=0, passes=12):
    a = argparse.Namespace(device=D_, even=int(teach == "even"), deaf=0, rate=5.0, rounds=2)
    words, topic, link = cora.load(D_); train, test = cora.split(topic, split); N, true = len(words), link.shape[1]
    g = torch.Generator().manual_seed(split)
    more = torch.randint(0, N, (2, int(wrong * true / 2)), generator=g).to(D_); more = more[:, more[0] != more[1]]
    link = torch.cat([link, more, more.flip(0)], 1); loops = torch.arange(N, device=D_).expand(2, -1)
    x = normalize(words, dim=1)[None]
    m = Own(a, x.shape[2], 7, *torch.cat([link, loops], 1), split).setup(words[None], teach, scale, pace, 64)
    if teach in ("own", "both"):
        m.look *= 0
        for _ in range(warm): m.foresee(x, words[None])
    for _ in range(passes):
        for i in train[torch.randperm(len(train), generator=m.gen, device=D_)].split(8):
            asked = torch.zeros(1, N, device=D_).index_fill_(1, i, 1)
            if teach in ("own", "both"):
                for _ in range(per): m.foresee(x, words[None])
            m.learn(*m.say(x, m.rounds()), asked, topic[None])
    share = m.shares(x, x)[0]
    return (m.say(x, 2)[0][0].argmax(1) == topic)[test].float().mean().item(), (share[:true].sum() / share[:link.shape[1]].sum()).item()

if __name__ == "__main__":
    with torch.no_grad():
        for line in sys.argv[1:]:
            teach, scale, pace, per, warm, wrong, splits = line.split(",")
            t = time.time(); r = [corarun(int(s), float(wrong), teach, scale, float(pace), int(per), int(warm)) for s in splits.split("+")]
            print(line, "acc", [round(v[0], 3) for v in r], "true", [round(v[1], 2) for v in r], round(time.time() - t), flush=True)
