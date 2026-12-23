"""Match: nodes of a graph answer by weighing what their neighbors hold and what they last said, by content. One local
rule for looking things up in several steps and for naming papers by their citations.
Each round, node i compares all it holds with all each neighbor j holds: score = x_i . look . x_j, share a = softmax over j.
What j holds and last said suggests an answer, s_j = softmax([x_j, said_j] . take); i says the sum of a_j s_j. The same
weights serve every round. Where the world shows the answer, j earns the credit h_j = a_j s_j[y] / said_i[y]: look learns from
h - a, take from h times the error of s_j. No error passes to an earlier round or to another node's answer.
Learning draws 1 to --rounds rounds at a time, so nodes learn to answer and to use answers.
Tasks: chain (the value k nexts away, learned at 1 and 2, scored at 1 to 8; depth.py), noisy (the same with noisy directions
as keys; noisy.py), cora (topics from 20 labeled papers each). Controls: --deaf 1 (no reading of answers), --even 1 (no look).
Usage: python match.py chain|noisy|cora [--rounds K] [--rate R] ..."""
import argparse
import json
import time

import torch
from torch.nn.functional import normalize, one_hot

import cora
import depth
import noisy


class Match:
    """The rule for nodes with D inputs and Y answers on edges src -> dst (src looks at dst)."""

    def __init__(self, args, D, Y, src, dst, seed):
        self.args, self.Y, self.src, self.dst = args, Y, src, dst
        self.gen = torch.Generator(args.device).manual_seed(seed)
        draw = lambda *s: 0.01 * torch.randn(*s, generator=self.gen, device=args.device)
        self.look, self.take = draw(D, D) * (1 - args.even), draw(D + Y, Y)

    def say(self, x, rounds):
        """x (R, N, D) -> what every node says after the last round (R, N, Y), and the tape for learning."""
        R, N, _ = x.shape
        score = ((x @ self.look)[:, self.src] * x[:, self.dst]).sum(2)
        top = score.new_full((R, N), -1e9).scatter_reduce(1, self.src.expand_as(score), score, "amax")
        share = (score - top[:, self.src]).exp()
        share = share / share.new_zeros(R, N).index_add_(1, self.src, share)[:, self.src]
        said = x.new_zeros(R, N, self.Y)
        for _ in range(rounds):
            heard = said * (1 - self.args.deaf)
            tips = (torch.cat([x, heard], 2) @ self.take).softmax(2)
            said = torch.zeros_like(said).index_add_(1, self.src, share[:, :, None] * tips[:, self.dst])
        return said, (x, heard, share, tips)

    def learn(self, said, tape, asked, y):
        """asked (R, N): 1 where the world shows the answer y (R, N)."""
        (x, heard, share, tips), src, dst = tape, self.src, self.dst
        pick = lambda p: p.gather(2, y[:, src, None])[..., 0]
        credit = share * pick(tips[:, dst]) / (pick(said[:, src]) + 1e-6)
        use = asked[:, src] / asked.sum()
        if not self.args.even:
            back = torch.zeros_like(x).index_add_(1, src, (use * (credit - share))[:, :, None] * x[:, dst])
            self.look += self.args.rate * (x.transpose(1, 2) @ back).sum(0)
        miss = (use * credit)[:, :, None] * (one_hot(y, self.Y)[:, src] - tips[:, dst])
        miss = torch.zeros_like(tips).index_add_(1, dst, miss)
        self.take += self.args.rate * (torch.cat([x, heard], 2).transpose(1, 2) @ miss).sum(0)

    def rounds(self):
        """How many rounds to learn from this time."""
        return 1 + torch.randint(self.args.rounds, (1,), generator=self.gen, device=self.args.device).item()


def run_chain(args, seed):
    """Share right at depths 1 to 8, on 1000 fresh examples."""
    n, gen = depth.N, torch.Generator().manual_seed(seed)
    if args.task == "noisy":
        opts = argparse.Namespace(dims=16, extra=0, fold=0)
        world = torch.linalg.qr(torch.randn(16, 16, generator=gen))[0], None
        draw = lambda R, deep: noisy.draw(opts, world, args.noise, R, deep, gen)[:2]
    else:
        draw = lambda R, deep: depth.draw(R, deep, gen)
    src, dst = torch.ones(n + 1, n + 1).nonzero(as_tuple=True)
    model = Match(args, draw(1, 1)[0].shape[2], depth.VALUES, src, dst, seed)
    asked = one_hot(torch.full((16,), n), n + 1).float()  # only the last node is told
    for _ in range(args.steps):
        k = model.rounds()
        x, Y = draw(16, k)
        model.learn(*model.say(x, k), asked, Y[:, -1:].expand(-1, n + 1))
    x, Y = draw(1000, 8)
    return [(model.say(x, k + 1)[0][:, n].argmax(1) == Y[:, k]).float().mean().item() for k in range(8)]


def run_cora(args, seed):
    """Test accuracy after --rounds rounds."""
    words, topic, link = cora.load(args.device)
    train, test = cora.split(topic, args.split)
    loops = torch.arange(len(words), device=args.device).expand(2, -1)
    x = normalize(words, dim=1)[None]
    model = Match(args, x.shape[2], int(topic.max()) + 1, *torch.cat([link, loops], 1), seed)
    for _ in range(args.passes):
        for i in train[torch.randperm(len(train), generator=model.gen, device=args.device)].split(8):
            asked = torch.zeros(1, len(topic), device=args.device).index_fill_(1, i, 1)
            model.learn(*model.say(x, model.rounds()), asked, topic[None])
    return [(model.say(x, args.rounds)[0][0].argmax(1) == topic)[test].float().mean().item()]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("task", choices=["chain", "noisy", "cora"])
    p.add_argument("--rounds", type=int, default=2, help="most rounds while learning")
    p.add_argument("--rate", type=float, default=5.0, help="step size; 20 is too much")
    p.add_argument("--deaf", type=int, default=0, help="nodes don't read last answers (0 / 1)")
    p.add_argument("--even", type=int, default=0, help="all neighbors weigh the same (0 / 1)")
    p.add_argument("--noise", type=float, default=0.5, help="noisy: noise on the keys against their size")
    p.add_argument("--steps", type=int, default=1000, help="chain, noisy: batches of 16")
    p.add_argument("--passes", type=int, default=12, help="cora: times through the labeled papers")
    p.add_argument("--split", type=int, default=0, help="cora: seed of the labeled / test split")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="")
    args, start = p.parse_args(), time.time()
    args.device = args.device or ("cuda" if args.task == "cora" and torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    out = [(run_cora if args.task == "cora" else run_chain)(args, args.seed + s) for s in range(args.seeds)]
    row = dict(acc=round(sum(min(v) for v in out) / len(out), 3), each=[[round(a, 3) for a in v] for v in out])
    print(json.dumps(dict(domain=args.task, kind="match", **row, seconds=round(time.time() - start))), flush=True)


if __name__ == "__main__":
    main()
