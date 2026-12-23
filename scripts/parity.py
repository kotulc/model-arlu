"""Check that copies of the models agree: the browser ports in site/components with Python (the
current cell, circuits, the flow medium, the archived v3 neuron), and circuits on the GPU with those
on the CPU.

Usage: python scripts/parity.py
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import flow  # noqa: E402
from crowd import BOUNDS  # noqa: E402
from scenes import Scene  # noqa: E402

from arlu import stimuli  # noqa: E402
from arlu.circuit import FAR, PAST, SIZE, Population  # noqa: E402
from arlu.grid import Grids  # noqa: E402
from arlu.model import Params  # noqa: E402
from arlu.simulate import run  # noqa: E402

# The cell dashboard still shows the pools' cell, now archived: load it from there
_spec = importlib.util.spec_from_file_location("layer", ROOT / "archive" / "arlu" / "layer.py")
_layer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_layer)
EstimatorLayer = _layer.EstimatorLayer


V3 = """
import { DEFAULTS, SETTINGS, simulate } from '%s'
const { blocks, overrides } = input
const r = simulate({ ...DEFAULTS, ...overrides }, blocks, { w0: 0.5, spread: 0 })
const last = k => Array.from(r[k].subarray((r.n - 1) * 100))
output({ DEFAULTS, SETTINGS, stride: r.stride, R: Array.from(r.R),
  v: Array.from(r.v), y: Array.from(r.y), d: Array.from(r.d), w: last('w'),
  u: last('u') })
"""
CELL = """
import { DEFAULTS, rest, step } from '%s'
const s = rest(input.X[0].length)
const out = input.X.map((x, i) => step(s, x, input.T[i], DEFAULTS, input.learn[i]))
output({ z: out.map(o => o.z), a: out.map(o => o.a), w: Array.from(s.w), b: s.b, v: s.v })
"""
CIRCUIT = """
import { BOUNDS, learn, restart } from '%s'
const { C, SIZE, X, T, circuits } = input, wide = 2 * C + 2 * SIZE
output({ BOUNDS, runs: circuits.map(({ w, mask, ear, delay, traits }) => {
  const size = traits.size, n = 2 * C + 2 * size
  const pick = a => Float64Array.from({ length: size * n }, (_, k) => {
    const i = k %% n
    return a[Math.floor(k / n) * wide + (i < 2 * C + size ? i : i + SIZE - size)]
  })
  const c = restart({ C, T: size, n, traits, w: pick(w), mask: pick(mask),
    b: new Float64Array(size), ear, delay })
  return { z: X.map((x, t) => learn(c, x, T[t])[0]), quick: c.quick }
}) })
"""
FLOW = """
import { create, see, start, step } from '%s'
const { spec, n, frames, blind } = input, m = create(spec, n)
let mem = start(m, frames[0]), out = frames[0], outs = []
frames.forEach((x, t) => {
  mem = see(m, mem, blind[t] ? out.map(v => Math.min(Math.max(v, 0), 1)) : Float32Array.from(x))
  const r = step(m, mem)
  mem = r.mem
  out = r.out
  outs.push({ out: Array.from(r.out), codes: r.wins.map(w => Array.from(w)) })
})
output(outs)
"""

# Deterministic v3 protocols; noise uses different random generators on each side
BLOCK = {"duration": 2.0, "period": 10.0, "amplitude": 1.0}
PROTOCOLS = {p: [{"pattern": p, "length": 300, **BLOCK}]
    for p in ("off", "flash", "top", "loom", "bar", "dot")}
PROTOCOLS["cycle"] = [{"pattern": "cycle", "length": 40, **BLOCK}]  # stops before noise
PROTOCOLS["contradiction"] = [{"pattern": "flash", "length": 200, **BLOCK, "onset": 1.5},
    {"pattern": "flash", "length": 200, **BLOCK, "onset": 6.5},
    {"pattern": "off", "length": 100, **BLOCK}]
CELLS = {"default": {}, "pacemaker": {"b": 1.1}}  # parameter overrides


def node(module, code, data):
    """Run code on `input` data against a browser module under Node; returns what it outputs."""
    url = (ROOT / "site" / "components" / module).as_uri()
    code = code % url + "function output(v) { console.log(JSON.stringify(v)) }"
    head = "import fs from 'node:fs'\nconst input = JSON.parse(fs.readFileSync(0, 'utf8'))\n"
    out = subprocess.run(["node", "--input-type=module", "-e", head + code],
        input=json.dumps(data), capture_output=True, text=True, check=True, encoding="utf8")
    return json.loads(out.stdout)


def cell():
    """One estimator cell on random inputs, with learning off at times."""
    rng = np.random.default_rng(0)
    X, T, learn = rng.random((2000, 20)), rng.random(2000), (rng.random(2000) < 0.8).astype(float)
    layer = EstimatorLayer(20, 1, k=1, shared=False)
    z, a = np.array([[v.item() for v in layer.step(torch.tensor(x)[None, None],
        torch.tensor([[t]]), g)] for x, t, g in zip(X, T, learn)]).T
    js = node("cell.js", CELL, dict(X=X.tolist(), T=T.tolist(), learn=learn.tolist()))
    err = max(np.abs(z - js["z"]).max(), np.abs(a - js["a"]).max(), abs(layer.v.item() - js["v"]),
        np.abs(layer.w[0, 0].numpy() - js["w"]).max())
    print(f"cell       max |py - js| = {err:.2e}")
    return err < 1e-9


def circuit(C=3, M=100, steps=100):
    """Random circuits drawn in Python, learning the same stream on both sides. Short: learning is
    chaotic in some circuits, so rounding errors grow over several hundred steps."""
    rng = np.random.default_rng(0)
    p = Population((C, 1, 1), circuits=M, side=1)
    X = rng.choice([-1.0, 1.0], (steps, C)) + 0.1 * rng.standard_normal((steps, C))
    T = np.sign(X[:, 0] * X[:, 1])  # XOR of two inputs
    data = [dict(w=p.c.w[m, 0].flatten().tolist(), mask=p.c.mask[m].flatten().astype(int).tolist(),
        ear=p.c.ear[m, :, 0].tolist(), delay=p.c.delay[m].tolist(),
        traits=dict(size=SIZE, far=FAR, tol=p.c.tol[m] * p.jump[0], eta=p.c.eta[m]))
        for m in range(M)]
    z = np.zeros((M, steps))
    for t in range(steps):
        p.step(X[t, :, None, None])
        z[:, t] = p.c.z[:, t % PAST, 0, 0]
        p.correct(T[t])
    js = node("circuit.js", CIRCUIT, dict(C=C, SIZE=SIZE, X=X.tolist(), T=T.tolist(),
        circuits=data))
    err = max(np.abs(z - [r["z"] for r in js["runs"]]).max(),
        np.abs(p.c.quick[:, 0] - [r["quick"] for r in js["runs"]]).max())
    same = all(tuple(v) == BOUNDS[k] for k, v in js["BOUNDS"].items())
    print(f"circuit    max |py - js| = {err:.2e}; trait bounds match crowd.py: {same}")
    return err < 1e-6 and same


def grid(B=3, steps=200):
    """Populations on frames, one by one and as a batch (arlu/grid.py), learning the same streams."""
    rng, err = np.random.default_rng(0), 0.0
    many = lambda: [Population((2, 6, 7), 2, 3, side=3, seed=b, share=False) for b in range(B)]
    alone, batch = many(), Grids(many(), "cuda" if torch.cuda.is_available() else "cpu")
    X = np.sign(rng.random((steps + 1, B, 2, 6, 7)) - 0.8)  # sparse frames, the next one is the truth
    for t, a in enumerate(rng.integers(3, size=(steps, B))):
        z = np.stack([p.step(x, i) for p, x, i in zip(alone, X[t], a)])
        err = np.maximum(err, np.abs(batch.step(X[t], a).cpu().numpy() - z).max())
        batch.correct(X[t + 1])
        for p, y in zip(alone, X[t + 1]):
            p.correct(y)
    print(f"grid       max |one by one - batch| = {err:.2e} on {batch.device}")
    return bool(err < 1e-3)


def flow_medium(steps=30):
    """Briefly trained flow media, one and two colors, on a new scene: seeing 20 frames, then running blind."""
    ok = True
    for title, extra in dict(plain=[], colors=["--colors", "2", "--sight", "1", "--switch", "hit"]).items():
        args = flow.parser().parse_args(["--seeds", "1", "--worlds", "2", "--device", "cpu", "--steps", "40",
            "--protos", "32"] + extra)
        torch.manual_seed(0)
        net = flow.Medium(args, flow.grid(args.size, "cpu"))
        flow.train(net, args)
        level = net.top
        while level:  # the browser gets half precision: round Python's weights alike
            level.F, level.W = level.F.half().float(), level.W.half().float()
            level = level.up and level.up[0]
        args.worlds, world = 1, Scene(1, args, 7)
        frames, blind, outs, codes = [], [t >= 20 for t in range(steps)], [], []
        x = world.frame()
        mem, out = net.start(x), x
        for t in range(steps):
            frames.append(x[0].flatten().tolist())
            mem = net.see(mem, out.clamp(0, 1) if blind[t] else x)
            out, mem, tape = net.step(mem)
            outs.append(out[0].flatten().numpy())
            codes.append([torch.where(y[0].sum(0) > 0, y[0].argmax(0), -1).tolist() for _, _, y, _ in tape[4]])
            world.step()
            x = world.frame()
        js = node("flow.js", FLOW, dict(spec=flow.spec(net, args), n=args.size, frames=frames, blind=blind))
        err = max(np.abs(a - np.array(b["out"])).max() for a, b in zip(outs, js))
        same = np.mean(np.array(codes) == np.array([b["codes"] for b in js]))
        ok &= bool(err < 1e-2 and same > 0.999)
        print(f"flow {title:8s} max |py - js| = {err:.2e}; same codes: {same:.2%}")
    return ok


def v3():
    """Defaults and sampled trajectories of the v3 neuron for each cell and protocol."""
    ok = True
    for name, overrides in CELLS.items():
        P = Params.load(**overrides)
        for title, blocks in PROTOCOLS.items():
            js = node("arlu.js", V3, dict(blocks=blocks, overrides=overrides))
            h = js["SETTINGS"]["h"]
            py = run(P, stimuli.protocol(blocks, h), h, every=js["stride"], w0=0.5, spread=0.0)

            # Random starts use different generators, so both sides start from w0 = 0.5
            err = max(max(np.abs(py[k] - js[k]).max() for k in ("R", "v", "y", "d")),
                max(np.abs(py[k][-1] - js[k]).max() for k in ("w", "u")))
            ok &= err < 1e-6  # browser stores per-synapse state as float32
            print(f"v3 {name:9s} {title:13s} max |py - js| = {err:.2e}")

    same = js["DEFAULTS"] == Params.load().to_dict()
    print(f"v3 defaults match configs/default.json: {same}")
    return ok and same


if __name__ == "__main__":
    sys.exit(0 if all([cell(), circuit(), flow_medium(), grid(), v3()]) else 1)
