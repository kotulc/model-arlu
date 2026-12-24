"""Milliseconds per training step, whole and by part, for the medium with and without the trail. Usage: prof.py shapes|video"""
import sys, time; sys.path[:0] = [sys.argv[2], "scripts"]
import torch, flow as fl, scenes, video
sync = torch.cuda.synchronize; spent = {}
def wrap(name):
    f = getattr(fl.Level, name)
    def g(*a, **k):
        sync(); t = time.perf_counter(); out = f(*a, **k); sync(); spent[name] = spent.get(name, 0) + time.perf_counter() - t; return out
    return f, g
def run(opts, settle, parts):
    fl.SETTLE = settle; a = fl.parser().parse_args((("--size 64 --worlds 8" if sys.argv[1] == "video" else "") + " " + opts).split()); a.mspeed = 2.0
    net = fl.Medium(a, fl.grid(a.size, a.device))
    w = video.Moving(32, video.digits("train", a.device), a, 0) if sys.argv[1] == "video" else scenes.Scene(a.seeds * a.worlds, a, 0)
    frames = []
    for _ in range(50): frames.append(w.frame()); w.step()
    x = frames[0]; mem = net.start(x); old = {}
    for t in range(49):
        if t == 9:
            sync(); t0 = time.perf_counter(); spent.clear()
            if parts:
                for n in ("see", "settle", "travel", "observe", "route", "forecast", "write", "learn"): old[n], g = wrap(n); setattr(fl.Level, n, g)
        mem = net.see(mem, frames[t]); _, mem, tape = net.step(mem); net.learn(tape, None, frames[t + 1])
    sync(); dt = (time.perf_counter() - t0) / 40 * 1000
    for n, f in old.items(): setattr(fl.Level, n, f)
    return dt, 0, net.top.C
with torch.no_grad():
    run("", 4, False)
    for opts in ("", "--trail 6", "--trail 6 --hear both", "--trail 6 --hear own", "--trail 6 --hear sum", "--trail 3 --hear own", "--levels 1 --copies 0", "--levels 1 --copies 0 --trail 6 --hear own"):
        dt, _, C = min(run(opts, 4, False) for _ in range(2)); print(f"{opts:42} {dt:6.1f} ms a step, {C} inputs", flush=True)
