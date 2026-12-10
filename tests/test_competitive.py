"""Unit tests of the competitive neuron (arlu.competitive) and the shared cell adapters."""
from dataclasses import replace

import numpy as np
import pytest

from arlu import cells, model, scratch_cell
from arlu.competitive import Params, State, rates, step, window


P = Params()


def reference(w, b, R, q, y, x, dt, p):
    """Reference step: normalized LMS on z = w·x + b (b reads a constant input of 1), faded by
    R², gated firing on d = R z."""
    z = np.dot(w, x) + b
    a = float(R * z >= 1.0 - p.hyst * y)
    e = 1.0 - z
    power = np.dot(x, x) + 1.0
    gain = p.eta * R ** 2 * e / (p.eps + R ** 2 * max(q, power))
    dR = p.rho * (1.0 - R) - p.gamma * a
    dq = p.rho * (power - q)
    return w + dt * gain * x, np.clip(R + dt * dR, 0.0, 1.0), q + dt * dq, a, b + dt * gain


@pytest.mark.parametrize("R, y", [(1.0, 0.0), (0.6, 1.0), (0.05, 0.0)])
@pytest.mark.parametrize("scale, q", [(0.1, 0.0), (1.0, 3.0), (5.0, 50.0)])
def test_step_reference(R, y, scale, q):
    """One step matches the reference rule."""
    rng = np.random.default_rng(0)
    w, x = rng.normal(0, scale, 20), rng.random(20)
    s = State(w, np.float64(R), np.float64(q), np.float64(y), np.float64(0.3))
    new, want = step(s, x, 0.01, P)[0], reference(w, 0.3, R, q, y, x, 0.01, P)
    assert all(np.allclose(g, v) for g, v in zip((new.w, new.R, new.q, new.y, new.b), want))


def test_rates_no_input():
    """Without input weights hold, the bias learns toward the target, R recovers, and q decays
    toward the bias input's power."""
    s = replace(State.rest(np.array([0.5, -0.3])), R=np.float64(0.4), q=np.float64(2.0))
    r = rates(s, np.zeros(2), P)
    assert np.allclose(r["w"], 0.0) and r["b"] > 0 and np.isclose(r["R"], P.rho * 0.6)
    assert np.isclose(r["q"], -P.rho * 1.0)


def test_rates_depleted():
    """At R = 0 plasticity vanishes."""
    s = replace(State.rest(np.array([0.5, -0.3])), R=np.float64(0.0))
    r = rates(s, np.ones(2), P)
    assert np.allclose(r["w"], 0.0) and r["b"] == 0


def test_rates_power():
    """Remembered power q scales down updates to weak input; current power caps the step."""
    x, s = np.array([0.1, 0.0]), State.rest(np.zeros(2))
    fresh, primed = rates(s, x, P)["w"], rates(replace(s, q=np.float64(20.0)), x, P)["w"]
    assert np.isclose(fresh[0] / primed[0], (P.eps + 20.0) / (P.eps + 1.01))


def test_rates_hysteresis():
    """Firing starts at drive 1 and, once on, holds down to 1 - hyst."""
    s, x = State.rest(np.array([0.98])), np.ones(1)
    assert rates(s, x, P)["a"] == 0 and rates(replace(s, y=np.float64(1.0)), x, P)["a"] == 1


def test_rates_target():
    """The error is T - z, independent of fatigue."""
    s = replace(State.rest(np.array([0.5])), R=np.float64(0.5))
    assert np.isclose(rates(s, np.ones(1), P, T=2.0)["e"], 1.5)


def test_step_bounds():
    """Sustained firing drains R to 0 and never below; silence recovers it, never above 1."""
    s = State.rest(np.array([100.0]))
    for x in [np.ones(1)] * 2000 + [np.zeros(1)] * 2000:
        s = step(s, x, 0.1, replace(P, eta=0.0))[0]
        assert 0.0 <= s.R <= 1.0


def test_step_stationary():
    """Without learning, mean activation equals rho / gamma (1 - mean R)."""
    s, a, Rs = State.rest(np.array([2.0])), [], []
    for _ in range(100000):
        Rs.append(s.R)
        s, r = step(s, np.ones(1), 0.01, replace(P, eta=0.0))
        a.append(r["a"])
    a, Rs = a[50000:], Rs[50000:]  # past the transient
    assert np.isclose(np.mean(a), P.rho / P.gamma * (1 - np.mean(Rs)), atol=1e-3)


def test_window_single():
    """A one-step window equals one step."""
    s, x = State.rest(np.array([0.3, 0.9])), np.array([1.0, 0.2])
    got, want = window(s, x[None], 0.01, P)[0], step(s, x, 0.01, P)[0]
    assert np.allclose(got.w, want.w) and np.isclose(got.R, want.R)


def single(kind, w, x, h):
    """Reference single-cell steps of each model: drive, activation, final weights."""
    ds, ys = [], []
    if kind == "baseline":
        s, P3 = model.State.rest(w), model.Params.load()
        for xk in x:
            s, snap = model.step(s, xk, 0.0, P3, h)
            ds.append(snap["d"]), ys.append(snap["y"])
    elif kind == "scratch":
        s = scratch_cell.State(w)
        for xk in x:
            s, d = scratch_cell.step(s, xk, scratch_cell.Params(), h)
            ds.append(d), ys.append(float(s.firing))
    else:
        s = State.rest(w)
        for xk in x:
            s, r = step(s, xk, h, P)
            ds.append(r["d"]), ys.append(r["a"])
    return np.array(ds), np.array(ys), s.w


@pytest.mark.parametrize("kind", cells.KINDS)
def test_make_parity(kind):
    """Batched cells of every kind match their model's own single-cell step."""
    rng = np.random.default_rng(1)
    w, x = rng.uniform(0, 0.4, 10), rng.random((3000, 10)) * (rng.random((3000, 1)) < 0.7)
    c = cells.make(kind, np.stack([w, w]))
    d, y = map(np.array, zip(*(c.step(xk, 0.01) for xk in x)))
    want = single(kind, w, x, 0.01)
    assert np.allclose(d[:, 1], want[0]) and np.array_equal(y[:, 1], want[1])
    assert np.allclose(c.w[1], want[2])
