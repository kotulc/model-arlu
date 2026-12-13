"""Unit tests of the estimator layer (arlu.layer) and pools of it and stacks (arlu.bank, arlu.routed, arlu.stack)."""
import numpy as np
import pytest
import torch

from arlu import estimator
from arlu.bank import Bank
from arlu.layer import EstimatorLayer
from arlu.routed import Routed
from arlu.stack import Stack


D = torch.float64
LAYOUTS = [dict(shared=True), dict(shared=False), dict(groups=torch.tensor([0, 0, 1, 1]))]


def gen(seed=0):
    """A seeded generator."""
    return torch.Generator().manual_seed(seed)


def test_step_linear_reference():
    """The linear, unbounded layer follows the single-cell reference."""
    rng, p = np.random.default_rng(0), estimator.Params()
    L, s = EstimatorLayer(6, 3, k=1, shared=False, bound=None), estimator.State.rest(np.zeros((3, 6)))
    for _ in range(50):
        x, T = rng.random((3, 6)), rng.random(3)
        z, a = L.step(torch.tensor(x)[None], torch.tensor(T)[None])
        s, z_ref, a_ref = estimator.step(s, x, T, 0.1, p)
        assert np.allclose(z[0], z_ref) and np.allclose(a[0], a_ref)
    assert np.allclose(L.w[:, 0], s.w) and np.allclose(L.v, s.v)


def test_step_gated_statistics():
    """A gated-off example changes nothing about another example's statistics."""
    X, T = torch.zeros(2, 1, 1, dtype=D), torch.tensor([[0.0], [10.0]], dtype=D)
    L = EstimatorLayer(1, 1, k=1, shared=False, bound=None)
    L.step(X, T, torch.tensor([[1.0], [0.0]]))
    assert L.v.item() == L.m.item() == L.s.item() == 0.0


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("pooling", ["mean", "surprise"])
def test_step_gate_off(layout, pooling):
    """With the gate closed, weights, bias, and error spread hold."""
    L = EstimatorLayer(5, 4, pooling=pooling, gen=gen(), **layout)
    before = [v.clone() for v in (L.w, L.b, L.v)]
    L.step(torch.rand(1, 4, 5, dtype=D), torch.rand(1, 4, dtype=D), 0.0)
    assert all(torch.equal(a, b) for a, b in zip(before, (L.w, L.b, L.v)))


@pytest.mark.parametrize("name", ["eta", "rho", "theta", "eps", "h", "leak"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("pooling", ["mean", "surprise"])
def test_step_per_cell_parameters(name, layout, pooling):
    """Equal per-cell values act like the scalar."""
    X, T = torch.rand(1, 4, 5, dtype=D), torch.rand(1, 4, dtype=D)
    layers = [EstimatorLayer(5, 4, pooling=pooling, gen=gen(), **{name: v}, **layout)
        for v in (0.3, torch.full((4,), 0.3, dtype=D))]
    for L in layers:
        L.step(X, T)
    assert torch.allclose(layers[0].w, layers[1].w)


@pytest.mark.parametrize("k", [1, 4])
def test_wish_lowers_error(k):
    """Granting the wish moves every estimate toward its target."""
    L = EstimatorLayer(6, 5, k=k, shared=False, scale=1.0, bound=None, gen=gen())
    X, T = torch.rand(1, 5, 6, dtype=D, generator=gen(1)), torch.rand(1, 5, dtype=D)
    e = T - L.estimate(X)[1]
    after = T - L.estimate(X + 0.1 * L.wish(X, e))[1]
    assert (after.abs() <= e.abs() + 1e-12).all() and after.abs().sum() < e.abs().sum()


def test_bank_matches_separate_pools():
    """Pools learning in one bank stay equal to the same pools learning alone."""
    B = Bank(5, 4, 2, gen=gen())
    alone = [EstimatorLayer(5, 4) for _ in range(2)]
    for m, L in enumerate(alone):
        L.w = B.layer.w[[m]].clone()
    for t in range(20):
        X, T = torch.rand(1, 4, 5, dtype=D), torch.rand(1, 4, dtype=D)
        z = B.step(X, T[:, None], torch.tensor([1.0, t % 2])[None, :, None])
        for m, L in enumerate(alone):
            assert torch.allclose(L.step(X, T, [1.0, t % 2][m])[0], z[:, m])


def test_bank_clone():
    """A clone estimates like its source."""
    B = Bank(5, 4, 3, rng=np.random.default_rng(0), gen=gen())
    B.clone(0, 2)
    z = B.estimate(torch.rand(1, 4, 5, dtype=D), [0, 1, 2])[0]
    assert torch.equal(z[0], z[2]) and not torch.equal(z[0], z[1])


@pytest.mark.parametrize("seed", range(3))
def test_routed_splits_conflicting_targets(seed):
    """Two pools divide cells whose same inputs need opposite targets."""
    P, rng = 8, gen(seed)
    R = Routed(3, P, 2, torch.arange(P)[:, None], k=1, scale=0.5, gen=rng)
    T = (torch.arange(P) < P // 2).to(D)
    for _ in range(500):
        X = torch.ones(P, 3, dtype=D)
        R.observe(X, R.estimate(X)[0], T)
    z, w = R.estimate(X)
    assert torch.allclose((w * z).sum(0), T, atol=0.1)


def ring(P, r=1):
    """Patches (P, 2r + 1) on a ring."""
    return (torch.arange(P)[:, None] + torch.arange(-r, r + 1)) % P


def test_stack_asks_along_gradient():
    """What the top layer asks of hidden cells points down the gradient of its error."""
    S = Stack([1, 3, 1], ring(8), gen=gen())
    S.net[1].w = torch.randn(1, 1, 9, dtype=D, generator=gen(1))
    S.net[1].bound = None
    X, Z = S.forward(torch.rand(1, 8, dtype=D, generator=gen(2)))
    hidden = Z[1].clone().requires_grad_()
    z = S.net[1].estimate(S.reads(hidden, None)[None])[1]
    (-0.5 * (1.0 - z) ** 2).sum().backward()
    asked = S.asked(1, X[1], 1.0 - Z[2])
    assert torch.isclose(torch.cosine_similarity(asked.flatten(), hidden.grad.flatten(), 0),
        torch.tensor(1.0, dtype=D))


def test_stack_gate_off():
    """With the top gate closed no layer learns."""
    S = Stack([1, 3, 2], ring(8), gen=gen())
    before = [L.w.clone() for L in S.net]
    X, Z = S.forward(torch.rand(1, 8, dtype=D))
    S.learn(X, Z, torch.ones(8, dtype=D), 0.0)
    assert all(torch.allclose(w, L.w) for w, L in zip(before, S.net))
