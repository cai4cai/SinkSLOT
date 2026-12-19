"""Checks of loss_experiments: the SinkSLOT loss against slot_grad and finite differences, and short
runs of both experiments."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loss_experiments.divergences import potential_stop, sinkslot_divergence  # noqa: E402

TIGHT = potential_stop(tol=1e-12, max_iter=200_000)


def clouds(n=40, m=50, d=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g, dtype=torch.float64)
    Y = torch.randn(m, d, generator=g, dtype=torch.float64) * 0.8 + 0.5
    return X, Y


def grad(X, Y, **kw):
    Xg = X.clone().requires_grad_()
    d = sinkslot_divergence(Xg, Y, **kw)
    (g,) = torch.autograd.grad(d.surrogate, [Xg])
    return d, g


def test_gradient_matches_slot_grad_at_convergence():
    from sinkslot.gradient import slot_grad
    X, Y = clouds()
    d, g = grad(X, Y, eps=0.5, L=8, seed=3, stop=TIGHT)
    a = torch.full((len(X),), 1 / len(X), dtype=X.dtype)
    b = torch.full((len(Y),), 1 / len(Y), dtype=X.dtype)
    ref = slot_grad(X, Y, a, b, 0.5, 8, seed=3, n_iters=20_000, backend="torch")
    assert not d.hit_cap and d.marg_viol < 1e-10
    assert torch.allclose(g, ref, rtol=1e-8, atol=1e-12)


def test_value_matches_the_dual_objective_at_convergence():
    from sinkslot.samples_loss import SamplesLoss
    X, Y = clouds()
    d, _ = grad(X, Y, eps=0.5, L=8, seed=3, stop=TIGHT)
    dual = SamplesLoss(eps=0.5, L=8, n_iters=20_000, seed=3, backend="torch")(X, Y)
    assert d.value == pytest.approx(float(dual), rel=1e-8)


def test_gradient_matches_finite_differences():
    X, Y = clouds(n=12, m=15, d=3)
    kw = dict(eps=0.5, L=6, seed=1, stop=TIGHT)
    _, g = grad(X, Y, **kw)
    direction = torch.randn(X.shape, generator=torch.Generator().manual_seed(7), dtype=X.dtype)
    h = 1e-6
    up = sinkslot_divergence(X + h * direction, Y, **kw).value
    down = sinkslot_divergence(X - h * direction, Y, **kw).value
    assert (up - down) / (2 * h) == pytest.approx(float((g * direction).sum()), rel=1e-5)


def test_cap_is_reported():
    X, Y = clouds()
    d = sinkslot_divergence(X, Y, eps=0.01, L=8, seed=0, stop=potential_stop(1e-12, 10))
    assert d.hit_cap and d.iters == 10


def test_generator_runs():
    pytest.importorskip("ot")
    pytest.importorskip("sklearn")
    from loss_experiments import generator
    row = generator.run("digits", 0, 10, 0.1, steps=2, device="cpu")
    assert len(row["traj"]) == 3 and row["traj"][-1]["w2"] > 0


def test_alignment_runs():
    pytest.importorskip("ot")
    from sinkslot.bench.bench_forward import PBMC3K_PATH
    if not PBMC3K_PATH.exists():
        pytest.skip("needs scripts/prepare_pbmc3k.py")
    from loss_experiments import alignment
    row = alignment.run(10, 0, 10, 0.1, steps=2, device="cpu")
    assert row["traj"][0]["map_err"] > 0.1 and len(row["traj"]) == 3
