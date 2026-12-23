"""gradient_flow.run.srot_divergence (POT with the reference folded into the cost) against a direct
log-domain Sinkhorn on the kernel R exp(-C / eps): divergence value and envelope gradient."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("ot")
pytest.importorskip("matplotlib")
pytest.importorskip("PIL")

from gradient_flow.run import srot_divergence  # noqa: E402
from sinkslot.solver import sot_plan_coo  # noqa: E402

L, GAMMA, ITERS = 20, 1e-8, 3000


def direct_term(X, Y, a, b, eps, seed):
    """<C, P> + eps KL(P | R) and the plan P, by log-domain Sinkhorn on log R - C / eps."""
    with torch.no_grad():
        rows, cols, S = sot_plan_coo(X, Y, a, b, L=L, seed=seed)
        R = torch.zeros(len(a), len(b), dtype=X.dtype)
        R.index_put_((rows, cols), S, accumulate=True)
        R = (1.0 - GAMMA) * R + GAMMA * torch.outer(a, b)
        C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
        log_k = R.log() - C / eps
        f, g = torch.zeros_like(a), torch.zeros_like(b)
        for _ in range(ITERS):
            f = a.log() - torch.logsumexp(log_k + g[None, :], dim=1)
            g = b.log() - torch.logsumexp(log_k + f[:, None], dim=0)
        P = (log_k + f[:, None] + g[None, :]).exp()
        kl = (P * (P.log() - R.log()) - P + R).sum()
    return float((P * C).sum() + eps * kl), P


def direct(X, Y, a, b, eps, seed=0):
    vxy, Pxy = direct_term(X, Y, a, b, eps, seed)
    vxx, Pxx = direct_term(X, X, a, a, eps, seed)
    vyy, _ = direct_term(Y, Y, b, b, eps, seed)
    # envelope gradient: plans fixed, C differentiated (the X-X cost in both arguments)
    Xg = X.clone().requires_grad_(True)
    sur = (Pxy * ((Xg[:, None] - Y[None]) ** 2).sum(-1)).sum() \
        - 0.5 * (Pxx * ((Xg[:, None] - Xg[None]) ** 2).sum(-1)).sum()
    (grad,) = torch.autograd.grad(sur, [Xg])
    return vxy - 0.5 * vxx - 0.5 * vyy, grad


@pytest.mark.parametrize("eps", [0.05, 0.5])
def test_srot_divergence_matches_direct_sinkhorn(eps):
    gen = torch.Generator().manual_seed(0)
    X = torch.randn(40, 2, generator=gen, dtype=torch.float64)
    Y = torch.randn(50, 2, generator=gen, dtype=torch.float64) * 0.7 + 1.0
    a = torch.full((40,), 1 / 40, dtype=torch.float64)
    b = torch.full((50,), 1 / 50, dtype=torch.float64)

    value_ref, grad_ref = direct(X, Y, a, b, eps)
    Xg = X.clone().requires_grad_(True)
    value = srot_divergence(Xg, Y, a, b, eps, L, seed=0, n_iters=ITERS, gamma=GAMMA)
    (grad,) = torch.autograd.grad(value, [Xg])

    assert float(value.detach()) == pytest.approx(value_ref, rel=1e-10)
    assert torch.allclose(grad, grad_ref, rtol=1e-9, atol=1e-13)
