"""SinkSLOT divergence between point clouds as a training loss, with its envelope-theorem gradient.

    loss = sinkslot_divergence(X, Y, eps=eps, L=10, seed=step, stop=stop)
    loss.surrogate.backward()

    SLOT_eps(X, Y) = <C, P> + eps KL(P | P^SOT),  P supported on supp P^SOT, no debiasing,

with C = ||x - y||^2, uniform weights a = 1/n, b = 1/m and KL(P | Q) = sum P log(P / Q) - P + Q.
The plan is solved by sinkslot_alternating_torch without gradient tracking and held fixed;
`surrogate` = <P, C(X, Y)> differentiates through the cost only, so its gradient in X is
2 r_i (x_i - T(x_i)) with r = P 1 the achieved row mass, which is slot_grad's 2 a_i (x_i - T(x_i))
once the row marginals are met.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple

import torch

from sinkslot.sinkhorn_solvers import sinkslot_alternating_torch
from sinkslot.solver import _ot_1d_coo_batched, _ot_1d_coo_batched_cuda, sot_plan_coo


class Divergence(NamedTuple):
    surrogate: torch.Tensor  # differentiable; its gradient is the envelope-theorem gradient
    value: float  # SLOT_eps(X, Y) at the solved plan
    iters: int  # Sinkhorn iterations
    hit_cap: bool  # stop.max_iter reached without meeting the stop rule
    marg_viol: float  # max(|P 1 - a|_inf, |P^T 1 - b|_inf)
    nnz: int  # support size


def potential_stop(tol, max_iter, check_every=5):
    """Stop when the largest change of the dual potentials f = eps phi, g = eps psi over
    `check_every` iterations falls below `tol`, or at `max_iter`."""
    return SimpleNamespace(mode="potential", tol=tol, max_iter=max_iter, check_every=check_every)


def sinkslot_divergence(X, Y, eps, L, seed, stop):
    """SLOT_eps(X, Y); X may carry gradients (for instance X = G(z) or T(x)), Y is data."""
    n, m = len(X), len(Y)
    with torch.no_grad():
        Xd, Yd = X.detach(), Y.detach()
        a = torch.full((n,), 1.0 / n, dtype=X.dtype, device=X.device)
        b = torch.full((m,), 1.0 / m, dtype=X.dtype, device=X.device)
        ot1d = _ot_1d_coo_batched_cuda if X.is_cuda else _ot_1d_coo_batched
        rows, cols, S = sot_plan_coo(Xd, Yd, a, b, L=L, seed=seed, ot1d=ot1d)
        log_ref = S.clamp_min(torch.finfo(S.dtype).tiny).log()
        cost = ((Xd[rows] - Yd[cols]) ** 2).sum(1)
        lam = log_ref - cost / eps
        phi, psi, iters, converged, _ = sinkslot_alternating_torch(
            rows, cols, lam, a.log(), b.log(), n, m, stop.max_iter, stop, eps)
        plan = (phi[rows] + psi[cols] + lam).exp()
        kl = (plan * (plan.clamp_min(torch.finfo(S.dtype).tiny).log() - log_ref) - plan + S).sum()
        value = float((plan * cost).sum() + eps * kl)
        r = torch.zeros(n, dtype=X.dtype, device=X.device).index_add_(0, rows, plan)
        c = torch.zeros(m, dtype=X.dtype, device=X.device).index_add_(0, cols, plan)
        viol = max(float((r - a).abs().max()), float((c - b).abs().max()))
    surrogate = (plan * ((X[rows] - Y[cols]) ** 2).sum(1)).sum()
    return Divergence(surrogate, value, int(iters), not converged, viol, int(rows.numel()))
