"""Training loop and output handling shared by generator.py and alignment.py."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from loss_experiments.divergences import sinkslot_divergence


def train(L, eps, stop, params, batch, evaluate, steps, lr, eval_every, slice_seed0):
    """Adam on `params` minimising SLOT_eps(X_t, Y_t), where (X_t, Y_t) = batch(t) and X_t
    depends on `params`; slice directions are redrawn every step (seed slice_seed0 + t).

    Returns the trajectory: per step the divergence value, Sinkhorn iterations, whether the cap
    was hit, the marginal violation, the support size and the wall time; every `eval_every` steps
    and at the end, the metrics returned by evaluate().
    """
    opt = torch.optim.Adam(params, lr=lr)
    traj = []
    for t in range(steps + 1):
        rec = dict(step=t)
        if t % eval_every == 0 or t == steps:
            with torch.no_grad():
                rec.update(evaluate())
        if t == steps:
            traj.append(rec)
            break
        X, Y = batch(t)
        t0 = time.perf_counter()
        d = sinkslot_divergence(X, Y, eps, L, slice_seed0 + t, stop)
        opt.zero_grad()
        d.surrogate.backward()
        opt.step()
        rec.update(value=d.value, iters=d.iters, hit_cap=d.hit_cap, marg_viol=d.marg_viol,
                   nnz=d.nnz, time_s=time.perf_counter() - t0)
        traj.append(rec)
    return traj


def summarise(traj, stop):
    steps = [r for r in traj if "value" in r]
    return dict(
        steps_hit_cap=sum(r["hit_cap"] for r in steps),
        max_marg_viol=max(r["marg_viol"] for r in steps),
        mean_iters=sum(r["iters"] for r in steps) / len(steps),
        train_s=sum(r["time_s"] for r in steps),
        stop_tol=stop.tol, stop_max_iter=stop.max_iter,
    )


def done_keys(path: Path, key_fields):
    if not path.exists():
        return set()
    with path.open() as fh:
        return {tuple(json.loads(line)[k] for k in key_fields) for line in fh if line.strip()}


def append(path: Path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
