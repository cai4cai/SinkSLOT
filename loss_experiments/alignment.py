"""Learning a known batch-effect correction with the SinkSLOT divergence as the loss.

    python -m loss_experiments.alignment [--dims 10 50] [--seeds 0] [--steps 300]

PBMC3k cells in d principal components (loss_experiments.data.pbmc3k_cells) are split into two
disjoint halves, source and reference. The source half is distorted by x -> B x + c with
B = Q diag(s) Q^T (Q a random rotation, s_k log-uniform in [1 / SCALE, SCALE]) and c ~ N(0, I / d),
a synthetic batch effect. An affine correction T(x) = A x + t (A = I, t = 0 at the start) is
learned by Adam on minibatches, minimising SLOT_eps(T(source batch), reference batch).
eps = eps_rel * median squared distance between reference cells, fixed for the run; the slice
directions are redrawn every step. Integrating single-cell batches by minimising an OT loss is
the setting of uniPort (Cao et al. 2022, unbalanced OT); the known affine distortion gives the
exact correction to compare against.

The exact correction is A = B^{-1}, t = -B^{-1} c, so recovery is measured directly:
  map_err    ||A B - I||_F / sqrt(d)
  shift_err  ||A c + t|| (the data have unit mean squared norm)
  ab_scale   geometric mean of the singular values of A B (1 for the exact correction; below 1
             when T contracts the data)
  w2         exact W2^2 between EVAL_POINTS corrected source cells and EVAL_POINTS reference cells
every EVAL_EVERY steps; `w2_floor` is the same distance before the distortion.
One JSON line per (d, seed, L, eps_rel) run in OUTPUT_DIR/alignment.jsonl, with the
trajectory (loop.train); finished runs are skipped on restart.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from loss_experiments import config as cfg
from loss_experiments import data
from loss_experiments.divergences import potential_stop
from loss_experiments.loop import append, done_keys, summarise, train

DIMS = (10, 50)
STEPS, LR, SCALE = 300, 1e-2, 2.0
OUTPUT_DIR = Path("output/loss_experiments")


def problem(d, seed):
    """(distorted source, reference, undistorted source, B, c) as float64 arrays."""
    X, _ = data.pbmc3k_cells(d)
    idx = np.random.default_rng(0).permutation(len(X))
    src, ref = X[idx[: len(X) // 2]], X[idx[len(X) // 2:]]
    rng = np.random.default_rng(seed)
    Q = data.rotation(d, 100 + seed)
    s = np.exp(rng.uniform(-math.log(SCALE), math.log(SCALE), d))
    B = Q @ np.diag(s) @ Q.T
    c = rng.standard_normal(d) / math.sqrt(d)
    return src @ B.T + c, ref, src, B, c


def run(d, seed, L, eps_rel, steps, device):
    distorted, ref, src, B, c = problem(d, seed)
    med = data.median_sqdist(ref)
    eps = eps_rel * med
    stop = potential_stop(cfg.STOP_TOL_REL * med, cfg.STOP_MAX_ITER, cfg.STOP_CHECK_EVERY)
    f64 = dict(dtype=torch.float64, device=device)
    Xs, Xr = torch.as_tensor(distorted, **f64), torch.as_tensor(ref, **f64)
    B_t, c_t = torch.as_tensor(B, **f64), torch.as_tensor(c, **f64)
    A = torch.eye(d, **f64).requires_grad_()
    t_ = torch.zeros(d, **f64).requires_grad_()

    rng = np.random.default_rng(1000 + seed)
    ev_s = rng.permutation(len(Xs))[:cfg.EVAL_POINTS]
    ev_r = rng.permutation(len(Xr))[:cfg.EVAL_POINTS]

    def batch(step):
        g = torch.Generator(device="cpu").manual_seed(10 ** 6 * (seed + 1) + step)
        i = torch.randperm(len(Xs), generator=g)[:cfg.BATCH].to(device)
        j = torch.randperm(len(Xr), generator=g)[:cfg.BATCH].to(device)
        return Xs[i] @ A.T + t_, Xr[j]

    def evaluate():
        eye = torch.eye(d, **f64)
        return dict(
            map_err=float(torch.linalg.norm(A @ B_t - eye) / math.sqrt(d)),
            shift_err=float(torch.linalg.norm(A @ c_t + t_)),
            ab_scale=float(torch.linalg.svdvals(A @ B_t).log().mean().exp()),
            w2=data.exact_w2(Xs[ev_s] @ A.T + t_, Xr[ev_r]),
        )

    traj = train(L, eps, stop, [A, t_], batch, evaluate, steps, LR, cfg.EVAL_EVERY,
                 slice_seed0=10 ** 6 * (seed + 1))
    floor = data.exact_w2(src[ev_s], ref[ev_r])
    last = traj[-1]
    return dict(d=d, seed=seed, L=L, eps_rel=eps_rel, eps=eps,
                median_sqdist=med, steps=steps, lr=LR, batch=cfg.BATCH, scale=SCALE,
                w2_floor=floor, w2_final=last["w2"], map_err_final=last["map_err"],
                shift_err_final=last["shift_err"],
                ab_singular_values=torch.linalg.svdvals(A @ B_t).tolist(),
                A_final=A.tolist(), t_final=t_.tolist(), **summarise(traj, stop), traj=traj)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dims", type=int, nargs="+", default=list(DIMS))
    p.add_argument("--seeds", type=int, nargs="+", default=cfg.SEEDS)
    p.add_argument("--eps-rel", type=float, nargs="+", default=cfg.EPS_REL)
    p.add_argument("--L", type=int, nargs="+", default=cfg.L_VALUES)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out = args.output_dir / "alignment.jsonl"
    done = done_keys(out, ("d", "seed", "L", "eps_rel"))
    for d in args.dims:
        for seed in args.seeds:
            for eps_rel in args.eps_rel:
                for L in args.L:
                    if (d, seed, L, eps_rel) in done:
                        continue
                    row = run(d, seed, L, eps_rel, args.steps, args.device)
                    append(out, row)
                    first = row["traj"][0]
                    print(f"d={d} seed={seed} eps_rel={eps_rel:g} L={L:<3d} "
                          f"map err {first['map_err']:.3f} -> {row['map_err_final']:.3f}  "
                          f"shift err {first['shift_err']:.3f} -> {row['shift_err_final']:.3f}  "
                          f"W2^2 {first['w2']:.3f} -> {row['w2_final']:.3f} "
                          f"(floor {row['w2_floor']:.3f})  iters/step {row['mean_iters']:.0f}  "
                          f"cap hit {row['steps_hit_cap']}/{row['steps']}  "
                          f"max viol {row['max_marg_viol']:.1e}  {row['train_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
