"""Training a generator with the SinkSLOT divergence as the loss.

The setting of Genevay et al. (2018, Sinkhorn divergences) and Deshpande et al. (2018, sliced
Wasserstein), with SLOT_eps as the loss.

    python -m loss_experiments.generator [--datasets digits pbmc3k_d50] [--seeds 0] [--steps 400]

An MLP G: R^8 -> R^D (two hidden layers of 128, ReLU) maps z ~ N(0, I) to data space and is
trained by Adam on minibatches, minimising SLOT_eps(G(z_1..z_B), y_1..y_B) for B = BATCH
generated and B training points. eps = eps_rel * median squared distance between training
points, fixed for the run; the slice directions are redrawn every step.

Datasets, each split 80 / 20 into training and held-out points:
  digits      sklearn's 8x8 digits, D = 64
  pbmc3k_d50  PBMC3k cells in 50 principal components (loss_experiments.data.pbmc3k_cells)

Metric: exact W2^2 between EVAL_POINTS generated points (fixed noise) and the held-out points,
every EVAL_EVERY steps; `w2_floor` is the same distance from EVAL_POINTS training points.
One JSON line per (dataset, seed, L, eps_rel) run in OUTPUT_DIR/generator.jsonl, with the
trajectory (loop.train); finished runs are skipped on restart.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from loss_experiments import config as cfg
from loss_experiments import data
from loss_experiments.divergences import potential_stop
from loss_experiments.loop import append, done_keys, summarise, train

DATASETS = ("digits", "pbmc3k_d50")
STEPS, LR, Z_DIM, HIDDEN = 400, 1e-3, 8, 128
OUTPUT_DIR = Path("output/loss_experiments")


def load(name):
    if name == "digits":
        X = data.digits()
    elif name == "pbmc3k_d50":
        X, _ = data.pbmc3k_cells(50)
    else:
        raise ValueError(f"unknown dataset {name!r}; expected one of {DATASETS}")
    return data.split(X, 0.2)


def generator(dim, seed, device):
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(Z_DIM, HIDDEN), torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.ReLU(),
        torch.nn.Linear(HIDDEN, dim),
    ).to(device=device, dtype=torch.float64)


def run(dataset, seed, L, eps_rel, steps, device):
    train_np, test_np = load(dataset)
    med = data.median_sqdist(train_np)
    eps = eps_rel * med
    stop = potential_stop(cfg.STOP_TOL_REL * med, cfg.STOP_MAX_ITER, cfg.STOP_CHECK_EVERY)
    Ytr = torch.as_tensor(train_np, dtype=torch.float64, device=device)
    G = generator(Ytr.shape[1], seed, device)

    g = torch.Generator(device="cpu").manual_seed(1000 + seed)
    z_eval = torch.randn(cfg.EVAL_POINTS, Z_DIM, generator=g, dtype=torch.float64).to(device)

    def batch(t):
        gt = torch.Generator(device="cpu").manual_seed(10 ** 6 * (seed + 1) + t)
        z = torch.randn(cfg.BATCH, Z_DIM, generator=gt, dtype=torch.float64).to(device)
        idx = torch.randperm(len(Ytr), generator=gt)[:cfg.BATCH].to(device)
        return G(z), Ytr[idx]

    def evaluate():
        return dict(w2=data.exact_w2(G(z_eval), test_np))

    traj = train(L, eps, stop, G.parameters(), batch, evaluate, steps, LR,
                 cfg.EVAL_EVERY, slice_seed0=10 ** 6 * (seed + 1))
    rng = np.random.default_rng(seed)
    floor = data.exact_w2(train_np[rng.permutation(len(train_np))[:cfg.EVAL_POINTS]], test_np)
    return dict(dataset=dataset, dim=Ytr.shape[1], seed=seed, L=L,
                eps_rel=eps_rel, eps=eps, median_sqdist=med, steps=steps, lr=LR, batch=cfg.BATCH,
                w2_floor=floor, w2_final=traj[-1]["w2"], **summarise(traj, stop), traj=traj)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--seeds", type=int, nargs="+", default=cfg.SEEDS)
    p.add_argument("--eps-rel", type=float, nargs="+", default=cfg.EPS_REL)
    p.add_argument("--L", type=int, nargs="+", default=cfg.L_VALUES)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out = args.output_dir / "generator.jsonl"
    keys = ("dataset", "seed", "L", "eps_rel")
    done = done_keys(out, keys)
    for dataset in args.datasets:
        for seed in args.seeds:
            for eps_rel in args.eps_rel:
                for L in args.L:
                    if (dataset, seed, L, eps_rel) in done:
                        continue
                    row = run(dataset, seed, L, eps_rel, args.steps, args.device)
                    append(out, row)
                    print(f"{dataset} seed={seed} eps_rel={eps_rel:g} L={L:<3d} "
                          f"W2^2 {row['traj'][0]['w2']:.4f} -> {row['w2_final']:.4f} "
                          f"(floor {row['w2_floor']:.4f})  iters/step {row['mean_iters']:.0f}  "
                          f"cap hit {row['steps_hit_cap']}/{row['steps']}  "
                          f"max viol {row['max_marg_viol']:.1e}  {row['train_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
