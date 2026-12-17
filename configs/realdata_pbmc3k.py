"""Real-data benchmark at small scale: PBMC3k cell-type matching problems in d principal components.

A dry run of the high-dimensional real-data protocol (matching problems on difficulty tiers, a
sweep over d) with the methods, stop rule and metrics of configs/speedup.py. Needs
scripts/prepare_pbmc3k.py first.

Problems (bench_forward.PBMC3K_PROBLEMS), with W2^2 / source spread at d = 50, n = 150:
  pbmc3k_p1  CD4 T cells, two disjoint halves    easy     0.66
  pbmc3k_p2  CD4 T -> CD8 T cells                medium   1.14
  pbmc3k_p4  CD14+ monocytes -> CD4 T cells      hard     1.64
  pbmc3k_p3  CD14+ monocytes -> B cells          hard     1.86
  pbmc3k_p5  CD14+ monocytes -> NK cells         hardest  2.70
n = 150 (the NK pool has 154 cells), d in {10, 20, 50, 100, 200}, eps in {1e-2, 1e-3} x median(C).

Differences from configs/speedup.py, all forced by n = 150: L in {2, 5, 10, 25} (3 to 33 % of the
n x n entries), K-means multiscale at 25 points per cluster (250 would give a single cluster).
median(C) is taken over all source-target pool pairs, so it does not depend on the device that
draws the instance. TF32 FlashSinkhorn is left out to keep the run short.

REALDATA_OUTPUT_DIR overrides the output directory; REALDATA_DATASETS, REALDATA_DIMS and
REALDATA_SEEDS (comma-separated) restrict the grid, e.g. for a staged run.

    python scripts/prepare_pbmc3k.py
    python run.py --config realdata_pbmc3k --execute
"""

import math
import os

import numpy as np

from configs.base import BenchConfig

N = 150


def _env_list(name, default, cast=str):
    value = os.environ.get(name)
    return [cast(v) for v in value.split(",")] if value else default


DIMS = _env_list("REALDATA_DIMS", [10, 20, 50, 100, 200], int)
DATASETS = _env_list("REALDATA_DATASETS", ["pbmc3k_p1", "pbmc3k_p2", "pbmc3k_p3", "pbmc3k_p4", "pbmc3k_p5"])
SEEDS = _env_list("REALDATA_SEEDS", [0, 1, 2], int)
EPS_REL = [1e-2, 1e-3]
REL_TOL = 1e-5
L_VALUES = [2, 5, 10, 25]

_s0 = 1e-3 * N * (math.log(N) ** 4)
SPARSINK_S = [int(round(k * _s0)) for k in (1, 2, 4, 8, 16, 32, 64, 128)]


def pool_median(dataset: str, d: int) -> float:
    """Median squared Euclidean cost over all source-target pool pairs."""
    from sinkslot.bench.bench_forward import real_pool

    x, y = real_pool(dataset, d, False).astype(np.float64), real_pool(dataset, d, True).astype(np.float64)
    C = (x ** 2).sum(1)[:, None] + (y ** 2).sum(1)[None, :] - 2 * x @ y.T
    return float(np.median(C))


def build_config() -> BenchConfig:
    median = {(ds, d): pool_median(ds, d) for ds in DATASETS for d in DIMS}
    return BenchConfig(
        sizes=[N],
        dims=DIMS,
        problems=[(ds, d, [float(f"{r * median[(ds, d)]:.4g}") for r in EPS_REL]) for ds in DATASETS for d in DIMS],
        n_iters=500000,

        stop_mode="potential",
        max_iter=500000,
        stop_tol=REL_TOL,
        stop_tol_by_problem={key: REL_TOL * m for key, m in median.items()},
        check_every=5,

        warmup=1,
        warmup_iters=10,
        rep=5,
        tf32=False,
        flash_tf32=[False],

        seeds=SEEDS,

        no_srot=False,
        srot_slices=L_VALUES,
        srot_delta=1e-8,

        no_sinkslot=True,

        no_sinkslotcuda=False,
        no_sinkslotcuda_symmetric=False,
        sinkslotcuda_slices=L_VALUES,

        no_sparsink=False,
        no_randsink=True,
        sparsink_s=SPARSINK_S,
        sparsink_replicates=1,

        no_ott=True,
        no_rmae_check=False,
        no_geomloss=False,
        no_geomloss_multiscale=False,
        sym_alpha=0.9,
        geomloss_truncate=1.0,
        geomloss_clustering="kmeans",
        geomloss_points_per_cluster=25,
        no_flash_symmetric=False,
        no_flash_alternating=False,

        isolate=True,
        tensorized=False,
        max_dense_size=10000,

        output_dir=os.environ.get("REALDATA_OUTPUT_DIR") or "output/realdata_pbmc3k",
        dry_run=True,
    )


def __getattr__(name):
    # CONFIG is built on access, after the PBMC3k file exists.
    if name == "CONFIG":
        return build_config()
    raise AttributeError(name)
