"""Datasets for the loss experiments.

  pbmc3k_cells(d)  PBMC3k cells (scripts/prepare_pbmc3k.py) in their first d principal components,
                   rotated by the same fixed orthogonal matrix as bench_forward.real_pool, scaled
                   to unit mean squared norm; also returns the cell-type labels
  digits()         sklearn's 8x8 digits (1,797 images, 64 pixels / 16)
"""
from __future__ import annotations

import numpy as np
import torch

from sinkslot.bench.bench_forward import PBMC3K_PATH


def rotation(d, seed):
    """Random orthogonal d x d matrix (QR of a Gaussian matrix with the sign of diag(R) fixed)."""
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def unit_mean_square(X):
    return X / np.sqrt((X ** 2).sum(1).mean())


def pbmc3k_cells(d):
    if not PBMC3K_PATH.exists():
        raise FileNotFoundError(f"{PBMC3K_PATH} not found: run scripts/prepare_pbmc3k.py "
                                "(or set SINKSLOT_PBMC3K to its output)")
    z = np.load(PBMC3K_PATH, allow_pickle=True)
    scores, labels = z["scores"], z["labels"]
    if d > scores.shape[1]:
        raise ValueError(f"d={d} exceeds the {scores.shape[1]} stored components")
    return unit_mean_square(scores[:, :d] @ rotation(d, 10_000 + d)), labels


def digits():
    from sklearn.datasets import load_digits
    return load_digits().data / 16.0


def split(X, test_fraction, seed=0):
    """(train, test) rows of X, a fixed random partition."""
    idx = np.random.default_rng(seed).permutation(len(X))
    n_test = int(round(test_fraction * len(X)))
    return X[idx[n_test:]], X[idx[:n_test]]


def median_sqdist(X, n=1000, seed=0):
    """Median squared distance between distinct points of a random subset of X (at most n rows)."""
    idx = np.random.default_rng(seed).permutation(len(X))[:n]
    Z = torch.as_tensor(X[idx], dtype=torch.float64)
    D = torch.cdist(Z, Z) ** 2
    iu = torch.triu_indices(len(Z), len(Z), offset=1)
    return float(D[iu[0], iu[1]].median())


def exact_w2(X, Y):
    """Exact W2^2 between uniform point clouds (POT network simplex, float64, CPU)."""
    import ot
    Xc, Yc = (torch.as_tensor(Z).detach().cpu().double() for Z in (X, Y))
    a = torch.full((len(Xc),), 1.0 / len(Xc), dtype=torch.float64)
    b = torch.full((len(Yc),), 1.0 / len(Yc), dtype=torch.float64)
    return float(ot.emd2(a, b, ot.dist(Xc, Yc), numItermax=10 ** 8))
