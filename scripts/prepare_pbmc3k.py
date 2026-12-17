"""Prepare the PBMC3k point clouds for the real-data benchmark (configs/realdata_pbmc3k.py).

Downloads the processed PBMC3k dataset (2,638 cells, 1,838 scaled highly variable genes,
cell-type labels in obs["louvain"]; the scanpy `pbmc3k_processed` file), centres the cells
and writes the principal-component scores and labels to SINKSLOT_PBMC3K
(default ~/.cache/sinkslot/pbmc3k_pca.npz). Needs anndata.

    python scripts/prepare_pbmc3k.py
"""
import os
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://raw.githubusercontent.com/chanzuckerberg/cellxgene/main/example-dataset/pbmc3k.h5ad"
OUT = Path(os.environ.get("SINKSLOT_PBMC3K", Path.home() / ".cache" / "sinkslot" / "pbmc3k_pca.npz"))
MAX_D = 512


def main():
    import anndata

    OUT.parent.mkdir(parents=True, exist_ok=True)
    h5ad = OUT.with_name("pbmc3k_processed.h5ad")
    if not h5ad.exists():
        urllib.request.urlretrieve(URL, h5ad)
    A = anndata.read_h5ad(h5ad)
    X = np.asarray(A.X, dtype=np.float64)
    X -= X.mean(0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    k = min(MAX_D, len(S))
    labels = A.obs["louvain"].astype(str).to_numpy()
    np.savez(OUT, scores=U[:, :k] * S[:k], labels=labels, explained=(S ** 2 / (S ** 2).sum())[:k])
    print(f"wrote {OUT}: {X.shape[0]} cells, {k} components; cells per type:")
    for name, count in zip(*np.unique(labels, return_counts=True)):
        print(f"  {name}: {count}")


if __name__ == "__main__":
    main()
