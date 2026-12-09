#!/usr/bin/env python
"""Per-CELL study-mixing entropy (unintegrated PCA, Harmony, scVI), Figs 3b and 7.

The statistic is local, per cell: each cell's own kNN neighbourhood, not a grid
square, so the colour field has no blocks.

    H(study | 30 nearest neighbours) / log(min(n_studies, k+1))

Computed on a 300,000-cell subsample -- dense enough that the UMAP still reads
as full at panel size, and an exact kNN over all 1.55M is not worth the hours.

Emits cache/percell_entropy.parquet (row-aligned to its own subsample index).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S
import h5py, numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors

ATLAS = S.atlas_path()
CACHE = S.cache_dir()
N, K = 300_000, 30

rng = np.random.default_rng(0)
with h5py.File(ATLAS, "r") as f:
    n_tot = f["obsm/X_scVI"].shape[0]
    sel = np.sort(rng.choice(n_tot, size=N, replace=False))
    g = f["obs/geo_series"]
    cats = [c.decode() if isinstance(c, bytes) else str(c) for c in g["categories"][:]]
    codes = g["codes"][:][sel].astype(int)
    # the unintegrated latent is the PCA the two integrations start from
    embs = {k: f[f"obsm/{k}"][:][sel] for k in ("X_pca", "X_harmony", "X_scVI")}
    umaps = {k: f[f"obsm/{k}"][:][sel][:, :2]
             for k in ("X_umap_unintegrated", "X_umap_harmony", "X_umap_scVI")}

n_lev = len(cats)
ceiling = np.log(min(n_lev, K + 1))
out = {"study_code": codes}
for short, key in (("unint", "X_pca"), ("harm", "X_harmony"), ("scvi", "X_scVI")):
    print(f"kNN on {key}...", flush=True)
    nn = NearestNeighbors(n_neighbors=K + 1, n_jobs=-1).fit(embs[key])
    idx = nn.kneighbors(embs[key], return_distance=False)[:, 1:]
    nb = codes[idx]
    ent = np.empty(len(codes))
    for i in range(len(codes)):
        _, c = np.unique(nb[i], return_counts=True)
        p = c / c.sum()
        ent[i] = -(p * np.log(p)).sum() / ceiling
    out[f"{short}_entropy"] = ent
    u = umaps[{"unint": "X_umap_unintegrated", "harm": "X_umap_harmony", "scvi": "X_umap_scVI"}[short]]
    out[f"{short}1"], out[f"{short}2"] = u[:, 0], u[:, 1]
    print(f"  median {np.nanmedian(ent):.3f}")

pd.DataFrame(out).to_parquet(CACHE / "percell_entropy.parquet")
print("percell_entropy.parquet", N, "cells")
