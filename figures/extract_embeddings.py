#!/usr/bin/env python
"""Pull the three UMAP embeddings the atlas ships, for the integration figure.

obs.parquet already carries the Harmony UMAP (as umap1/umap2), because that is
what obsm['X_umap'] aliases. The integration figure needs the other two as well:

    X_umap_unintegrated   the "before" state -- 200,000 cells only (subsampled
                          at compute time), so anything drawn from it must say so
    X_umap_harmony        1,552,042 finite of 1,586,161
    X_umap_scVI           1,552,042 finite

obsm arrays only -- no expression matrix is touched, so this reads ~25 MB per
embedding out of a 44 GB file and runs in seconds.

Row order matches obs.parquet (both read the atlas sequentially), so the output
is positionally joinable to it.

Emits cache/embeddings.parquet.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S

import h5py
import numpy as np
import pandas as pd


KEYS = {
    "unint": "X_umap_unintegrated",
    "harm": "X_umap_harmony",
    "scvi": "X_umap_scVI",
}


def main():
    ATLAS, CACHE = S.atlas_path(), S.cache_dir()
    out = {}
    with h5py.File(ATLAS, "r") as f:
        n = f["obsm/X_umap_harmony"].shape[0]
        for short, key in KEYS.items():
            if key not in f["obsm"]:
                print(f"  MISSING {key} -- skipped")
                continue
            d = f[f"obsm/{key}"][:, :2].astype(np.float32)
            out[f"{short}1"] = d[:, 0]
            out[f"{short}2"] = d[:, 1]
            fin = np.isfinite(d).all(1)
            print(f"  {key:22s} finite {fin.sum():,}/{n:,}")

    df = pd.DataFrame(out)
    df.to_parquet(CACHE / "embeddings.parquet")
    print(f"embeddings.parquet {df.shape}")

    # Row alignment is load-bearing: the figure joins this positionally to
    # obs.parquet for study / compartment / HPV. Fail loudly if it ever drifts.
    obs_n = len(pd.read_parquet(CACHE / "obs.parquet", columns=["sample_id"]))
    assert len(df) == obs_n, f"row mismatch: embeddings {len(df)} vs obs {obs_n}"
    print(f"row-aligned with obs.parquet ({obs_n:,})")


if __name__ == "__main__":
    main()
