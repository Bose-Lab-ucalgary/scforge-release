#!/usr/bin/env python
"""Extract the annotation-provenance obs columns the main cache omits.

obs.parquet carries 12 columns chosen for the atlas/UMAP panels. The annotation
panels need the per-voter labels and their confidences, which live in the atlas's
125-column obs:

    celltypist_coarse_h / marker_coarse_h / popv_coarse_h   the three voters
    consensus_coarse                                        the call that shipped
    consensus3_nagree / consensus3_conf                     how many agreed
    celltypist_prob / marker_score_max / popv_uncertainty   per-voter confidence
    confidence                                              the shipped tier

obs-only, so this reads a few hundred MB rather than touching the 3.59-billion
nonzero CSR matrix -- it runs on a login node in seconds, unlike extract_atlas.py.

Emits cache/annotation.parquet.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S

import h5py
import numpy as np
import pandas as pd


WANT = [
    "celltypist_coarse_h", "marker_coarse_h", "popv_coarse_h",
    "celltypist_coarse", "marker_coarse", "popv_coarse",
    "consensus_coarse", "consensus_label",
    "consensus3_label", "consensus3_nagree", "consensus3_conf",
    "celltypist_prob", "marker_score_max", "popv_uncertainty",
    "celltypist_conf", "confidence",
]


def cat(f, key):
    """Read an anndata obs column, categorical or plain."""
    g = f[f"obs/{key}"]
    if isinstance(g, h5py.Group):
        cats = [c.decode() if isinstance(c, bytes) else str(c)
                for c in g["categories"][:]]
        return pd.Categorical.from_codes(g["codes"][:], cats)
    v = g[:]
    if v.dtype.kind == "S":
        return np.array([x.decode() for x in v])
    return v


def main():
    ATLAS, CACHE = S.atlas_path(), S.cache_dir()
    with h5py.File(ATLAS, "r") as f:
        present = [c for c in WANT if c in f["obs"]]
        missing = [c for c in WANT if c not in f["obs"]]
        df = pd.DataFrame({c: cat(f, c) for c in present})

    df.to_parquet(CACHE / "annotation.parquet")
    print(f"annotation.parquet {df.shape}")
    print(f"  present: {', '.join(present)}")
    if missing:
        print(f"  absent : {', '.join(missing)}")

    # Report what each voter actually produced, so a panel shows only the voters
    # that carry labels.
    for c in present:
        if c.endswith(("_coarse", "_coarse_h", "_label")):
            n = df[c].astype(str).nunique()
            top = df[c].astype(str).value_counts().head(1)
            print(f"  {c:24s} {n:3d} levels · top {top.index[0]} "
                  f"{top.iloc[0] / len(df) * 100:.1f}%")


if __name__ == "__main__":
    main()
