#!/usr/bin/env python
"""One pass over the 44 GB atlas -> every atlas-derived figure cache.

Figures 3, 4, 5 and 6 all need slices of the same object, so they are extracted
together rather than re-reading a 3.59-billion-nonzero CSR matrix per figure.

Emitted to $HNSCOPE_CACHE_DIR:
  obs.parquet            per-cell UMAP, compartment, confidence, study, HPV  (Fig 3, 6)
  hpv_gene_atlas.parquet CONSERVATIVE per-gene viral UMIs, all 80 HPV genes   (Fig 4a,b)
  hpv_compartment.parquet conservative viral UMIs by compartment             (Fig 4g)
  marker_expr.parquet    marker gene mean expression + pct by compartment    (Fig 3e)

The per-gene extraction is the expensive part: it streams the counts_raw layer in
row blocks and keeps only the 80 HPV columns plus the marker columns, so memory
stays flat regardless of atlas size.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S

import h5py
import numpy as np
import pandas as pd


# canonical compartment markers for the Fig 3e dot plot
MARKERS = {
    "T cell": ["CD3D", "CD3E", "TRAC"],
    "NK": ["NKG7", "GNLY", "KLRD1"],
    "B cell": ["MS4A1", "CD79A", "IGHM"],
    "Myeloid": ["LYZ", "CD68", "CST3"],
    "Mast": ["TPSAB1", "CPA3"],
    "Epithelial": ["EPCAM", "KRT5", "KRT14"],
    "Fibroblast": ["COL1A1", "DCN", "LUM"],
    "Endothelial": ["PECAM1", "VWF", "CLDN5"],
    "Pericyte": ["RGS5", "ACTA2"],
}


def cat(f, key):
    g = f[f"obs/{key}"]
    if isinstance(g, h5py.Group):
        cats = [c.decode() if isinstance(c, bytes) else str(c) for c in g["categories"][:]]
        return pd.Categorical.from_codes(g["codes"][:], cats)
    v = g[:]
    return np.array([x.decode() if isinstance(x, bytes) else x for x in v]) \
        if v.dtype.kind == "S" else v


def main():
    ATLAS, CACHE = S.atlas_path(), S.cache_dir()
    with h5py.File(ATLAS, "r") as f:
        names = np.array([x.decode() if isinstance(x, bytes) else str(x)
                          for x in f["var/_index"][:]])
        n_cells = f["layers/counts_raw"].attrs["shape"][0]

        # ---------------------------------------------------------- obs slice
        obs = pd.DataFrame({
            "sample_id": cat(f, "sample_id"),
            "compartment": cat(f, "consensus_coarse"),
            "confidence": cat(f, "confidence"),
            "study": cat(f, "geo_series") if "geo_series" in f["obs"] else cat(f, "study_accession"),
            "hpv_status": cat(f, "hpv_status") if "hpv_status" in f["obs"] else np.array([""] * n_cells),
        })
        for extra in ["cluster_relabeled", "consensus3_label", "l2_subtype",
                      "malignant_call", "hpv_cell_infected", "leiden_cluster"]:
            if extra in f["obs"]:
                obs[extra] = cat(f, extra)
        um = f["obsm/X_umap"][:]
        obs["umap1"], obs["umap2"] = um[:, 0], um[:, 1]
        obs.to_parquet(CACHE / "obs.parquet")
        print("obs.parquet", obs.shape, flush=True)

        # ------------------------------------------------- columns of interest
        hpv_idx = {i: names[i] for i in range(len(names)) if names[i].startswith("HPV")}
        mk_list = sorted({g for v in MARKERS.values() for g in v})
        mk_idx = {i: names[i] for i in range(len(names)) if names[i] in mk_list}
        want = np.array(sorted(set(hpv_idx) | set(mk_idx)))
        col_pos = {c: k for k, c in enumerate(want)}
        print(f"tracking {len(hpv_idx)} HPV + {len(mk_idx)} marker columns", flush=True)

        # O(1) lookups (np.isin would sort a ~100M-element block per chunk)
        keep_mask = np.zeros(len(names), dtype=bool)
        keep_mask[want] = True
        col_map = np.full(len(names), -1, dtype=np.int32)
        col_map[want] = np.arange(len(want), dtype=np.int32)

        # ------------------------------- stream counts_raw, keep only those cols
        grp = f["layers/counts_raw"]
        indptr, indices, data = grp["indptr"], grp["indices"], grp["data"]
        dense = np.zeros((n_cells, len(want)), dtype=np.float32)

        # 10k rows/chunk: at ~2.3k nonzeros per cell a 50k chunk would pull ~115M
        # entries at once
        BLOCK = 10_000
        for start in range(0, n_cells, BLOCK):
            stop = min(start + BLOCK, n_cells)
            p0, p1 = int(indptr[start]), int(indptr[stop])
            if p1 <= p0:
                continue
            idx = indices[p0:p1]
            keep = keep_mask[idx]
            if not keep.any():
                continue
            rows = np.repeat(np.arange(start, stop, dtype=np.int64),
                             np.diff(indptr[start:stop + 1].astype(np.int64)))
            r = rows[keep]
            cc = col_map[idx[keep]]
            v = data[p0:p1][keep]
            np.add.at(dense, (r, cc), v)
            del idx, keep, rows, r, cc, v
            if (start // BLOCK) % 20 == 0:
                print(f"  {stop:,}/{n_cells:,}", flush=True)

    # ------------------------------------------------------------- per-gene HPV
    hpv_cols = [col_pos[i] for i in sorted(hpv_idx)]
    hpv_names = [hpv_idx[i] for i in sorted(hpv_idx)]
    sub = dense[:, hpv_cols]
    pd.DataFrame({
        "gene": hpv_names,
        "strain": [n.split("_")[0] for n in hpv_names],
        "orf": ["_".join(n.split("_")[1:]) for n in hpv_names],
        "umis": sub.sum(axis=0).astype(np.int64),
        "cells": (sub > 0).sum(axis=0).astype(np.int64),
    }).to_parquet(CACHE / "hpv_gene_atlas.parquet")
    print("hpv_gene_atlas.parquet written; total =", int(sub.sum()), flush=True)

    # ------------------------------------------------------ viral by compartment
    obs["hpv_umi"] = sub.sum(axis=1)
    (obs.groupby("compartment", observed=True)
        .agg(umis=("hpv_umi", "sum"),
             pos_cells=("hpv_umi", lambda s: int((s > 0).sum())),
             n_cells=("hpv_umi", "size"))
        .reset_index().to_parquet(CACHE / "hpv_compartment.parquet"))

    # ------------------------------------------------------------ marker matrix
    rows = []
    for comp, g in obs.groupby("compartment", observed=True):
        m = obs.compartment.values == comp
        for gene in mk_list:
            if gene not in names:
                continue
            j = col_pos[int(np.where(names == gene)[0][0])]
            vals = dense[m, j]
            rows.append({"compartment": str(comp), "gene": gene,
                         "mean_expr": float(np.log1p(vals).mean()),
                         "pct": float((vals > 0).mean() * 100)})
    pd.DataFrame(rows).to_parquet(CACHE / "marker_expr.parquet")
    print("done", flush=True)


if __name__ == "__main__":
    main()
