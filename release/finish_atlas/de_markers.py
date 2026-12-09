#!/usr/bin/env python3
"""Per-cluster marker genes on the coarsened clustering (cluster_relabeled), over the kept cells only.

Writes the table the downstream report reads as 08_annotate/marker_score/stats/annotation_de_markers_per_cluster.csv:
top 25 genes per cluster, columns names, scores, logfoldchanges, pvals, pvals_adj, pct_nz_group, pct_nz_reference, cluster (eight columns;
--record-method adds a ninth column, `method`, naming the test).
The test is a t-test on the log-normalised X (Wilcoxon takes more than six hours at 1.5 million cells; the top-25 ranking
is near-identical for a display table).  With this many cells the p-values are not interpretable: use the gene ranking.

Only X (log-normalised CSR) is read, through h5py; the heavy layers are never loaded.  The atlas is not modified.

Reads  ATLAS.h5ad X, var;  OUTDIR/{cluster_relabeled.npy, keep_mask.npy}
Writes OUTDIR/annotation_de_markers_per_cluster.csv, OUTDIR/de_markers.params.json
Usage: de_markers.py ATLAS.h5ad OUTDIR [--top-n 25]      (memory: about 200 GB at 1.5 million cells)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scforge import validation_io as vio  # noqa: E402

COLUMNS = ["names", "scores", "logfoldchanges", "pvals", "pvals_adj", "pct_nz_group", "pct_nz_reference", "cluster"]
METHOD = "t-test"


def top_markers(adata: ad.AnnData, groupby: str, top_n: int, record_method: bool = False) -> pd.DataFrame:
    sc.tl.rank_genes_groups(adata, groupby=groupby, method=METHOD, tie_correct=False, pts=True, use_raw=False,
                            key_added="rank_genes_groups")
    frames = []
    for grp in adata.obs[groupby].cat.categories:
        df = sc.get.rank_genes_groups_df(adata, group=str(grp)).head(top_n).copy()
        df["cluster"] = str(grp)
        frames.append(df)
    res = pd.concat(frames, ignore_index=True)
    cols = COLUMNS
    if record_method:
        res["method"] = METHOD
        cols = COLUMNS + ["method"]
    for c in cols:
        if c not in res.columns:
            res[c] = np.nan
    return res[cols]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("atlas", type=Path)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--top-n", type=int, default=25)
    ap.add_argument("--record-method", action="store_true", help="add a `method` column (the test used)")
    args = ap.parse_args(argv)
    out = args.outdir

    clab = np.load(out / "cluster_relabeled.npy")
    keep = np.load(out / "keep_mask.npy").astype(bool)
    with h5py.File(args.atlas, "r") as f:
        shape = tuple(f["X"].attrs["shape"])
        if not (len(clab) == len(keep) == shape[0]):
            raise SystemExit(f"cluster_relabeled ({len(clab)}), keep_mask ({len(keep)}) and the atlas ({shape[0]}) differ in length")
        X = sp.csr_matrix((f["X"]["data"][:], f["X"]["indices"][:], f["X"]["indptr"][:]), shape=shape)
        var_names = vio.var_index(f)
    adata = ad.AnnData(X=X[keep])
    adata.var_names = var_names
    adata.obs["cluster_relabeled"] = pd.Categorical([str(x) for x in clab[keep]])
    print(f"DE input: {adata.n_obs:,} cells x {adata.n_vars:,} genes, {adata.obs['cluster_relabeled'].nunique()} clusters", flush=True)

    res = top_markers(adata, "cluster_relabeled", args.top_n, args.record_method)
    target = out / "annotation_de_markers_per_cluster.csv"
    res.to_csv(target, index=False)
    json.dump({"method": METHOD, "tie_correct": False, "top_n": args.top_n, "method_column": bool(args.record_method), "groupby": "cluster_relabeled",
               "cells": int(adata.n_obs), "clusters": int(res["cluster"].nunique())},
              open(out / "de_markers.params.json", "w"), indent=1)
    print(f"wrote {target}: {len(res)} rows, {res['cluster'].nunique()} clusters", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
