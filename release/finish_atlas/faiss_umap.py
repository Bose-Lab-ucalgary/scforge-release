#!/usr/bin/env python3
"""Full-cohort UMAP of one embedding by an approximate (FAISS HNSW) k-nearest-neighbour graph.

scanpy's neighbours (pynndescent) is pathologically slow, and segfaults, at 1.5 million cells (bin/05_integrate.py therefore
lays out a 200,000-cell subsample).  Here the kNN graph comes from a FAISS HNSW index and umap-learn lays it out
(``precomputed_knn``), which takes 20 to 30 minutes on 12 cores.  The layout is computed on the kept cells only
(make_keep_mask.py) and scattered back into a full-length array, NaN for the dropped cells, so that rows stay aligned
with the atlas obs.

A large n_neighbors (50) and min_dist 0.3 suppress the 'lace' artifact of the low-information tail: weak-signal cells
reconnect to the main mass instead of chaining into filaments.

NOT bit-reproducible: UMAP runs with random_state=None (parallel SGD) and the HNSW build is multi-threaded, so each run gives a
different layout of the same graph structure.  Cluster structure and neighbourhoods are preserved, coordinates are not.

Reads  ATLAS.h5ad obsm[EMBEDDING]; OUTDIR/keep_mask.npy (optional: without it every cell is laid out)
Writes OUTDIR/umap_<EMBEDDING without X_>.npy (float32, n_cells x 2) and OUTDIR/umap_<...>.params.json

Usage: faiss_umap.py ATLAS.h5ad OUTDIR EMBEDDING [--k 50] [--min-dist 0.3] [--spread 1.0] [--init spectral]
                     [--repulsion 1.0] [--neg-sample-rate 5]          (EMBEDDING: X_harmony or X_scVI)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

DEFAULTS = {"k": 50, "min_dist": 0.3, "spread": 1.0, "init": "spectral", "repulsion_strength": 1.0, "negative_sample_rate": 5}
HNSW = {"M": 32, "efConstruction": 200, "efSearch": 96}


def faiss_knn(X: np.ndarray, k: int):
    """Approximate k nearest neighbours (self included) of every row: (indices int64, distances float32)."""
    import faiss

    faiss.omp_set_num_threads(faiss.omp_get_max_threads())
    index = faiss.IndexHNSWFlat(X.shape[1], HNSW["M"])
    index.hnsw.efConstruction = HNSW["efConstruction"]
    index.add(X)
    index.hnsw.efSearch = HNSW["efSearch"]
    sq_dist, idx = index.search(X, k)                      # squared L2
    return idx.astype("int64"), np.sqrt(np.maximum(sq_dist, 0)).astype("float32")


def layout(X: np.ndarray, p: dict) -> np.ndarray:
    import umap

    knn_idx, knn_dist = faiss_knn(X, p["k"])
    reducer = umap.UMAP(n_neighbors=p["k"], min_dist=p["min_dist"], spread=p["spread"], init=p["init"],
                        repulsion_strength=p["repulsion_strength"], negative_sample_rate=p["negative_sample_rate"],
                        precomputed_knn=(knn_idx, knn_dist), random_state=None, verbose=True)
    return np.asarray(reducer.fit_transform(X), dtype="float32")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("atlas", type=Path)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("embedding", choices=["X_harmony", "X_scVI"])
    ap.add_argument("--k", type=int, default=DEFAULTS["k"])
    ap.add_argument("--min-dist", type=float, default=DEFAULTS["min_dist"])
    ap.add_argument("--spread", type=float, default=DEFAULTS["spread"])
    ap.add_argument("--init", default=DEFAULTS["init"])
    ap.add_argument("--repulsion", type=float, default=DEFAULTS["repulsion_strength"])
    ap.add_argument("--neg-sample-rate", type=int, default=DEFAULTS["negative_sample_rate"])
    args = ap.parse_args(argv)
    p = {"k": args.k, "min_dist": args.min_dist, "spread": args.spread, "init": args.init,
         "repulsion_strength": args.repulsion, "negative_sample_rate": args.neg_sample_rate}
    args.outdir.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.atlas, "r") as f:
        x_full = np.ascontiguousarray(np.asarray(f["obsm"][args.embedding]).astype("float32"))
    n_full = x_full.shape[0]
    keep_path = args.outdir / "keep_mask.npy"
    keep = np.load(keep_path).astype(bool) if keep_path.exists() else None
    X = np.ascontiguousarray(x_full[keep]) if keep is not None else x_full
    print(f"{X.shape[0]:,} of {n_full:,} cells x {X.shape[1]} dims from {args.embedding} | {p}", flush=True)

    t = time.time()
    emb2d = layout(X, p)
    print(f"  kNN + UMAP in {time.time() - t:.0f}s", flush=True)
    if keep is not None:
        full = np.full((n_full, 2), np.nan, "float32")
        full[keep] = emb2d
        emb2d = full

    name = "umap_" + args.embedding.replace("X_", "")
    out = args.outdir / f"{name}.npy"
    tmp = out.with_suffix(".npy.tmp")
    with open(tmp, "wb") as fh:                              # a file handle: np.save would append .npy to the name
        np.save(fh, emb2d)
    os.replace(tmp, out)
    json.dump({"embedding": args.embedding, **p, "hnsw": HNSW, "knn": "faiss IndexHNSWFlat", "umap_random_state": None,
               "layout_cells": int(X.shape[0]), "atlas_cells": int(n_full),
               "bit_reproducible": False}, open(args.outdir / f"{name}.params.json", "w"), indent=1)
    print(f"wrote {out}: {int(np.isfinite(emb2d).all(1).sum()):,}/{n_full:,} finite rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
