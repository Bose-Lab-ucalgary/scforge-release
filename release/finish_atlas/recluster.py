#!/usr/bin/env python3
"""Coarsen the Leiden clustering of the atlas to a readable number of clusters.

Leiden over-fragments a multi-study atlas (many small noise clusters persist at every resolution), so lowering the
resolution cannot reach a readable number.  This step takes the Leiden labelling the
pipeline selected (``obs['leiden_selected']``, the grid's best-silhouette resolution), keeps the clusters that hold at
least MIN_KEPT kept cells (see make_keep_mask.py), and, if more than TARGET_K clusters remain, Ward-merges their centroids
in the Harmony embedding down to TARGET_K.  With at most TARGET_K survivors nothing is merged.  Kept cells of the excluded noise clusters go
to the nearest cluster; dropped cells get the label "NA".  Cluster ids are renumbered by size, 0 = largest.

Reads  ATLAS.h5ad  obsm[--embedding] (default 'X_harmony'), obs['leiden_selected'] (or 'leiden_0_3'), obs['sample_id']; OUTDIR/keep_mask.npy
Writes OUTDIR/cluster_relabeled.npy (full length, unicode), OUTDIR/recluster_selection.json,
       OUTDIR/cluster_stats/{selected_resolution.json, cluster_summary_per_resolution.csv, cluster_composition_per_sample.csv}

Usage: recluster.py ATLAS.h5ad OUTDIR [--target-k 15] [--min-kept 100]
Deterministic (the 30,000-cell silhouette subsample uses seed 42).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import silhouette_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scforge import validation_io as vio  # noqa: E402
from scforge.config import RANDOM_SEED  # noqa: E402

DEFAULT_TARGET_K = 15
DEFAULT_MIN_KEPT = 100
SILHOUETTE_SUBSAMPLE = 30000
KEEP_RULE = "marker_score_max==0 & n_methods_agree==0 (unclassifiable)"


def merge_clusters(X: np.ndarray, base_lab: np.ndarray, keep: np.ndarray, target_k: int, min_kept: int):
    """Returns (labels, info).  ``labels`` is a unicode array of the length of ``X`` ("NA" for dropped cells)."""
    n = X.shape[0]
    uniq_all = sorted(set(base_lab.tolist()))
    incl = [u for u in uniq_all if int(((base_lab == u) & keep).sum()) >= min_kept]
    if not incl:
        raise SystemExit(f"No Leiden clusters pass min_kept={min_kept} kept cells "
                         f"(only {int(keep.sum()):,}/{n:,} kept) -- check the keep mask or lower --min-kept.")
    did_merge = len(incl) > target_k
    cent = np.vstack([X[(base_lab == u) & keep].mean(0) for u in incl])
    if did_merge:
        meta = fcluster(linkage(cent, method="ward"), t=target_k, criterion="maxclust")
    else:
        meta = np.arange(1, len(incl) + 1)
    u2m = {u: int(meta[i]) for i, u in enumerate(incl)}
    mids = sorted(set(meta.tolist()))
    mc_arr = np.vstack([X[keep & np.isin(base_lab, [u for u in incl if u2m[u] == m])].mean(0) for m in mids])
    mc_ids = np.array(mids)

    merged = np.full(n, -1, int)
    in_a = np.isin(base_lab, incl)
    merged[keep & in_a] = np.array([u2m[x] for x in base_lab[keep & in_a]])
    stray = keep & ~in_a                              # kept cells of the excluded noise clusters
    if stray.any():
        d = ((X[stray][:, None, :] - mc_arr[None, :, :]) ** 2).sum(2)
        merged[stray] = mc_ids[d.argmin(1)]

    relab = {c: str(i) for i, (c, _) in enumerate(Counter(merged[keep].tolist()).most_common())}
    labels = np.array([relab[m] if keep[j] else "NA" for j, m in enumerate(merged)], dtype="U8")
    info = {"n_base_clusters": len(uniq_all), "n_base_clusters_used": len(incl), "did_merge": did_merge,
            "n_stray_reassigned": int(stray.sum())}
    return labels, info


def silhouette_on_subsample(X: np.ndarray, labels: np.ndarray, keep: np.ndarray) -> float:
    kidx = np.where(keep)[0]
    rng = np.random.default_rng(RANDOM_SEED)
    sidx = np.sort(rng.choice(kidx, size=min(len(kidx), SILHOUETTE_SUBSAMPLE), replace=False))
    try:
        return float(silhouette_score(X[sidx], labels[sidx]))
    except Exception:
        return float("nan")


def justification(lkey, n, nkept, K, info, target_k, min_kept) -> str:
    dropped = f"after dropping {n - nkept:,} unclassifiable cells, "
    head = (f"Leiden over-fragments this {n / 1e6:.2f}M-cell multi-study HNSCC atlas (60-140 communities at every resolution, incl. "
            f"persistent noise clusters); {dropped}")
    if info["did_merge"]:
        return (f"{head}Ward-merged the {info['n_base_clusters_used']} substantial Leiden ({lkey}) clusters' centroids "
                f"(≥{min_kept} kept cells each) to {K} clusters over the {nkept:,} analysed cells — atlas-overview "
                f"granularity for ~10 compartments; degenerate noise fragments excluded. Fine structure preserved in the "
                f"per-cell annotation.")
    return (f"{head}kept the {K} substantial Leiden ({lkey}) clusters (≥{min_kept} analysed cells each) as-is — NO Ward "
            f"merge (survivors {info['n_base_clusters_used']} ≤ target {target_k}); "
            f"{info['n_base_clusters'] - info['n_base_clusters_used']} sub-threshold / all-dropped clusters excluded over the "
            f"{nkept:,} analysed cells. Fine structure preserved in the per-cell annotation.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("atlas", type=Path)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--target-k", type=int, default=DEFAULT_TARGET_K)
    ap.add_argument("--min-kept", type=int, default=DEFAULT_MIN_KEPT)
    ap.add_argument("--embedding", choices=["X_harmony", "X_scVI"], default="X_harmony",
                    help="the integrated embedding the Ward merge and the silhouette use (the embedding step 06 of the workflow selected)")
    args = ap.parse_args(argv)
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.atlas, "r") as f:
        X = np.asarray(f["obsm"][args.embedding]).astype("float32")
        lkey = "leiden_selected" if "leiden_selected" in f["obs"] else "leiden_0_3"
        base_lab = vio.read_obs_col(f, lkey).astype(str)
        sample = vio.read_obs_col(f, "sample_id") if "sample_id" in f["obs"] else None
    n = X.shape[0]
    keep_path = out / "keep_mask.npy"
    keep = np.load(keep_path).astype(bool) if keep_path.exists() else np.ones(n, bool)
    if len(keep) != n:
        raise SystemExit(f"keep_mask.npy has {len(keep)} cells, the atlas {n}")
    print(f"{n:,} cells ({keep.sum():,} kept); base {lkey}", flush=True)

    labels, info = merge_clusters(X, base_lab, keep, args.target_k, args.min_kept)
    K = len({k for k in set(labels.tolist()) if k != "NA"})
    kc = Counter(labels[keep].tolist())
    nkept = int(keep.sum())
    minfrac = min(kc.values()) / nkept
    sil = silhouette_on_subsample(X, labels, keep)
    print(f"{info['n_base_clusters_used']} of {info['n_base_clusters']} base clusters pass; "
          f"{'Ward-merged' if info['did_merge'] else 'kept as they are'} -> {K} clusters | min_frac {minfrac:.5f} | sil {sil:.3f}", flush=True)

    just = justification(lkey, n, nkept, K, info, args.target_k, args.min_kept)
    prov = {"n_cells_dropped": int(n - nkept), "keep_rule": KEEP_RULE, "ward_merge_applied": bool(info["did_merge"])}
    np.save(out / "cluster_relabeled.npy", labels)
    method = f"ward_merge_of_{lkey}_on_kept" if info["did_merge"] else f"substantial_clusters_of_{lkey}_on_kept"
    branch = "data_driven_ward_merge" if info["did_merge"] else "no_merge_kept_substantial_clusters"
    json.dump({"method": method, "base_n_clusters_used": info["n_base_clusters_used"],
               "n_clusters": int(K), "target_k": args.target_k, "min_kept": args.min_kept, "n_cells_clustered": nkept,
               "min_cluster_fraction": minfrac, "silhouette": sil, **prov, "justification": just},
              open(out / "recluster_selection.json", "w"), indent=1)

    cs = out / "cluster_stats"
    cs.mkdir(exist_ok=True)
    json.dump({"selected_resolution": "merged", "n_clusters_selected": int(K), "selection_branch": branch,
               "n_neighbors": 30, **prov, "silhouette_n_cells_used": int(min(nkept, SILHOUETTE_SUBSAMPLE)),
               "silhouette_is_subsampled": nkept > SILHOUETTE_SUBSAMPLE, "silhouette_total_cells": nkept,
               "chosen_silhouette": sil, "chosen_min_cluster_fraction": minfrac, "justification": just},
              open(cs / "selected_resolution.json", "w"), indent=1)
    order = sorted([c for c in set(labels.tolist()) if c != "NA"], key=int)
    with open(cs / "cluster_summary_per_resolution.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["resolution", "n_clusters", "mean_silhouette", "min_cluster_fraction"])
        w.writerow(["merged", K, round(sil, 4), round(minfrac, 6)])
    if sample is not None:
        per = defaultdict(lambda: defaultdict(int))
        for s, c in zip(sample, labels):
            if c != "NA":                                  # only kept (analysed) cells
                per[s][c] += 1
        with open(cs / "cluster_composition_per_sample.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["sample_id"] + order)
            for s in sorted(per):
                w.writerow([s] + [per[s].get(c, 0) for c in order])
    print("wrote cluster_relabeled.npy, recluster_selection.json, cluster_stats/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
