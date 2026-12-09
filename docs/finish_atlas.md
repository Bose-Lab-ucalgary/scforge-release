# 🎨 Finishing the atlas: clusters, full-cohort UMAP & DE markers

`workflows/downstream.nf` produces `final_atlas.h5ad`. Before validation and release packaging, `release/finish_atlas/run_finish_atlas.sh` adds the coarsened cluster labels (`obs['cluster_relabeled']`, `obs['umap_kept']`), full-cohort UMAPs (`obsm['X_umap']`, `X_umap_harmony`, `X_umap_scVI`), clustering summaries (`07_cluster/stats/`), and top-25 per-cluster markers (`08_annotate/marker_score/stats/annotation_de_markers_per_cluster.csv`).

## 🔗 Execution order

```
workflows/downstream.nf ──► release/finish_atlas/run_finish_atlas.sh RUN_DIR ──► validation/append_validation_obs.py (on COPY) ──► release/run_release.sh
```

> ⚠️ **In-place edit:** `run_finish_atlas.sh` updates `RUN_DIR/final_atlas.h5ad` in place through h5py. Copy `final_atlas.h5ad` first if you need to keep the un-finished workflow output.

```bash
PYTHON=$PY release/finish_atlas/run_finish_atlas.sh /path/to/downstream_out
```

Pass `--embedding X_scVI` if you want Ward merging, silhouettes, and the primary `obsm['X_umap']` computed in `X_scVI` rather than `X_harmony`.

## ⚙️ Steps

| Step | Script | Action | Output (`RUN_DIR/finish_atlas/`) |
|---|---|---|---|
| 1 | `make_keep_mask.py` | Flags low-information tail cells (`marker_score_max == 0` and `n_methods_agree == 0`) to omit from UMAP/clustering without deleting them from the atlas | `keep_mask.npy` |
| 2 | `recluster.py` | Keeps Leiden clusters with >= 100 kept cells, Ward-merges centroids down to `--target-k` (15) if needed, assigns stray kept cells to the nearest cluster, and marks dropped cells `NA` | `cluster_relabeled.npy`, `recluster_selection.json`, `cluster_stats/` |
| 3 | `faiss_umap.py` | Builds full-cohort UMAPs on `X_harmony` and `X_scVI` via FAISS HNSW (`k = 50`, `min_dist = 0.3`, spectral init) with `NaN` for dropped cells | `umap_harmony.npy`, `umap_scVI.npy`, `*.params.json` |
| 4 | `de_markers.py` | Computes top 25 genes per `cluster_relabeled` cluster on kept cells (t-test on log-normalized `X`) | `annotation_de_markers_per_cluster.csv` |
| 5 | `write_atlas.py` | Writes `cluster_relabeled`, `umap_kept`, and the three UMAP arrays into `final_atlas.h5ad` via h5py and verifies read-back equality | |
| 6 | `run_finish_atlas.sh` | Copies cluster stats and DE markers into `07_cluster/stats/` and `08_annotate/marker_score/stats/` (backing up prior workflow files as `*.downstream`) | `finish_params.json` |

At full scale, Leiden yields many micro-clusters of noise cells, so dropping clusters below 100 kept cells and capping at 15 via Ward merging produces a clean overview partition (`ward_merge_applied` in `selected_resolution.json` records whether merging ran).

## Determinism

`faiss_umap.py` runs UMAP with `random_state=None` over a multi-threaded HNSW graph, so coordinates rotate or shift across runs while preserving neighborhood structure. The keep mask, clustering, and DE marker table are deterministic given the input atlas.

## Resources

At 1.59M cells, submit `run_finish_atlas.sh` as a batch job requesting 16 cores and 160 GB RAM (measured peak 136 GB, ~70 min total: 14 s keep mask, 23 s recluster, 30 min Harmony UMAP, 24 min scVI UMAP, 10 min DE markers, 12 s HDF5 write).

Tests: `tests/release/test_finish_atlas.py` and `tests/release/test_make_keep_mask.py`.
