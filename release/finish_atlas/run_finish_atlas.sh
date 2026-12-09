#!/usr/bin/env bash
# Finish the atlas written by workflows/downstream.nf: the coarsened clustering, the full-cohort UMAP and the marker table
# the released atlas carries.  Run it on the downstream output directory, after workflows/downstream.nf and before
# validation/append_validation_obs.py (on a copy) and release/run_release.sh (docs/finish_atlas.md has the whole order).
#
#   release/finish_atlas/run_finish_atlas.sh [--skip-umap] [--no-install] [--target-k N] [--embedding X_harmony|X_scVI] RUN_DIR
#
#   RUN_DIR   the --outdir of workflows/downstream.nf; holds final_atlas.h5ad.  THE ATLAS IS MODIFIED IN PLACE
#             (obs cluster_relabeled and umap_kept, obsm X_umap, X_umap_harmony, X_umap_scVI); X is not touched.
#             Copy final_atlas.h5ad first if the unfinished atlas has to be kept.
#
# Steps (all work files are written to RUN_DIR/finish_atlas/):
#   1  make_keep_mask.py   keep_mask.npy: drop cells with marker_score_max == 0 and n_methods_agree == 0 (layout only)
#   2  recluster.py        cluster_relabeled.npy, cluster_stats/ (Leiden clusters with >= 100 kept cells; Ward-merged to
#                          --target-k, default 15, only when more survive)
#   3  faiss_umap.py       umap_harmony.npy, umap_scVI.npy  (FAISS kNN, k = 50, min_dist 0.3; random_state=None, NOT bit-reproducible)
#   4  de_markers.py       annotation_de_markers_per_cluster.csv (t-test, top 25 per cluster, kept cells)
#   5  write_atlas.py      the two obs columns and the three obsm embeddings into final_atlas.h5ad, read back and compared
#   6  install             selected_resolution.json, cluster_summary_per_resolution.csv, cluster_composition_per_sample.csv ->
#                          RUN_DIR/07_cluster/stats/, the marker table -> RUN_DIR/08_annotate/marker_score/stats/; a file the
#                          workflow wrote there is kept as <name>.downstream (--no-install skips this step)
#   finish_params.json records every parameter, the interpreter and the package versions.
#
# --skip-umap   steps 3 and the embeddings of step 5 are left out (a quick check of the clustering and the marker table)
# --embedding   the embedding step 06 selected (06_integration_eval/stats/scib_selected_method.txt): the merge and the silhouette of step 2
#               use it and obsm['X_umap'] is its UMAP (default X_harmony)
#
# Environment:  PYTHON   interpreter with the project's dependencies (default: python3)
# Heavy: measured at 1.5 million cells: 136 GB peak memory (request 160 GB), 16 cores, 1 h 09 min (step 4 reads X; step 3 takes about 30 min per embedding): submit it as a batch job.
set -euo pipefail

SKIP_UMAP=0
INSTALL=1
TARGET_K=15
EMBEDDING=X_harmony
while [ $# -gt 0 ]; do
  case "$1" in
    --skip-umap) SKIP_UMAP=1; shift ;;
    --no-install) INSTALL=0; shift ;;
    --target-k) TARGET_K="${2:?--target-k needs a number}"; shift 2 ;;
    --embedding) EMBEDDING="${2:?--embedding needs X_harmony or X_scVI}"; shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    --*) echo "unknown option $1" >&2; exit 3 ;;
    *) break ;;
  esac
done
[ $# -eq 1 ] || { echo "usage: release/finish_atlas/run_finish_atlas.sh [--skip-umap] [--no-install] [--target-k N] [--embedding X_harmony|X_scVI] RUN_DIR" >&2; exit 3; }
case "$EMBEDDING" in X_harmony) PRIMARY=harmony ;; X_scVI) PRIMARY=scVI ;; *) echo "--embedding must be X_harmony or X_scVI" >&2; exit 3 ;; esac
RUN_DIR="$(readlink -f "$1")"
ATLAS="$RUN_DIR/final_atlas.h5ad"
[ -f "$ATLAS" ] || { echo "ABORT: $ATLAS not found (RUN_DIR is the --outdir of workflows/downstream.nf)" >&2; exit 2; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(dirname "$(dirname "$HERE")")"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
W="$RUN_DIR/finish_atlas"
mkdir -p "$W"
ts() { date '+[%H:%M:%S]'; }

echo "$(ts) 1/6 keep mask";  "$PYTHON" "$HERE/make_keep_mask.py" "$ATLAS" "$W"
echo "$(ts) 2/6 recluster";  "$PYTHON" "$HERE/recluster.py" "$ATLAS" "$W" --target-k "$TARGET_K" --embedding "$EMBEDDING"
if [ "$SKIP_UMAP" -eq 0 ]; then
  echo "$(ts) 3/6 UMAP (Harmony)"; "$PYTHON" "$HERE/faiss_umap.py" "$ATLAS" "$W" X_harmony
  echo "$(ts) 3/6 UMAP (scVI)";    "$PYTHON" "$HERE/faiss_umap.py" "$ATLAS" "$W" X_scVI
fi
echo "$(ts) 4/6 marker table"; "$PYTHON" "$HERE/de_markers.py" "$ATLAS" "$W"
echo "$(ts) 5/6 write into the atlas"
if [ "$SKIP_UMAP" -eq 0 ]; then "$PYTHON" "$HERE/write_atlas.py" --atlas "$ATLAS" "$W" --primary-umap "$PRIMARY"
else "$PYTHON" "$HERE/write_atlas.py" --atlas "$ATLAS" "$W" --no-umap; fi

if [ "$INSTALL" -eq 1 ]; then
  echo "$(ts) 6/6 install the statistics tables"
  install_file() {   # install_file SOURCE DIR
    local src="$1" dir="$2" name; name="$(basename "$1")"
    mkdir -p "$dir"
    if [ -e "$dir/$name" ] && [ ! -e "$dir/$name.downstream" ]; then mv "$dir/$name" "$dir/$name.downstream"; fi
    cp "$src" "$dir/$name"
  }
  for f in selected_resolution.json cluster_summary_per_resolution.csv cluster_composition_per_sample.csv; do
    install_file "$W/cluster_stats/$f" "$RUN_DIR/07_cluster/stats"
  done
  install_file "$W/annotation_de_markers_per_cluster.csv" "$RUN_DIR/08_annotate/marker_score/stats"
fi

"$PYTHON" - "$W" "$TARGET_K" "$SKIP_UMAP" "$INSTALL" "$EMBEDDING" <<'PY'
import json, sys, platform
from importlib import metadata
from pathlib import Path
w, target_k, skip_umap, install, embedding = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1", sys.argv[4] == "1", sys.argv[5]
rec = {"steps": ["make_keep_mask", "recluster", "faiss_umap", "de_markers", "write_atlas"],
       "keep_rule": "marker_score_max==0 & n_methods_agree==0", "recluster": {"target_k": target_k, "min_kept": 100, "silhouette_seed": 42, "embedding": embedding},
       "umap": None if skip_umap else {"knn": "faiss IndexHNSWFlat M=32 efConstruction=200 efSearch=96", "n_neighbors": 50,
               "min_dist": 0.3, "spread": 1.0, "init": "spectral", "repulsion_strength": 1.0, "negative_sample_rate": 5,
               "umap_random_state": None, "bit_reproducible": False},
       "marker_table": {"method": "t-test", "top_n": 25, "cells": "kept"}, "installed_into_run_dir": install,
       "python": platform.python_version(),
       "software": {d: metadata.version(d) for d in ("anndata", "scanpy", "numpy", "pandas", "scipy", "scikit-learn", "h5py", "faiss-cpu", "umap-learn")}}
json.dump(rec, open(w / "finish_params.json", "w"), indent=1)
PY
echo "$(ts) done: $W/finish_params.json"
