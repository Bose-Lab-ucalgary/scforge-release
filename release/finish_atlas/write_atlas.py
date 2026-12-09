#!/usr/bin/env python3
"""Write the results of release/finish_atlas into the atlas h5ad, IN PLACE, without touching X, layers, var or uns:

  obs['cluster_relabeled']  categorical  the coarsened clustering (recluster.py); "NA" for the dropped cells
  obs['umap_kept']          bool         the keep mask (make_keep_mask.py)
  obsm['X_umap_harmony']    float32      full-cohort FAISS UMAP of X_harmony (faiss_umap.py), NaN for dropped cells
  obsm['X_umap_scVI']       float32      full-cohort FAISS UMAP of X_scVI
  obsm['X_umap']            float32      = X_umap_harmony, or X_umap_scVI with --primary-umap scVI (the primary view of the figures)

The file is modified in place: give it a copy when the original has to stay (the 44 GB file takes a few minutes to copy).
Same-shape embeddings are written into the existing datasets (the HDF5 layout, and so a cheap rsync delta, is preserved).
Idempotent.  Every written value is read back and compared.

Reads  OUTDIR/{keep_mask.npy, cluster_relabeled.npy, umap_harmony.npy, umap_scVI.npy}
Usage: write_atlas.py --atlas ATLAS.h5ad OUTDIR [--no-umap]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scforge import h5ad_write as hw  # noqa: E402
from scforge import validation_io as vio  # noqa: E402

def umap_plan(primary: str = "harmony") -> dict:
    """obsm key -> work file; ``X_umap`` is the UMAP of the primary embedding (``harmony`` or ``scVI``)."""
    if primary not in ("harmony", "scVI"):
        raise ValueError(f"primary must be 'harmony' or 'scVI', got {primary!r}")
    return {"X_umap": f"umap_{primary}.npy", "X_umap_harmony": "umap_harmony.npy", "X_umap_scVI": "umap_scVI.npy"}


UMAP_PLAN = umap_plan("harmony")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--atlas", type=Path, required=True, help="the atlas h5ad, modified IN PLACE (give a copy)")
    ap.add_argument("outdir", type=Path, help="the directory of the other finish_atlas steps")
    ap.add_argument("--no-umap", action="store_true", help="write only the two obs columns")
    ap.add_argument("--primary-umap", choices=["harmony", "scVI"], default="harmony",
                    help="the embedding whose UMAP is obsm['X_umap'] (default harmony)")
    args = ap.parse_args(argv)
    out = args.outdir

    clab = np.load(out / "cluster_relabeled.npy")
    keep = np.load(out / "keep_mask.npy").astype(bool)
    with h5py.File(args.atlas, "r") as f:
        n = hw._n_obs(f)
    if not (len(clab) == len(keep) == n):
        raise SystemExit(f"cluster_relabeled ({len(clab)}), keep_mask ({len(keep)}) and the atlas ({n}) differ in length: "
                         "the steps were run on another atlas; nothing is written")
    umaps = {}
    if not args.no_umap:
        for key, fname in umap_plan(args.primary_umap).items():
            arr = np.load(out / fname).astype("float32")
            if arr.shape != (n, 2):
                raise SystemExit(f"{fname}: shape {arr.shape}, expected ({n}, 2); nothing is written")
            umaps[key] = arr

    hw.append_obs_categorical(args.atlas, "cluster_relabeled", clab.astype(str))
    hw.append_obs_bool(args.atlas, "umap_kept", keep)
    print("wrote obs cluster_relabeled and umap_kept", flush=True)
    for key, arr in umaps.items():
        print(f"  obsm[{key}]: {hw.set_obsm(args.atlas, key, arr)}", flush=True)

    with h5py.File(args.atlas, "r") as f:                        # read back
        back = vio.read_obs_col(f, "cluster_relabeled")
        assert (back == clab.astype(str)).all(), "cluster_relabeled differs on read-back"
        assert (vio.read_obs_col(f, "umap_kept").astype(bool) == keep).all(), "umap_kept differs on read-back"
        for key, arr in umaps.items():
            got = f["obsm"][key][:]
            assert got.shape == arr.shape and np.array_equal(got, arr, equal_nan=True), f"obsm[{key}] differs on read-back"
    print(f"verified read-back: {len(set(clab.tolist()) - {'NA'})} clusters, {int(keep.sum()):,} kept cells, "
          f"{len(umaps)} embeddings", flush=True)
    print("WRITE_ATLAS_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
