"""Export the final atlas h5ad as a Seurat-importable staging bundle (stage 1 of 2).

The published ScForge atlas (``09_consensus/consensus.h5ad``, ~1.59M cells x
38.7k genes, **3.59 billion nonzeros**) is shipped to R/Seurat users as a single
curated ``final_atlas.rds``. That nonzero count exceeds R's ``dgCMatrix`` 32-bit
pointer limit (~2.15B), so a conventional in-memory Seurat object cannot hold it.
The atlas is therefore delivered as a **BPCells-backed Seurat v5** object:
``readRDS('final_atlas.rds')`` returns a fully-functional Seurat object whose
counts/data are memory-mapped from a companion ``final_atlas_bpcells/`` directory
that ships alongside the ``.rds``.

Export is a two-stage handoff:

  stage 1 (this module, Python venv)
      Write a lightweight *staging bundle* -- the parts an R user needs assembled
      cleanly, none of them large:
        * ``metadata.csv.gz`` -- obs, categoricals decoded (painful to parse in R)
        * ``barcodes.tsv.gz`` -- cell order
        * ``features.tsv.gz`` -- symbol / gene_id / feature_type (10x-style)
        * ``reductions.h5``   -- each obsm ``X_*`` as a dense cells x dims dataset
        * ``manifest.json``   -- dims, source h5ad path, counts/data source
                                 mapping, reductions, dropped (redundant) layers
      The giant count/data matrices are NOT exported here: BPCells streams them
      straight from the source h5ad (int64-safe), so peak memory stays tiny.

  stage 2 (``build_seurat_rds.R`` under ``containers/seurat.sif``)
      ``open_matrix_anndata_hdf5`` the source h5ad's ``layers/counts`` and ``X``
      into on-disk BPCells matrices, attach this bundle's metadata + reductions,
      assemble a Seurat v5 object and ``saveRDS``.

Curated == RNA assay only, with ``counts`` (raw integer) and ``data`` (the
atlas's authoritative log-normalised ``X``, shipped as-is, never recomputed --
scanpy's ``normalize_total`` target-sum differs from Seurat's fixed 1e4). The
redundant ``counts_raw`` and ``decontaminated`` layers are dropped by default.

CLI
---
    python export_seurat.py --input consensus.h5ad --out-dir bundle/ \
        [--counts-layer counts] [--data-source X] [--reductions X_pca,X_umap]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem

try:  # sibling helper; optional so the module imports standalone (e.g. pytest)
    from scforge.utils import ensure_dirs, get_logger, get_software_versions
except Exception:  # pragma: no cover - fallback when utils isn't importable
    import logging

    def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
        logging.basicConfig(level=level, stream=sys.stdout)
        return logging.getLogger(name)

    def ensure_dirs(*paths) -> None:
        for p in paths:
            Path(p).mkdir(parents=True, exist_ok=True)

    def get_software_versions() -> dict:
        return {}


def _seurat_reduction_name(obsm_key: str) -> str:
    """Map an obsm key (``X_pca``, ``X_umap_scVI``) to a Seurat reduction name."""
    name = obsm_key[2:] if obsm_key.startswith("X_") else obsm_key
    return name.lower()


def export_seurat_bundle(
    adata_path: str | Path,
    out_dir: str | Path,
    *,
    counts_layer: str = "counts",
    data_source: str = "X",
    reductions: list[str] | None = None,
    reduction_compression: str | None = "gzip",
    created: str | None = None,
    logger=None,
) -> dict:
    """Write a Seurat-importable staging bundle from a finalized atlas h5ad.

    Parameters
    ----------
    adata_path : path to the finalized consensus.h5ad (matrices read here by
                 BPCells in stage 2; recorded in the manifest as ``source_h5ad``).
    out_dir    : directory to write the bundle into (created if absent).
    counts_layer : layer used for the Seurat ``counts`` slot (raw integer counts).
    data_source  : ``"X"`` (default) or a layer name for the Seurat ``data`` slot.
    reductions   : explicit list of obsm keys; default = all ``X_*`` obsm.

    Returns the manifest dict (also written to ``out_dir/manifest.json``).
    """
    logger = logger or get_logger("export_seurat")
    adata_path = Path(adata_path).resolve()
    out = Path(out_dir)
    ensure_dirs(out)

    # Read ONLY obs/var/obsm + layer names via read_elem on an h5py handle.
    # A backed AnnData load (`read_h5ad(backed="r")`) eagerly materializes `.raw`
    # -- another ~3.6B-nnz matrix -- pushing peak RSS past 70 GB and risking OOM.
    # read_elem touches exactly the groups we need, so stage 1 stays a few GB.
    logger.info("Reading obs/var/obsm (read_elem, skipping X/layers/raw) from %s",
                adata_path)
    with h5py.File(adata_path, "r") as f:
        obs = read_elem(f["obs"])
        var = read_elem(f["var"])
        obsm = {k: read_elem(f["obsm"][k]) for k in f["obsm"]} if "obsm" in f else {}
        all_layers = list(f["layers"].keys()) if "layers" in f else []
        has_X = "X" in f
    n_obs, n_var = obs.shape[0], var.shape[0]
    logger.info("Atlas: %d cells x %d genes; layers=%s", n_obs, n_var, all_layers)

    if counts_layer not in all_layers:
        raise ValueError(f"counts layer {counts_layer!r} not in {all_layers}")
    data_is_layer = data_source != "X"
    if data_is_layer and data_source not in all_layers:
        raise ValueError(f"data layer {data_source!r} not in {all_layers}")
    if not data_is_layer and not has_X:
        raise ValueError("data_source='X' but the h5ad has no X group")

    red_keys = reductions if reductions is not None else [
        k for k in obsm if k.startswith("X_")
    ]

    # ---- reductions.h5 (each obsm X_* as dense cells x dims) ---------------
    reductions_path = out / "reductions.h5"
    reduction_map: dict[str, dict] = {}
    with h5py.File(reductions_path, "w") as rgrp:
        for key in red_keys:
            if key not in obsm:
                logger.warning("  reduction %s not in obsm; skipping", key)
                continue
            arr = np.asarray(obsm[key], dtype=np.float32)
            sname = _seurat_reduction_name(key)
            if not sname:
                raise ValueError(f"reduction key {key!r} maps to an empty Seurat name")
            if sname in reduction_map:
                raise ValueError(
                    f"reduction name collision: {key!r} and "
                    f"{reduction_map[sname]['source']!r} both map to {sname!r}")
            rgrp.create_dataset(sname, data=arr, compression=reduction_compression)
            reduction_map[sname] = {"source": key, "dims": int(arr.shape[1])}
            logger.info("  reduction %s -> %s (%d dims)", key, sname, arr.shape[1])

    # ---- features.tsv.gz (10x-style: symbol, id, type) ---------------------
    symbols = var.index.astype(str)
    gene_ids = (var["gene_ids"].astype(str)
                if "gene_ids" in var.columns else symbols)
    feat_types = (var["feature_types"].astype(str)
                  if "feature_types" in var.columns
                  else pd.Series(["Gene Expression"] * n_var, index=var.index))
    pd.DataFrame({"symbol": symbols, "id": np.asarray(gene_ids),
                  "type": np.asarray(feat_types)}).to_csv(
        out / "features.tsv.gz", sep="\t", header=False, index=False,
        compression="gzip")

    # ---- barcodes.tsv.gz ---------------------------------------------------
    pd.Series(obs.index.astype(str)).to_csv(
        out / "barcodes.tsv.gz", header=False, index=False, compression="gzip")

    # ---- metadata.csv.gz (obs; categoricals decoded to strings) ------------
    logger.info("Writing metadata (%d obs columns)", obs.shape[1])
    obs.to_csv(out / "metadata.csv.gz", compression="gzip")

    # ---- manifest.json -----------------------------------------------------
    dropped = [l for l in all_layers
               if l != counts_layer and not (data_is_layer and l == data_source)]
    manifest = {
        "source_h5ad": str(adata_path),
        "created": created,
        "n_cells": int(n_obs),
        "n_genes": int(n_var),
        "nnz_exceeds_int32": True,   # why the object is BPCells-backed
        "assay": {
            "name": "RNA",
            # anndata groups BPCells reads from source_h5ad in stage 2
            "counts": f"layers/{counts_layer}",
            "data": "X" if not data_is_layer else f"layers/{data_source}",
        },
        "reductions": reduction_map,
        "dropped_layers": dropped,
        "files": {
            "reductions": "reductions.h5",
            "features": "features.tsv.gz",
            "barcodes": "barcodes.tsv.gz",
            "metadata": "metadata.csv.gz",
        },
        "software": get_software_versions(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.info("Bundle written to %s (dropped layers: %s)", out, dropped or "none")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="finalized consensus.h5ad")
    parser.add_argument("--out-dir", required=True, help="output staging-bundle dir")
    parser.add_argument("--counts-layer", default="counts",
                        help="layer -> Seurat 'counts' slot (default: counts)")
    parser.add_argument("--data-source", default="X",
                        help="'X' or a layer name -> Seurat 'data' slot (default: X)")
    parser.add_argument("--reductions", default=None,
                        help="comma-separated obsm keys (default: all X_*)")
    parser.add_argument("--created", default=None,
                        help="ISO timestamp to stamp into the manifest")
    args = parser.parse_args()

    reductions = args.reductions.split(",") if args.reductions else None
    export_seurat_bundle(
        args.input, args.out_dir,
        counts_layer=args.counts_layer,
        data_source=args.data_source,
        reductions=reductions,
        created=args.created,
    )


if __name__ == "__main__":
    main()
