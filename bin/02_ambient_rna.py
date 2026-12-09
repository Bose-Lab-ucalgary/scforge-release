"""
Step 02: Ambient RNA removal (per sample): CellBender or an explicit no-op.

``--ambient-method cellbender`` runs CellBender ``remove-background`` on the raw
Cell Ranger matrix inside its container and folds the corrected counts back onto
the QC-filtered cells (HPV features are corrected with the rest of the matrix).
``--ambient-method none`` is the no-op.

Corrected counts are stored in adata.layers["decontaminated"]. (The obs columns
``decontX_contamination`` / ``decontX_clusters`` hold the CellBender-derived per-cell
contamination proxy, or 0 for the no-op.)

Provenance: adata.uns["ambient_correction"] = {"method", "applied",
"reason"} always records whether correction *actually* happened. For the no-op,
layer["decontaminated"] is an UNCORRECTED copy of the raw counts (also aliased as
layer["counts_raw"]); the layer key is retained only because downstream
consumers (03, 05) gate on its presence.

Persistence: before producing the corrected output, a "before" checkpoint
is written next to it as <output_stem>.pre_ambient.h5ad with raw counts
unchanged and the contamination estimate tagged in .obs.

Outputs
-------
  data/    <sample_id>_ambient.h5ad
           <sample_id>_ambient.pre_ambient.h5ad  (before-checkpoint)
  figures/ ambient_contamination_fraction_per_sample.pdf/png
           ambient_contamination_histogram.pdf/png
           ambient_marker_before_after.pdf/png
           ambient_top_contaminant_genes.pdf/png
           ambient_delta_heatmap.pdf/png
  stats/   ambient_per_sample_summary.csv
           ambient_per_cell.csv.gz
           ambient_gene_level_correction.csv
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse

from scforge.config import (
    HNSCC_MARKERS,
    FIG_FULL_WIDTH_IN,
    FIG_1P5_COL_IN,
    FIG_SINGLE_COL_IN,
)
from scforge.figure_utils import (
    HNSCC_PALETTE,
    SEQUENTIAL_CMAP,
    despine,
    save_fig,
    save_json,
    save_stats,
    set_journal_style,
)
from scforge.utils import (
    Timer,
    ensure_dirs,
    get_logger,
    get_software_versions,
    load_cellranger_matrix,
    save_h5ad,
)

LOG = get_logger("02_ambient_rna")

# Key marker genes for showing before/after decontamination
# We check leakage of cell-type specific markers into non-expressing types
MARKER_CHECK_GENES = [
    "EPCAM",   # epithelial
    "CD3D",    # T cell
    "CD79A",   # B cell
    "COL1A1",  # fibroblast
    "PECAM1",  # endothelial
    "CD14",    # myeloid
    "KIT",     # mast
]


# Default path to the prebuilt CellBender apptainer image. The CellBender
# correction runs ENTIRELY inside this sif (no system install of cellbender).
# The workflow always passes --cellbender-sif (params.downstream_cellbender_sif);
# SCFORGE_CELLBENDER_SIF is the fallback for running this script by hand.
DEFAULT_CELLBENDER_SIF = os.environ.get("SCFORGE_CELLBENDER_SIF", "cellbender_0.3.0.sif")
CELLBENDER_VERSION = "0.3.0"


# ============================================================================
# CELLBENDER WRAPPER (real ambient-RNA correction, run inside the apptainer sif)
# ============================================================================

def build_cellbender_command(
    sif: str | Path,
    raw_h5: str | Path,
    out_h5: str | Path,
    expected_cells: int | None,
    epochs: int,
    cuda: bool = False,
    num_training_tries: int = 2,
    extra_binds: list[str] | None = None,
) -> list[str]:
    """
    Build the ``apptainer exec`` argv that runs ``cellbender remove-background``
    inside the sif on the sample's raw (un-filtered) Cell Ranger matrix.

    The raw-matrix dir and the output dir are bind-mounted so the container can
    read the input and write the output. Paths are resolved to absolutes.

    CPU is the default (no ``--cuda``); pass ``cuda=True`` to add ``--cuda``.
    """
    sif = str(Path(sif).resolve())
    raw_h5 = Path(raw_h5).resolve()
    out_h5 = Path(out_h5).resolve()

    bind_dirs = {str(raw_h5.parent), str(out_h5.parent)}
    if extra_binds:
        bind_dirs.update(str(Path(b).resolve()) for b in extra_binds)

    cmd: list[str] = ["apptainer", "exec", "--cleanenv"]
    # --nv must be an apptainer-exec flag (before the sif) so the container can
    # see the host GPU; without it, torch.cuda.is_available() is False inside the
    # sif and the cellbender `--cuda` request finds no device. Only added when GPU
    # is requested.
    if cuda:
        cmd.append("--nv")
    for b in sorted(bind_dirs):
        cmd += ["-B", b]
    cmd += [
        sif,
        "cellbender", "remove-background",
        "--input", str(raw_h5),
        "--output", str(out_h5),
        "--epochs", str(int(epochs)),
        # CellBender's own auto-retry of training: recovers stochastic ELBO /
        # "Fewer than 4 cells passed to encoder minibatch" RNG failures inside one
        # job (cheaper than a full Nextflow retry).
        "--num-training-tries", str(int(num_training_tries)),
    ]
    # --expected-cells is OPTIONAL and only passed when we have a RELIABLE prior.
    # Omitting it lets CellBender auto-estimate cells from the UMI curve -- the correct
    # behavior for degenerate low-complexity libraries where the Cell Ranger count is
    # inflated by ambient (forcing a wrong value collapses CellBender's empty-droplet
    # prior -> ZeroDivisionError in _trim_noiseless_features). We NEVER pass the post-QC
    # n_obs. See _resolve_expected_cells. --total-droplets-included is
    # intentionally left UNSET (CellBender auto-sizes the analysis window; a fixed value
    # mis-fits the cohort's ~600x cell-count spread and can shrink the empty band).
    if expected_cells is not None:
        cmd += ["--expected-cells", str(int(expected_cells))]
    if cuda:
        cmd.append("--cuda")
    return cmd


def _invoke_cellbender(cmd: list[str], cwd: str | Path) -> None:
    """Run the apptainer/cellbender command (CPU heavy). Raises on non-zero."""
    LOG.info("  CellBender: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _load_cellbender_output(out_h5: str | Path) -> ad.AnnData:
    """
    Load CellBender's corrected ``_filtered``/output .h5 into an AnnData.

    CellBender writes ``<out>.h5`` (all barcodes) and ``<out>_filtered.h5``
    (cell-probability filtered). Prefer the filtered file when present; fall
    back to the main output. Always read with scanpy's 10x h5 reader, never with
    CellBender's own ``anndata_from_h5``: that loader exists only in some
    environments and adds ``cellbender_*`` obs columns (cell probability,
    background fraction, cell size), so the same input would give different
    tables depending on the environment. The scanpy reader gives no ``cellbender_*`` columns.
    """
    out_h5 = Path(out_h5)
    filtered = out_h5.with_name(out_h5.stem + "_filtered.h5")
    target = filtered if filtered.exists() else out_h5

    adata = sc.read_10x_h5(str(target))
    adata.var_names_make_unique()
    return adata


def _remove_cellbender_posterior(out_h5: str | Path) -> None:
    """Delete CellBender's large ``<out>_posterior.h5`` (never read downstream).

    CellBender remove-background writes a posterior file next to the main output
    (``<stem>_posterior.h5``, ~400MB/sample). The pipeline only consumes the
    corrected count matrix (``<out>.h5`` / ``<out>_filtered.h5``), so the posterior
    is pure dead weight on disk across the cohort. Missing file is a no-op.
    """
    out_h5 = Path(out_h5)
    posterior = out_h5.with_name(out_h5.stem + "_posterior.h5")
    try:
        if posterior.exists():
            size_mb = posterior.stat().st_size / 1e6
            posterior.unlink()
            LOG.info("  Removed CellBender posterior %s (%.0f MB)", posterior.name, size_mb)
    except OSError as exc:
        LOG.warning("  Could not remove CellBender posterior %s: %s", posterior, exc)


def align_cellbender_to_filtered(
    adata_filtered: ad.AnnData,
    cb_corrected: ad.AnnData,
) -> ad.AnnData:
    """
    Map CellBender's corrected matrix onto the QC-filtered object's cells/genes.

    The corrected counts are stored as ``layers["decontaminated"]`` aligned to
    the filtered object's barcode order and gene order; raw counts are preserved
    in ``layers["counts_raw"]`` and ``X`` is left untouched. Barcodes present in
    the filtered object but absent from the CellBender output get a zero-filled
    decontaminated row (no correction info). Any per-cell CellBender estimate
    (e.g. ``cell_probability``) is carried into ``.obs`` as
    ``cellbender_cell_probability``.
    """
    from scipy.sparse import csr_matrix

    n = adata_filtered.n_obs
    g = adata_filtered.n_vars

    # Match genes on gene_ids (Ensembl, unique) when available on BOTH sides — robust to
    # duplicate gene SYMBOLS, which `var_names_make_unique()` renames differently per object
    # (e.g. filtered "GENE-1" vs CellBender "GENE") -> symbol matching would silently miss
    # the deduped genes and zero them. Fall back to var_names only if gene_ids are unusable.
    if (
        "gene_ids" in adata_filtered.var.columns
        and "gene_ids" in cb_corrected.var.columns
        and adata_filtered.var["gene_ids"].is_unique
        and cb_corrected.var["gene_ids"].is_unique
    ):
        filt_keys = adata_filtered.var["gene_ids"].astype(str).tolist()
        cb_keys = cb_corrected.var["gene_ids"].astype(str).tolist()
    else:
        filt_keys = list(adata_filtered.var_names)
        cb_keys = list(cb_corrected.var_names)

    # Build lookups over the CellBender output.
    cb_bc_pos = {bc: i for i, bc in enumerate(cb_corrected.obs_names)}
    cb_gene_pos = {k: j for j, k in enumerate(cb_keys)}
    cb_X = cb_corrected.X
    if not issparse(cb_X):
        cb_X = csr_matrix(cb_X)
    cb_X = cb_X.tocsr()

    # Column map: filtered gene index -> cb gene index (or -1 if absent), keyed on gene_id.
    col_src = np.array([cb_gene_pos.get(k, -1) for k in filt_keys], dtype=int)

    dec = np.zeros((n, g), dtype="float32")
    for i, bc in enumerate(adata_filtered.obs_names):
        src = cb_bc_pos.get(bc)
        if src is None:
            continue  # barcode absent from CellBender output -> zero row
        row = np.asarray(cb_X[src].todense()).ravel()
        present = col_src >= 0
        dec[i, present] = row[col_src[present]]

    out = adata_filtered.copy()
    out.layers["counts_raw"] = out.X.copy()
    out.layers["decontaminated"] = csr_matrix(dec)

    # Carry any per-cell CellBender estimate (preserving filtered cell order).
    for col in ("cell_probability", "background_fraction", "cell_size"):
        if col in cb_corrected.obs.columns:
            vals = np.full(n, np.nan, dtype="float32")
            src_series = cb_corrected.obs[col]
            for i, bc in enumerate(adata_filtered.obs_names):
                src = cb_bc_pos.get(bc)
                if src is not None:
                    vals[i] = float(src_series.iloc[src])
            out.obs[f"cellbender_{col}"] = vals
    return out


def _resolve_expected_cells(
    raw_h5_path: str | Path,
    adata_filtered: ad.AnnData,
    umi_floor: int = 150,
) -> tuple[int | None, dict]:
    """Pick CellBender's ``--expected-cells`` prior PER SAMPLE.

    Returns ``(None, provenance)``: CellBender estimates the expected cells itself. The provenance records the Cell Ranger
    'Estimated Number of Cells', the UMI count of the CR-th ranked raw barcode and whether that count reaches ``umi_floor``
    (a low value means CR reaches into ambient droplets). The post-QC ``n_obs`` is never used: forcing a too-low value
    collapses CellBender's empty-droplet prior (ZeroDivisionError in _trim_noiseless_features on low-count samples).
    """
    crm = adata_filtered.uns.get("cellranger_metrics", {}) or {}
    raw_cr = crm.get("Estimated Number of Cells")
    try:
        cr = int(str(raw_cr).replace(",", "")) if raw_cr is not None else None
    except (TypeError, ValueError):
        cr = None
    prov: dict = {"cr_estimated_cells": cr, "umi_floor": int(umi_floor)}
    if not cr or cr < 1:
        prov["expected_cells_method"] = "auto-no-cr-metric"
        return None, prov
    try:
        import h5py
        with h5py.File(str(raw_h5_path), "r") as fh:
            indptr = fh["matrix/indptr"][:]
            data = fh["matrix/data"][:]
        cumsum = np.concatenate([[0], np.cumsum(data.astype(np.int64))])
        umi = cumsum[indptr[1:]] - cumsum[indptr[:-1]]
        order = np.sort(umi)[::-1]
        umi_at_cr = int(order[cr - 1]) if cr <= order.size else 0
    except Exception as exc:  # noqa: BLE001 -- unreadable raw: fall back to auto-estimate
        prov["expected_cells_method"] = "auto-raw-unreadable"
        prov["warning"] = str(exc)
        return None, prov
    prov["umi_at_rank_cr"] = umi_at_cr
    # ALWAYS auto-estimate (return None). An explicit --expected-cells, even a
    # Cell Ranger-"sound" value, can collapse CellBender's empty-droplet band
    # (ZeroDivision in _trim_noiseless_features). The collapse depends on the
    # empty-droplet tail, not the cell-side knee, so it is not predictable from the
    # Cell Ranger count. CellBender's own UMI-curve cell-calling derives the cell
    # count and a populated empty band. CR/knee are kept only as diagnostics;
    # low_confidence flags the shallow libraries.
    prov["expected_cells_method"] = "auto"
    prov["low_confidence"] = bool(umi_at_cr < umi_floor)
    return None, prov


def run_cellbender(
    adata_filtered: ad.AnnData,
    raw_h5_path: str | Path,
    output_dir: str | Path,
    sample_id: str,
    sif: str | Path = DEFAULT_CELLBENDER_SIF,
    epochs: int = 150,
    cuda: bool = False,
) -> ad.AnnData:
    """
    Run CellBender remove-background on a sample's raw matrix inside the sif and
    fold the corrected counts back onto the QC-filtered object.

    Returns the filtered AnnData with ``layers["decontaminated"]`` =
    CellBender-corrected counts, ``layers["counts_raw"]`` = raw counts, and
    ``uns["ambient_correction"] = {method:"cellbender", applied:True, ...}``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_h5 = output_dir / f"{sample_id}_cellbender.h5"
    expected_cells, ec_prov = _resolve_expected_cells(raw_h5_path, adata_filtered)
    LOG.info(
        "  %s: --expected-cells=%s (%s; CR=%s, UMI@rankCR=%s)",
        sample_id, expected_cells, ec_prov.get("expected_cells_method"),
        ec_prov.get("cr_estimated_cells"), ec_prov.get("umi_at_rank_cr"),
    )

    cmd = build_cellbender_command(
        sif=sif,
        raw_h5=raw_h5_path,
        out_h5=out_h5,
        expected_cells=expected_cells,
        epochs=epochs,
        cuda=cuda,
    )
    _invoke_cellbender(cmd, cwd=output_dir)
    cb_corrected = _load_cellbender_output(out_h5)

    # POSTERIOR CLEANUP: CellBender writes a large <out>_posterior.h5 (~400MB/sample)
    # alongside the corrected output. The pipeline never reads it (the corrected
    # counts come from <out>.h5 / <out>_filtered.h5 above), so delete it once the
    # corrected output is loaded to keep per-sample disk usage bounded over the cohort.
    _remove_cellbender_posterior(out_h5)

    out = align_cellbender_to_filtered(adata_filtered, cb_corrected)

    # A per-cell contamination proxy keeps downstream figures/stats working.
    if "cellbender_cell_probability" in out.obs.columns:
        out.obs["decontX_contamination"] = (
            1.0 - out.obs["cellbender_cell_probability"].fillna(0.0)
        ).astype("float32")
    else:
        out.obs["decontX_contamination"] = 0.0
    out.obs["decontX_clusters"] = 0

    out.uns["ambient_correction"] = {
        "method": "cellbender",
        "applied": True,
        "reason": "CellBender remove-background ran successfully inside the sif.",
        "version": CELLBENDER_VERSION,
        "epochs": int(epochs),
        "expected_cells": expected_cells,
        "expected_cells_provenance": ec_prov,
        "low_confidence": bool(ec_prov.get("low_confidence", False)),
        "cuda": bool(cuda),
    }
    return out


def _ambient_noop(adata: ad.AnnData, reason: str) -> ad.AnnData:
    """No-op: NO correction applied. layers['decontaminated'] holds an
    UNCORRECTED copy of raw (downstream consumers gate on
    uns['ambient_correction']['applied'], not on the layer's presence); raw is
    also aliased as layers['counts_raw']. The uns flag is the single source of
    truth that nothing was corrected."""
    adata.obs["decontX_contamination"] = 0.0
    adata.obs["decontX_clusters"] = 0
    adata.layers["decontaminated"] = adata.X.copy()
    adata.layers["counts_raw"] = adata.X.copy()
    adata.uns["ambient_correction"] = {"method": "none", "applied": False, "reason": reason}
    return adata


def run_ambient_correction(
    adata_filtered: ad.AnnData,
    adata_raw: ad.AnnData,
    sample_id: str,
    method: str = "none",
    raw_h5_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    sif: str | Path = DEFAULT_CELLBENDER_SIF,
    epochs: int = 150,
    cuda: bool = False,
) -> ad.AnnData:
    """
    Dispatch ambient-RNA correction by ``method``.

    ``cellbender`` -> REAL correction via the sif (recommended when compute
    allows). ``none`` (default) -> the no-op (raw counts copied into
    layers["decontaminated"], applied=False).
    """
    if method == "cellbender":
        # FAIL-LOUD preflight: a configured backend that is missing must NOT
        # silently degrade to a no-op.
        if not Path(sif).exists():
            raise FileNotFoundError(
                f"ambient_method='cellbender' but CellBender sif not found: {sif}. "
                "Refusing to silently skip correction — install/point to the sif, "
                "or set ambient_method='none' to disable correction explicitly."
            )
        return run_cellbender(
            adata_filtered,
            raw_h5_path=raw_h5_path,
            output_dir=output_dir,
            sample_id=sample_id,
            sif=sif,
            epochs=epochs,
            cuda=cuda,
        )
    if method == "none":
        # No-op: correction disabled BY CONFIGURATION (not a missing dep).
        return _ambient_noop(
            adata_filtered,
            reason="ambient correction disabled by configuration (method=none)",
        )
    raise ValueError(
        f"unknown ambient_method {method!r} (expected one of: none, cellbender)"
    )


# ============================================================================
# NON-DESTRUCTIVE PERSISTENCE (before-checkpoint)
# ============================================================================

def write_pre_ambient_checkpoint(
    adata: ad.AnnData,
    output_path: str | Path,
) -> Path:
    """
    Persist a "before" checkpoint next to the final output (tag-don't-destroy,
    persist before AND after).

    Writes ``<output_stem>.pre_ambient.h5ad`` containing the raw counts UNCHANGED
    with the per-cell contamination estimate tagged in ``.obs``
    (``decontX_contamination``). Nothing in the input AnnData is mutated.

    Returns the checkpoint path.
    """
    output_path = Path(output_path)
    # `.with_suffix("")` strips only ".h5ad"; build "<stem>.pre_ambient.h5ad".
    ckpt_path = output_path.with_name(output_path.stem + ".pre_ambient.h5ad")
    # Copy so writing the checkpoint never touches the live object / raw counts.
    save_h5ad(adata.copy(), ckpt_path, LOG)
    return ckpt_path


# ============================================================================
# SOUP PROFILE (top ambient genes from empty droplets)
# ============================================================================

def compute_soup_profile(
    adata_raw: ad.AnnData,
    adata_filtered: ad.AnnData,
    top_n: int = 50,
) -> pd.Series:
    """
    Estimate the ambient RNA profile from empty droplets in the raw matrix.
    Empty droplets = barcodes in raw but not in filtered.
    """
    filtered_barcodes = set(adata_filtered.obs_names)
    empty_mask = ~np.array([bc in filtered_barcodes for bc in adata_raw.obs_names])

    if empty_mask.sum() == 0:
        LOG.warning("No empty droplets found in raw matrix; soup profile unavailable")
        return pd.Series(dtype=float)

    X_empty = adata_raw.X[empty_mask]
    if issparse(X_empty):
        gene_totals = np.asarray(X_empty.sum(axis=0)).flatten()
    else:
        gene_totals = X_empty.sum(axis=0)

    soup = pd.Series(gene_totals, index=adata_raw.var_names)
    soup = soup / soup.sum() * 1e6  # counts per million
    return soup.sort_values(ascending=False).head(top_n)


# ============================================================================
# FIGURES
# ============================================================================

def _ambient_provenance(adata: ad.AnnData) -> tuple[str, bool]:
    """Return (method, applied) from uns['ambient_correction'] with safe defaults.

    Single source of truth for artifact labels: never hardcode a method (e.g.
    'DecontX') — read what the run actually did so a no-op run is labelled 'none'
    and a real CellBender run is labelled 'cellbender'.
    """
    prov = adata.uns.get("ambient_correction", {}) or {}
    method = str(prov.get("method", "none"))
    applied = bool(prov.get("applied", False))
    return method, applied


# Banner stamped on figures produced from data that was NOT actually corrected.
NO_CORRECTION_BANNER = "NO CORRECTION APPLIED"


def fig_contamination_fraction_per_sample(
    adata: ad.AnnData,
    results_dir: Path,
    sample_id: str | None = None,
) -> None:
    """Boxplot of per-cell contamination fraction.

    The title is method-aware (read from uns['ambient_correction']); when no
    correction was applied a clear NO-CORRECTION banner is added so a degenerate
    all-zero figure is self-describing. The figure-data sidecar is namespaced by
    sample_id to avoid publishDir collisions in the shared stats/ dir.
    """
    # An empty (0-cell) AnnData has no obs rows (`adata.obs["sample_id"].iloc[0]`
    # would raise IndexError). Nothing to plot for a 0-cell sample -> no-op.
    if adata.n_obs == 0:
        LOG.warning(
            "fig_contamination_fraction_per_sample: 0-cell AnnData; skipping figure"
        )
        return
    set_journal_style()
    sid = sample_id if sample_id is not None else str(adata.obs["sample_id"].iloc[0])
    method, applied = _ambient_provenance(adata)
    contamination = adata.obs["decontX_contamination"]
    fig, ax = plt.subplots(figsize=(FIG_SINGLE_COL_IN, FIG_1P5_COL_IN))
    bp = ax.boxplot(
        contamination.values,
        patch_artist=True,
        widths=0.5,
        medianprops=dict(color="#E15759", linewidth=1.5),
        boxprops=dict(facecolor="#4E79A7", alpha=0.5),
        flierprops=dict(marker=".", markersize=1, alpha=0.3, color="#7F7F7F"),
        whiskerprops=dict(linewidth=0.75),
        capprops=dict(linewidth=0.75),
    )
    ax.set_xticklabels([adata.obs["sample_id"].iloc[0]])
    ax.set_ylabel("Contamination fraction")
    title = f"Ambient RNA contamination ({method})"
    if not applied:
        title = f"{title}\n{NO_CORRECTION_BANNER}"
    ax.set_title(title)
    median_val = contamination.median()
    ax.text(1.1, median_val, f"Median: {median_val:.3f}",
            va="center", fontsize=6, color="#E15759")
    despine(ax)

    data_out = pd.DataFrame({"contamination_fraction": contamination})
    save_fig(fig, results_dir, "ambient_contamination_fraction_per_sample",
             data=data_out, data_name=f"ambient_per_cell_contamination__{sid}")


def fig_contamination_histogram(adata: ad.AnnData, results_dir: Path) -> None:
    """Histogram of contamination fractions."""
    set_journal_style()
    contamination = adata.obs["decontX_contamination"]
    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN))
    ax.hist(contamination, bins=60, color="#4E79A7", edgecolor="none", alpha=0.8)
    ax.axvline(contamination.median(), color="#E15759", lw=1.0, ls="--",
               label=f"Median={contamination.median():.3f}")
    ax.axvline(contamination.mean(), color="#F28E2B", lw=1.0, ls=":",
               label=f"Mean={contamination.mean():.3f}")
    ax.set_xlabel("Contamination fraction")
    ax.set_ylabel("Number of cells")
    ax.legend(frameon=False, fontsize=5)
    despine(ax)
    save_fig(fig, results_dir, "ambient_contamination_histogram")


def fig_marker_before_after(
    adata: ad.AnnData,
    genes_to_check: list[str],
    results_dir: Path,
) -> None:
    """
    Violin plots of key marker genes in all cells, raw vs decontaminated.
    Shows reduction in background expression.
    """
    set_journal_style()
    available_genes = [g for g in genes_to_check if g in adata.var_names]
    if not available_genes:
        LOG.warning("No marker genes found in dataset for before/after plot")
        return

    n = len(available_genes)
    fig, axes = plt.subplots(2, n, figsize=(n * FIG_SINGLE_COL_IN, 3.0), sharey=False)
    if n == 1:
        axes = axes.reshape(2, 1)

    for col, gene in enumerate(available_genes):
        gene_idx = list(adata.var_names).index(gene)

        # Raw expression
        if issparse(adata.X):
            raw_expr = np.asarray(adata.X[:, gene_idx].todense()).flatten()
        else:
            raw_expr = adata.X[:, gene_idx].flatten()

        # Decontaminated expression
        if "decontaminated" in adata.layers:
            X_dec = adata.layers["decontaminated"]
            if issparse(X_dec):
                dec_expr = np.asarray(X_dec[:, gene_idx].todense()).flatten()
            else:
                dec_expr = X_dec[:, gene_idx].flatten()
        else:
            dec_expr = raw_expr.copy()

        for row, (expr, title) in enumerate(
            [(np.log1p(raw_expr), "Raw"), (np.log1p(dec_expr), "Decontaminated")]
        ):
            ax = axes[row, col]
            ax.violinplot([expr], positions=[0], showmedians=True, showextrema=False)
            ax.set_title(f"{gene}\n{title}", fontsize=6)
            ax.set_xticks([])
            ax.set_ylabel("log1p(counts)" if col == 0 else "")
            despine(ax)

    method, applied = _ambient_provenance(adata)
    suptitle = f"Marker gene expression: raw vs corrected ({method}, all cells)"
    if not applied:
        suptitle = f"{suptitle} — {NO_CORRECTION_BANNER}"
    fig.suptitle(suptitle, fontsize=7)
    plt.tight_layout()
    save_fig(fig, results_dir, "ambient_marker_before_after")


def fig_top_contaminant_genes(
    soup_profile: pd.Series,
    results_dir: Path,
    sample_id: str | None = None,
) -> None:
    """Bar chart of top contaminating genes in the ambient soup.

    The figure-data sidecar is namespaced by sample_id to avoid publishDir
    collisions in the shared stats/ dir.
    """
    if soup_profile.empty:
        return
    set_journal_style()
    top_genes = soup_profile.head(30)
    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, 3.5))
    y = range(len(top_genes))
    ax.barh(y, top_genes.values, color="#F28E2B", edgecolor="none", height=0.7)
    ax.set_yticks(list(y))
    ax.set_yticklabels(top_genes.index, fontsize=5)
    ax.set_xlabel("Counts per million (ambient profile)")
    ax.set_title("Top 30 ambient contamination genes", fontsize=7)
    ax.invert_yaxis()
    despine(ax)

    soup_name = (
        f"ambient_soup_profile__{sample_id}" if sample_id is not None
        else "ambient_soup_profile"
    )
    save_fig(fig, results_dir, "ambient_top_contaminant_genes",
             data=pd.DataFrame({"cpm": top_genes}),
             data_name=soup_name)


def fig_delta_heatmap(
    adata: ad.AnnData,
    results_dir: Path,
    n_genes: int = 50,
    cluster_key: str = "decontX_clusters",
    sample_id: str | None = None,
) -> None:
    """
    Heatmap of mean expression change (decontaminated - raw) for top variable genes,
    grouped by DecontX-assigned clusters as a proxy for cell types.
    """
    if "decontaminated" not in adata.layers:
        return
    import seaborn as sns
    set_journal_style()

    try:
        # Select top variable genes by raw variance
        if issparse(adata.X):
            X_raw = np.asarray(adata.X.todense())
        else:
            X_raw = adata.X.copy()

        gene_vars = X_raw.var(axis=0)
        top_gene_idx = np.argsort(gene_vars)[-n_genes:]
        top_genes = adata.var_names[top_gene_idx]

        # Compute mean delta per cluster
        clusters = adata.obs[cluster_key].astype(str)
        unique_clusters = sorted(clusters.unique())

        if issparse(adata.layers["decontaminated"]):
            X_dec = np.asarray(adata.layers["decontaminated"].todense())
        else:
            X_dec = adata.layers["decontaminated"].copy()

        delta_data = {}
        for cl in unique_clusters:
            cl_mask = clusters == cl
            raw_mean = X_raw[cl_mask][:, top_gene_idx].mean(axis=0)
            dec_mean = X_dec[cl_mask][:, top_gene_idx].mean(axis=0)
            delta_data[f"cluster_{cl}"] = dec_mean - raw_mean

        delta_df = pd.DataFrame(delta_data, index=top_genes)

        fig_h = max(3.0, n_genes * 0.15)
        fig = plt.figure(figsize=(FIG_1P5_COL_IN, fig_h))
        ax = fig.add_subplot(111)
        sns.heatmap(
            delta_df,
            ax=ax,
            cmap="RdBu_r",
            center=0,
            linewidths=0,
            yticklabels=True,
            cbar_kws={"label": "Mean count delta", "shrink": 0.4},
        )
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=4)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=6)
        method, applied = _ambient_provenance(adata)
        delta_title = f"Expression change after correction ({method})\n(top variable genes)"
        if not applied:
            delta_title = f"{delta_title}\n{NO_CORRECTION_BANNER}"
        ax.set_title(delta_title, fontsize=7)

        delta_name = (
            f"ambient_delta_heatmap__{sample_id}" if sample_id is not None
            else "ambient_delta_heatmap"
        )
        save_fig(fig, results_dir, "ambient_delta_heatmap",
                 data=delta_df, data_name=delta_name)
    except Exception as exc:
        LOG.warning(f"Could not generate delta heatmap: {exc}")


# ============================================================================
# STATISTICS
# ============================================================================

def compute_ambient_stats(
    adata: ad.AnnData,
    soup_profile: pd.Series,
    sample_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per_sample_summary, gene_level_correction)."""
    contamination = adata.obs["decontX_contamination"]
    method, applied = _ambient_provenance(adata)

    per_sample = pd.DataFrame(
        [
            {
                "sample_id": sample_id,
                "n_cells": adata.n_obs,
                "ambient_method": method,
                "correction_applied": applied,
                "median_contamination": contamination.median(),
                "mean_contamination": contamination.mean(),
                "sd_contamination": contamination.std(),
                "pct_cells_gt10pct": 100.0 * (contamination > 0.1).mean(),
                "pct_cells_gt20pct": 100.0 * (contamination > 0.2).mean(),
                "top_contaminant_gene_1": soup_profile.index[0] if len(soup_profile) > 0 else "",
                "top_contaminant_gene_2": soup_profile.index[1] if len(soup_profile) > 1 else "",
                "top_contaminant_gene_3": soup_profile.index[2] if len(soup_profile) > 2 else "",
            }
        ]
    ).set_index("sample_id")

    # Gene-level correction table
    gene_records = []
    if "decontaminated" in adata.layers:
        if issparse(adata.X):
            raw_mean = np.asarray(adata.X.mean(axis=0)).flatten()
        else:
            raw_mean = adata.X.mean(axis=0)

        X_dec = adata.layers["decontaminated"]
        if issparse(X_dec):
            dec_mean = np.asarray(X_dec.mean(axis=0)).flatten()
        else:
            dec_mean = X_dec.mean(axis=0)

        delta = dec_mean - raw_mean
        pct_change = 100.0 * delta / (raw_mean + 1e-9)

        # Top 500 most affected genes by absolute delta
        top_idx = np.argsort(np.abs(delta))[-500:][::-1]
        for i in top_idx:
            gene_records.append(
                {
                    "gene": adata.var_names[i],
                    "raw_mean": raw_mean[i],
                    "dec_mean": dec_mean[i],
                    "delta": delta[i],
                    "pct_change": pct_change[i],
                }
            )

    gene_df = pd.DataFrame(gene_records).set_index("gene") if gene_records else pd.DataFrame()
    return per_sample, gene_df


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Ambient RNA removal (CellBender or none)")
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--input", required=True, help="QC-filtered h5ad from step 01")
    parser.add_argument("--cellranger-dir", required=True,
                        help="Cell Ranger output dir (for raw matrix)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--results-dir", default=".")
    parser.add_argument(
        "--ambient-method", choices=["none", "cellbender"], default="none",
        help="Ambient-RNA correction method. 'none' (default) keeps the fast "
             "no-op (raw counts, applied=False). 'cellbender' runs a "
             "REAL CellBender remove-background correction inside the apptainer "
             "sif (recommended when compute allows; CPU is slow -- use sbatch). "
             "(the HPV features are corrected with the rest of the matrix).",
    )
    parser.add_argument(
        "--cellbender-sif", default=DEFAULT_CELLBENDER_SIF,
        help="Path to the prebuilt CellBender apptainer image.",
    )
    parser.add_argument(
        "--cellbender-epochs", type=int, default=150,
        help="CellBender training epochs (default 150).",
    )
    parser.add_argument(
        "--cuda", action="store_true",
        help="Pass --cuda to CellBender (default is CPU).",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    ensure_dirs(results_dir / "figures", results_dir / "stats", results_dir / "data")

    LOG.info(f"=== Ambient RNA removal: {args.sample_id} ===")

    # ------------------------------------------------------------------
    # 1. Load QC-filtered h5ad and raw Cell Ranger matrix
    # ------------------------------------------------------------------
    LOG.info("Loading QC-filtered h5ad...")
    adata_filtered = sc.read_h5ad(args.input)
    LOG.info(f"  {adata_filtered.n_obs:,} cells")

    LOG.info("Loading raw Cell Ranger matrix (empty droplets + cells)...")
    try:
        adata_raw = load_cellranger_matrix(
            args.cellranger_dir, use_filtered=False, logger=LOG
        )
        # Align gene sets
        common_genes = adata_filtered.var_names.intersection(adata_raw.var_names)
        adata_raw = adata_raw[:, common_genes].copy()
        adata_filtered_aligned = adata_filtered[:, common_genes].copy()
        has_raw = True
    except FileNotFoundError as exc:
        LOG.warning(f"Raw matrix not found ({exc}); no ambient correction possible")
        adata_filtered_aligned = adata_filtered.copy()
        adata_raw = None
        has_raw = False

    # ------------------------------------------------------------------
    # 2. Compute soup profile (ambient genes from empty droplets)
    # ------------------------------------------------------------------
    if has_raw:
        with Timer("Compute soup profile", LOG):
            soup_profile = compute_soup_profile(adata_raw, adata_filtered_aligned, top_n=50)
    else:
        soup_profile = pd.Series(dtype=float)

    # ------------------------------------------------------------------
    # 3. Run ambient-RNA correction (method-gated)
    # ------------------------------------------------------------------
    with Timer(f"Ambient correction ({args.ambient_method})", LOG):
        if args.ambient_method == "cellbender":
            # CellBender needs the raw (un-filtered) Cell Ranger .h5 directly.
            raw_h5 = Path(args.cellranger_dir) / "outs" / "raw_feature_bc_matrix.h5"
            if not raw_h5.exists():
                # Fall back to a flat layout (no outs/ subdir).
                alt = Path(args.cellranger_dir) / "raw_feature_bc_matrix.h5"
                raw_h5 = alt if alt.exists() else raw_h5
            adata_out = run_ambient_correction(
                adata_filtered_aligned,
                adata_raw if has_raw else adata_filtered_aligned,
                sample_id=args.sample_id,
                method="cellbender",
                raw_h5_path=raw_h5,
                output_dir=results_dir / "data",
                sif=args.cellbender_sif,
                epochs=args.cellbender_epochs,
                cuda=args.cuda,
            )
        else:
            adata_out = run_ambient_correction(
                adata_filtered_aligned,
                adata_raw if has_raw else adata_filtered_aligned,
                sample_id=args.sample_id,
                method="none",
            )

    # ------------------------------------------------------------------
    # 3b. Non-destructive persistence: write the "before" checkpoint with
    #     the contamination estimate tagged in .obs and raw counts unchanged.
    #     This persists state BEFORE the corrected object is the normal output.
    # ------------------------------------------------------------------
    pre_ckpt = adata_out.copy()
    # The checkpoint represents pre-correction state: keep raw X + the
    # contamination tag, but do not carry the (post-correction) layers.
    pre_ckpt.layers.clear()
    ckpt_path = write_pre_ambient_checkpoint(pre_ckpt, args.output)
    LOG.info(f"  Wrote pre-ambient checkpoint: {ckpt_path}")

    # ------------------------------------------------------------------
    # 4. Figures
    # ------------------------------------------------------------------
    with Timer("Ambient RNA figures", LOG):
        fig_contamination_fraction_per_sample(adata_out, results_dir, sample_id=args.sample_id)
        fig_contamination_histogram(adata_out, results_dir)
        fig_marker_before_after(adata_out, MARKER_CHECK_GENES, results_dir)
        if not soup_profile.empty:
            fig_top_contaminant_genes(soup_profile, results_dir, sample_id=args.sample_id)
        fig_delta_heatmap(adata_out, results_dir, sample_id=args.sample_id)

    # ------------------------------------------------------------------
    # 5. Statistics
    # ------------------------------------------------------------------
    per_sample_stats, gene_stats = compute_ambient_stats(adata_out, soup_profile, args.sample_id)

    # Per-sample NAMESPACED filenames (`<name>__<sample_id>`): stage 02 runs
    # per-sample and publishes into a SHARED stats/ dir; fixed names clobber.
    # The `__<sample_id>` suffix keeps the files of different samples apart.
    sid = args.sample_id
    save_stats(per_sample_stats, results_dir, f"ambient_per_sample_summary__{sid}")
    save_stats(
        adata_out.obs[["decontX_contamination", "decontX_clusters", "sample_id"]],
        results_dir, f"ambient_per_cell__{sid}", compressed=True,
    )
    if not gene_stats.empty:
        save_stats(gene_stats.head(500), results_dir, f"ambient_gene_level_correction__{sid}")
    if not soup_profile.empty:
        save_stats(
            pd.DataFrame({"cpm": soup_profile}),
            results_dir, f"ambient_soup_profile__{sid}",
        )

    save_json(
        {
            "sample_id": args.sample_id,
            "n_cells": adata_out.n_obs,
            "median_contamination": float(adata_out.obs["decontX_contamination"].median()),
            "has_raw_matrix": has_raw,
            "ambient_correction": adata_out.uns.get(
                "ambient_correction",
                {"method": "none", "applied": False, "reason": "unknown"},
            ),
            "software": get_software_versions(),
        },
        results_dir,
        f"ambient_run_info__{sid}",
    )

    # ------------------------------------------------------------------
    # 6. Save output h5ad
    # ------------------------------------------------------------------
    save_h5ad(adata_out, args.output, LOG)
    LOG.info("=== Step 02 complete ===")


if __name__ == "__main__":
    main()
