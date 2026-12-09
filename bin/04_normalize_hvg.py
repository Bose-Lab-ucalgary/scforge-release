"""
Step 04: Merge all per-sample h5ads, normalize, select HVGs, PCA, cell cycle score.

Normalization:
  - normalize_total(target_sum=1e4) + log1p -> stored in adata.X
  - Raw counts preserved in adata.layers["counts"]
  - Decontaminated counts (if present) preserved in adata.layers["decontaminated"]

HVG selection:
  - seurat_v3 flavor, batch_key=sample_id (ensures genes variable ACROSS samples)
  - Remove MT, HB, MALAT1 from HVG set (QC artifacts)
  - n_top_genes=3000

PCA:
  - 50 components on HVG subset
  - Correlation with technical covariates reported

Cell cycle scoring:
  - Tirosh et al. S/G2M gene lists
  - Phase assigned per cell; stored in obs

Outputs
-------
  data/    merged_normalized.h5ad
  figures/ hvg_mean_vs_dispersion.pdf/png
           hvg_batch_detection_counts.pdf/png
           pca_variance_explained.pdf/png
           pca_loadings_top_genes.pdf/png
           pca_correlation_with_covariates.pdf/png
           pca_colored_by_covariates.pdf/png
           cell_cycle_phase_barplot.pdf/png
           cell_cycle_umap.pdf/png
  stats/   hvg_list.csv
           pca_variance_explained.csv
           pca_covariate_correlations.csv
           cell_cycle_per_sample.csv
           normalization_summary.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse
from scipy.stats import pearsonr

from scforge.config import (
    G2M_PHASE_GENES,
    HB_GENES,
    HVG_FLAVOR,
    HVG_N_TOP_GENES,
    MALAT1,
    MT_PREFIX,
    N_PCS,
    NORMALIZE_TARGET_SUM,
    RANDOM_SEED,
    RIBO_PREFIXES,
    S_PHASE_GENES,
    FIG_FULL_WIDTH_IN,
    FIG_1P5_COL_IN,
    FIG_SINGLE_COL_IN,
)
from scforge.figure_utils import (
    EXTENDED_PALETTE,
    despine,
    save_fig,
    save_json,
    save_stats,
    set_journal_style,
    SEQUENTIAL_CMAP,
)
from scforge.utils import (
    Timer,
    ensure_dirs,
    get_logger,
    get_software_versions,
    save_h5ad,
    to_h5ad_safe_str,
)

LOG = get_logger("04_normalize_hvg")

# Minimum POST-QC cells for a sample to enter the merged cohort. Samples below
# this are degenerate QC remnants that are unanalyzable and
# break per-batch loess/PCA (HVG, clustering) at cohort scale. Dropped with
# accounting in merge_samples() -> adata.uns['merge_dropped_samples'].
MIN_CELLS_PER_SAMPLE = 50

# Technical covariates to check correlation with PCs
TECHNICAL_COVARIATES = [
    "total_counts", "n_genes_by_counts", "pct_counts_mt",
    "pct_counts_ribo", "pct_counts_hb",
    "decontX_contamination",
    "S_score", "G2M_score",
]


# ============================================================================
# MERGE
# ============================================================================

# HPV reference id convention: `HPV<digits>_<gene>` (e.g. HPV16_E6, HPV16_E1_E4)
# from the hybrid reference GTF. Anchored (not a bare "HPV" prefix) so a human
# symbol starting "HPV" can never be mistaken for a viral feature.
_HPV_ID_RE = re.compile(r"^HPV\d+_")


def _serializable_var_column(s: pd.Series) -> pd.Series:
    """Make a re-attached var column cleanly writable by h5py.

    The HPV var re-attach (merge_var_preserving_hpv) creates `dtype=object`
    columns where only HPV-gene rows are filled and the rest are float NaN; h5py
    refuses to serialize such str+NaN (or otherwise mixed) object columns. Resolve
    by the present (non-null) values' ACTUAL python types:

      * already non-object (numeric/bool/category)            -> unchanged
      * present values are ALL numeric (and not bool)         -> real numeric dtype
      * everything else: strings, ALL-NaN, or MIXED str+numeric-> uniform `str`,
        NaN -> "" (always h5py-writable).

    We branch on python types, never on value parsing, so a genuine string column
    of numeric-looking values (e.g. "123") is NOT coerced to numbers.
    """
    if s.dtype != object:
        return s
    present = s.dropna()
    is_numeric = len(present) > 0 and all(
        isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
        for v in present
    )
    if is_numeric:
        return pd.to_numeric(s)
    # strings / all-NaN / mixed -> uniform string, missing rendered as "" (shared helper)
    return to_h5ad_safe_str(s, fill="")


def merge_var_preserving_hpv(adatas: list[ad.AnnData]) -> ad.AnnData:
    """Concatenate AnnData objects on the cell axis, keeping all genes
    (join="outer") AND guaranteeing per-strain HPV var annotation survives.

    Rationale: `ad.concat(..., merge="same")` silently DROPS any
    var column whose value differs across the inputs. Per-sample var frames can
    legitimately differ on technical columns (per-sample QC, gene_ids dtype,
    feature_types, ...), which would take the HPV identity columns (hpv_type,
    strain, gene_id, ...) down with them — turning a strain-qualified viral
    feature into an un-annotated gene and breaking per-strain grouping.

    Strategy: keep the cheap `merge="same"` concat for the bulk of var (and the
    obs/X machinery), then DETERMINISTICALLY re-attach the HPV var block from the
    inputs. HPV annotation for a given gene_id must be identical across every
    object that carries it; a conflict is a real data-integrity error and raises
    rather than being silently resolved. No change to which genes are kept.
    """
    merged = ad.concat(adatas, join="outer", label=None, merge="same")

    # Gather, per HPV gene and per var column, the distinct non-null values seen
    # across all inputs that carry that gene. (gene, col) -> set/list of values.
    seen: dict[str, dict[str, list]] = {}
    for a in adatas:
        names = a.var_names.to_numpy().astype(str)
        is_hpv = np.array([bool(_HPV_ID_RE.match(n)) for n in names], dtype=bool)
        if not is_hpv.any():
            continue
        sub = a.var.loc[is_hpv]
        for gene, row in sub.iterrows():
            g = seen.setdefault(gene, {})
            for col, val in row.items():
                vals = g.setdefault(col, [])
                if not any(_values_equal(val, v) for v in vals):
                    vals.append(val)

    # Restore only columns that are CONSISTENT per HPV gene across the cohort
    # (one distinct value) — these are the strain-identity annotation, and they
    # must never be dropped by merge="same". A column that legitimately varies
    # per sample (e.g. per-sample QC) is NOT strain identity; leave it to concat.
    # For genuine identity-bearing columns (name contains "hpv"/"strain"/the
    # canonical id columns) a conflict is a reference-integrity error -> raise.
    touched_cols: set[str] = set()
    for gene, cols in seen.items():
        if gene not in merged.var_names:
            continue
        for col, vals in cols.items():
            if len(vals) == 1:
                if col not in merged.var.columns:
                    merged.var[col] = pd.Series(index=merged.var_names, dtype=object)
                merged.var.loc[gene, col] = vals[0]
                touched_cols.add(col)
            elif _is_identity_column(col):
                raise ValueError(
                    f"Inconsistent HPV strain annotation for '{gene}' column "
                    f"'{col}': {vals!r} differ across merged samples. This "
                    f"indicates a reference/labeling integrity error and must "
                    f"not be silently merged."
                )

    # Every re-attached column above is created as `dtype=object` and only the HPV
    # gene rows get a value — every non-HPV row stays as float NaN. For a STRING
    # identity column (gene_id, hpv_type, ...) that would leave an object column mixing
    # `str` and `float('nan')`, which h5py refuses to serialize ("Can't implicitly
    # convert non-string objects to strings") when this AnnData (or its `.raw`) is
    # written. The NaN holes are filled per column according to what the present
    # (non-null) values are —
    # string columns get a clean "" (uniform str, h5py-writable); numeric columns are
    # coerced back to a real numeric dtype rather than object (we never coerce a
    # numeric-looking *string*, since we branch on the actual python types present).
    for col in touched_cols:
        merged.var[col] = _serializable_var_column(merged.var[col])

    return merged


# Column-name anchors for HPV *strain-identity* annotation (the load-bearing
# per-strain block). Kept deliberately broad + substring-based so a future
# identity column (hpv_strain, hpv_clade, ...) is caught without a hard-coded
# exhaustive list.
_HPV_IDENTITY_COL_TOKENS = ("hpv", "strain")
_HPV_IDENTITY_COL_EXACT = {"gene_id", "gene_ids", "gene_name", "gene_names"}


def _is_identity_column(col: str) -> bool:
    c = str(col).lower()
    return (col in _HPV_IDENTITY_COL_EXACT) or any(
        tok in c for tok in _HPV_IDENTITY_COL_TOKENS
    )


def _values_equal(a, b) -> bool:
    """Equality treating NaN==NaN as True (for dedup/consistency checks)."""
    try:
        if bool(pd.isna(a)) and bool(pd.isna(b)):
            return True
    except (TypeError, ValueError):
        pass
    try:
        return bool(a == b)
    except Exception:
        return a is b


def merge_samples(
    h5ad_files: list[str],
    metadata_csv: str | None,
) -> ad.AnnData:
    """Concatenate per-sample h5ads into a single AnnData."""
    LOG.info(f"Merging {len(h5ad_files)} samples...")
    adatas = []
    dropped: list[tuple[str, int]] = []
    for path in h5ad_files:
        a = sc.read_h5ad(path)
        # Ensure sample_id is set (fallback to filename stem). Strip only the
        # trailing per-stage suffix (_qc/_ambient/_doublets) — do NOT split on
        # the first "_", which would corrupt scforge_id sample names like
        # "ABC_SRX1234567" (→ "ABC"). This fallback rarely fires (stage 01
        # always writes obs['sample_id']) but must be scforge_id-safe.
        if "sample_id" not in a.obs.columns:
            stem = Path(path).stem
            a.obs["sample_id"] = re.sub(r"_(qc|ambient|doublets)$", "", stem)
        # Min-cells gate: a sample whose POST-QC cell count is below the floor is a
        # degenerate remnant — unanalyzable, and its per-batch loess/PCA breaks
        # HVG/clustering at cohort scale. It is dropped (with accounting) rather
        # than carried into the merged atlas.
        sid = str(a.obs["sample_id"].iloc[0]) if a.n_obs else Path(path).stem
        if a.n_obs < MIN_CELLS_PER_SAMPLE:
            dropped.append((sid, int(a.n_obs)))
            continue
        adatas.append(a)

    if dropped:
        LOG.warning(
            f"  Dropped {len(dropped)} sample(s) with < {MIN_CELLS_PER_SAMPLE} post-QC "
            "cells (degenerate remnants): "
            + ", ".join(f"{s}({n})" for s, n in dropped)
        )
    if not adatas:
        raise ValueError(
            f"No samples with >= {MIN_CELLS_PER_SAMPLE} post-QC cells to merge"
        )

    adata = merge_var_preserving_hpv(adatas)
    adata.obs_names_make_unique()
    adata.uns["merge_min_cells"] = int(MIN_CELLS_PER_SAMPLE)
    adata.uns["merge_dropped_samples"] = {s: n for s, n in dropped}
    LOG.info(
        f"  Merged: {adata.n_obs:,} cells x {adata.n_vars:,} genes "
        f"({len(adatas)} samples; {len(dropped)} dropped < {MIN_CELLS_PER_SAMPLE} cells)"
    )

    # Attach clinical metadata if provided
    if metadata_csv and Path(metadata_csv).exists():
        meta = read_metadata_table(metadata_csv)
        if "sample_id" in meta.columns:
            meta = meta.set_index("sample_id")
            for col in meta.columns:
                if col not in adata.obs.columns:
                    adata.obs[col] = adata.obs["sample_id"].map(meta[col])
            LOG.info(f"  Attached metadata columns: {list(meta.columns)}")

    return adata


# ============================================================================
# NORMALIZATION
# ============================================================================

def read_metadata_table(path: str):
    """Read a sample-metadata table, auto-detecting CSV vs TSV.

    A sample-metadata table is often TSV; the default-comma pd.read_csv would
    collapse a TSV into ONE column ('sample_id' absent). sep=None + engine='python'
    sniffs the delimiter so both CSV and TSV work.
    """
    return pd.read_csv(path, sep=None, engine="python")


def normalize(adata: ad.AnnData) -> ad.AnnData:
    """Normalize + log1p. The count BASIS for the science is the ambient-corrected
    matrix when a ``decontaminated`` layer is present (CellBender output threaded
    02 -> 03 -> merge); otherwise raw X. Raw counts are ALWAYS preserved as
    ``counts_raw``; the basis used downstream is ``counts``.

    Ambient correction must reach normalization/integration/clustering, so
    normalize() starts from the corrected layer rather than raw X
    (layers['counts']=X.copy()).
    Presence-based (not uns-flag based) because the layer survives ad.concat while
    uns may not; safe because ``decontaminated`` == raw when no correction ran.
    """
    LOG.info("Normalizing...")
    # Always preserve the raw counts that entered the stage.
    adata.layers["counts_raw"] = adata.X.copy()
    if "decontaminated" in adata.layers:
        LOG.info("  Count basis: ambient-corrected (layers['decontaminated'])")
        adata.X = adata.layers["decontaminated"].copy()
    else:
        LOG.info("  Count basis: raw (no 'decontaminated' layer present)")
    adata.layers["counts"] = adata.X.copy()  # the basis fed to the science
    sc.pp.normalize_total(adata, target_sum=NORMALIZE_TARGET_SUM)
    sc.pp.log1p(adata)
    adata.raw = adata  # keep normalized expression before HVG subsetting
    return adata


# ============================================================================
# HVG SELECTION
# ============================================================================

def select_hvg(adata: ad.AnnData, n_top_genes: int = HVG_N_TOP_GENES) -> ad.AnnData:
    """Batch-aware HVG selection; removes MT/HB/MALAT1 from HVG set."""
    LOG.info(f"Selecting {n_top_genes} HVGs (batch_key=sample_id)...")

    # Detect batch column
    batch_key = "sample_id" if "sample_id" in adata.obs.columns else None

    try:
        sc.pp.highly_variable_genes(
            adata,
            flavor=HVG_FLAVOR,
            n_top_genes=n_top_genes,
            batch_key=batch_key,
            span=0.3,
            inplace=True,
        )
    except Exception as exc:
        # seurat_v3 runs a per-batch loess that raises "near singularities" on
        # degenerate/tiny samples.
        # Fall back to POOLED HVG (no batch_key): a single loess over all cells,
        # robust at cohort scale. Less batch-aware, but only triggers on failure.
        LOG.warning(
            f"  Batched HVG ({HVG_FLAVOR}, batch_key={batch_key}) failed ({exc}); "
            "retrying POOLED (no batch_key)."
        )
        sc.pp.highly_variable_genes(
            adata,
            flavor=HVG_FLAVOR,
            n_top_genes=n_top_genes,
            batch_key=None,
            span=0.3,
            inplace=True,
        )

    # Flag artifact genes
    is_mt = adata.var_names.str.startswith(MT_PREFIX)
    is_hb = adata.var_names.isin(HB_GENES)
    is_malat1 = adata.var_names.isin(MALAT1)
    artifact = is_mt | is_hb | is_malat1

    # Remove artifacts from HVG set
    n_before = adata.var["highly_variable"].sum()
    adata.var.loc[artifact, "highly_variable"] = False
    n_after = adata.var["highly_variable"].sum()

    # Count how many batches each HVG is detected in
    if batch_key and f"highly_variable_nbatches" in adata.var.columns:
        adata.var["n_batches_hvg"] = adata.var.get("highly_variable_nbatches", 0)
    else:
        adata.var["n_batches_hvg"] = np.nan

    LOG.info(
        f"  HVGs: {n_before} selected, {n_after} retained after removing "
        f"{artifact.sum()} artifact genes"
    )

    return adata


# ============================================================================
# CELL CYCLE SCORING
# ============================================================================

def score_cell_cycle(adata: ad.AnnData) -> ad.AnnData:
    """Score S phase and G2M phase; assign phase."""
    LOG.info("Scoring cell cycle phases...")
    # Filter gene lists to genes present in dataset
    s_genes_present = [g for g in S_PHASE_GENES if g in adata.var_names]
    g2m_genes_present = [g for g in G2M_PHASE_GENES if g in adata.var_names]

    if len(s_genes_present) < 5 or len(g2m_genes_present) < 5:
        LOG.warning(
            f"  Insufficient cell cycle genes found "
            f"(S: {len(s_genes_present)}, G2M: {len(g2m_genes_present)}); "
            f"setting phase=unknown"
        )
        adata.obs["S_score"] = 0.0
        adata.obs["G2M_score"] = 0.0
        adata.obs["phase"] = "Unknown"
        return adata

    sc.tl.score_genes_cell_cycle(
        adata,
        s_genes=s_genes_present,
        g2m_genes=g2m_genes_present,
        random_state=RANDOM_SEED,
    )
    LOG.info(
        f"  Cell cycle phase distribution: "
        f"{adata.obs['phase'].value_counts().to_dict()}"
    )
    return adata


# ============================================================================
# PCA
# ============================================================================

def run_pca(adata: ad.AnnData, n_comps: int = N_PCS) -> ad.AnnData:
    """Run PCA on the HVG subset.

    Scaling with ``zero_center=True`` densifies the matrix (zero-centering kills
    sparsity), so scaling the full ~20k-gene cohort object is a cohort-scale OOM
    at 378 samples. PCA only ever uses the HVGs and per-gene z-scoring is
    independent across columns, so we scale an HVG-sized *copy* instead and copy
    the result back. This leaves the merged ``.X`` as sparse log-normalized
    expression (no downstream stage consumes the scaled full matrix: 05 uses
    ``X_pca``/``layers['counts']``, 06/07 use obsm embeddings, 08 rebuilds from
    ``layers['counts']``, 11 uses ``layers['counts']``) and yields an ``X_pca``
    identical to scaling the full matrix then running PCA.
    """
    hvg_mask = adata.var["highly_variable"].to_numpy()
    LOG.info(f"Running PCA on {int(hvg_mask.sum()):,} HVGs (scaling HVG subset only)...")

    adata_hvg = adata[:, hvg_mask].copy()
    sc.pp.scale(adata_hvg, max_value=10, zero_center=True)
    sc.pp.pca(adata_hvg, n_comps=n_comps, svd_solver="arpack", random_state=RANDOM_SEED)

    # Copy PCA results back onto the full object; .X stays log-normalized.
    adata.obsm["X_pca"] = adata_hvg.obsm["X_pca"]
    if "pca" in adata_hvg.uns:
        adata.uns["pca"] = adata_hvg.uns["pca"]
    # Map loadings back to the full gene set (zeros for non-HVG) for faithfulness.
    if "PCs" in adata_hvg.varm:
        full_pcs = np.zeros(
            (adata.n_vars, adata_hvg.varm["PCs"].shape[1]),
            dtype=adata_hvg.varm["PCs"].dtype,
        )
        full_pcs[hvg_mask, :] = adata_hvg.varm["PCs"]
        adata.varm["PCs"] = full_pcs
    return adata


# ============================================================================
# FIGURES
# ============================================================================

def fig_hvg_mean_dispersion(adata: ad.AnnData, results_dir: Path) -> None:
    set_journal_style()
    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN))
    is_hvg = adata.var["highly_variable"]
    means = adata.var.get("means", pd.Series(np.nan, index=adata.var_names))
    disps = adata.var.get("dispersions_norm", pd.Series(np.nan, index=adata.var_names))

    # Non-HVG in gray
    ax.scatter(means[~is_hvg], disps[~is_hvg], s=0.3, alpha=0.2,
               color="#C0C0C0", rasterized=True, label="Not HVG")
    # HVG in color
    ax.scatter(means[is_hvg], disps[is_hvg], s=0.6, alpha=0.6,
               color="#4E79A7", rasterized=True, label=f"HVG (n={is_hvg.sum():,})")

    ax.set_xlabel("Mean expression (log1p)")
    ax.set_ylabel("Normalized dispersion")
    ax.set_title("Highly variable gene selection", fontsize=7)
    ax.legend(frameon=False, fontsize=5, markerscale=3)
    despine(ax)

    data_out = pd.DataFrame({
        "mean": means, "dispersion_norm": disps, "highly_variable": is_hvg
    })
    save_fig(fig, results_dir, "hvg_mean_vs_dispersion", data=data_out)


def fig_hvg_batch_detection(adata: ad.AnnData, results_dir: Path) -> None:
    if "n_batches_hvg" not in adata.var.columns:
        return
    set_journal_style()
    hvg_batches = adata.var.loc[adata.var["highly_variable"], "n_batches_hvg"].dropna()
    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN))
    ax.hist(hvg_batches, bins=min(40, int(hvg_batches.max())),
            color="#59A14F", edgecolor="none", alpha=0.8)
    ax.set_xlabel("Number of batches gene is HVG in")
    ax.set_ylabel("Number of HVGs")
    ax.set_title("Batch detection of HVGs", fontsize=7)
    despine(ax)
    save_fig(fig, results_dir, "hvg_batch_detection_counts",
             data=pd.DataFrame({"n_batches_hvg": hvg_batches}))


def fig_pca_variance(adata: ad.AnnData, results_dir: Path) -> None:
    set_journal_style()
    if "pca" not in adata.uns or "variance_ratio" not in adata.uns["pca"]:
        return
    var_ratio = adata.uns["pca"]["variance_ratio"] * 100
    cumulative = np.cumsum(var_ratio)
    n = len(var_ratio)

    fig, ax1 = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN))
    ax2 = ax1.twinx()
    ax1.bar(range(1, n + 1), var_ratio, color="#4E79A7", alpha=0.8, edgecolor="none")
    ax2.plot(range(1, n + 1), cumulative, color="#E15759", lw=1.0, marker=".", markersize=2)
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Variance explained (%)", color="#4E79A7")
    ax2.set_ylabel("Cumulative variance (%)", color="#E15759")
    ax2.tick_params(colors="#E15759")
    ax1.tick_params(colors="#4E79A7")
    ax1.set_title("PCA variance explained", fontsize=7)

    data_out = pd.DataFrame({
        "pc": range(1, n + 1),
        "variance_pct": var_ratio,
        "cumulative_pct": cumulative,
    }).set_index("pc")
    save_fig(fig, results_dir, "pca_variance_explained", data=data_out)


def fig_pca_loadings(adata: ad.AnnData, results_dir: Path, n_pcs: int = 6, top_n: int = 10) -> None:
    set_journal_style()
    if "PCs" not in adata.varm:
        return
    hvg_idx = adata.var["highly_variable"]
    loadings = adata.varm["PCs"][hvg_idx, :n_pcs]
    gene_names = adata.var_names[hvg_idx]

    fig, axes = plt.subplots(1, n_pcs, figsize=(FIG_FULL_WIDTH_IN, 2.2))
    for i, ax in enumerate(axes):
        pc_loadings = loadings[:, i]
        top_pos_idx = np.argsort(pc_loadings)[-top_n:][::-1]
        top_neg_idx = np.argsort(pc_loadings)[:top_n]
        combined_idx = np.concatenate([top_pos_idx, top_neg_idx])
        combined_genes = gene_names[combined_idx]
        combined_vals = pc_loadings[combined_idx]
        colors = ["#E15759" if v > 0 else "#4E79A7" for v in combined_vals]

        y = range(len(combined_vals))
        ax.barh(list(y), combined_vals, color=colors, height=0.7, edgecolor="none")
        ax.set_yticks(list(y))
        ax.set_yticklabels(combined_genes, fontsize=4)
        ax.axvline(0, color="black", lw=0.5)
        ax.set_title(f"PC{i+1}", fontsize=7)
        ax.set_xlabel("Loading", fontsize=5)
        despine(ax)

    fig.suptitle("Top PCA loadings per component", fontsize=8)
    plt.tight_layout()
    save_fig(fig, results_dir, "pca_loadings_top_genes")


def fig_pca_covariate_correlations(adata: ad.AnnData, results_dir: Path, n_pcs: int = 30) -> None:
    import seaborn as sns
    set_journal_style()
    if "X_pca" not in adata.obsm:
        return
    X_pca = adata.obsm["X_pca"][:, :n_pcs]
    available_covs = [c for c in TECHNICAL_COVARIATES if c in adata.obs.columns]
    if not available_covs:
        return

    corr_matrix = np.zeros((n_pcs, len(available_covs)))
    pval_matrix = np.zeros((n_pcs, len(available_covs)))
    for j, cov in enumerate(available_covs):
        vals = pd.to_numeric(adata.obs[cov], errors="coerce").fillna(0).values
        for i in range(n_pcs):
            r, p = pearsonr(X_pca[:, i], vals)
            corr_matrix[i, j] = r
            pval_matrix[i, j] = p

    corr_df = pd.DataFrame(corr_matrix,
                           index=[f"PC{i+1}" for i in range(n_pcs)],
                           columns=available_covs)

    fig_h = max(3.0, n_pcs * 0.25)
    fig = plt.figure(figsize=(FIG_1P5_COL_IN, fig_h))
    ax = fig.add_subplot(111)
    sns.heatmap(corr_df, ax=ax, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                linewidths=0.2, linecolor="white",
                cbar_kws={"label": "Pearson r", "shrink": 0.4},
                annot=True, fmt=".2f", annot_kws={"size": 4})
    ax.set_title("PC vs technical covariate correlations", fontsize=7)
    ax.tick_params(labelsize=5)
    plt.tight_layout()
    save_fig(fig, results_dir, "pca_correlation_with_covariates", data=corr_df)


def fig_pca_colored_by_covariates(adata: ad.AnnData, results_dir: Path) -> None:
    set_journal_style()
    if "X_pca" not in adata.obsm:
        return
    pc1 = adata.obsm["X_pca"][:, 0]
    pc2 = adata.obsm["X_pca"][:, 1]

    plot_covs = [
        ("sample_id", "Sample", "categorical"),
        ("total_counts", "Total counts", "continuous"),
        ("pct_counts_mt", "Mitochondrial %", "continuous"),
        ("pct_counts_ribo", "Ribosomal %", "continuous"),
        ("S_score", "S phase score", "continuous"),
        ("G2M_score", "G2M phase score", "continuous"),
    ]
    available = [(k, l, t) for k, l, t in plot_covs if k in adata.obs.columns]
    n = len(available)
    ncols = 3
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(FIG_FULL_WIDTH_IN, nrows * 2.2))
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, (key, label, dtype) in zip(axes_flat, available):
        if dtype == "continuous":
            vals = pd.to_numeric(adata.obs[key], errors="coerce").fillna(0).values
            sc_plot = ax.scatter(pc1, pc2, c=vals, cmap=SEQUENTIAL_CMAP,
                                 s=0.3, alpha=0.4, rasterized=True)
            plt.colorbar(sc_plot, ax=ax, shrink=0.6)
        else:
            cats = adata.obs[key].astype("category")
            unique_cats = cats.cat.categories
            palette = {c: EXTENDED_PALETTE[i % len(EXTENDED_PALETTE)]
                       for i, c in enumerate(unique_cats)}
            colors = cats.map(palette).values
            ax.scatter(pc1, pc2, c=colors, s=0.3, alpha=0.4, rasterized=True)
        ax.set_title(label, fontsize=7)
        ax.set_xlabel("PC1", fontsize=6)
        ax.set_ylabel("PC2", fontsize=6)
        despine(ax)

    # Hide unused axes
    for ax in axes_flat[len(available):]:
        ax.set_visible(False)

    fig.suptitle("PCA colored by covariates", fontsize=8)
    plt.tight_layout()
    save_fig(fig, results_dir, "pca_colored_by_covariates")


def fig_cell_cycle_barplot(adata: ad.AnnData, results_dir: Path) -> None:
    if "phase" not in adata.obs.columns or "sample_id" not in adata.obs.columns:
        return
    set_journal_style()
    phase_counts = (
        adata.obs.groupby(["sample_id", "phase"])
        .size()
        .unstack(fill_value=0)
    )
    phase_pct = phase_counts.div(phase_counts.sum(axis=1), axis=0)
    n = len(phase_pct)

    phase_colors = {"G1": "#4E79A7", "S": "#F28E2B", "G2M": "#E15759", "Unknown": "#BAB0AC"}
    fig, ax = plt.subplots(figsize=(max(FIG_FULL_WIDTH_IN, n * 0.12), 2.5))
    bottom = np.zeros(n)
    for phase in phase_pct.columns:
        color = phase_colors.get(phase, "#7F7F7F")
        ax.bar(range(n), phase_pct[phase].values, bottom=bottom,
               color=color, label=phase, edgecolor="none", width=0.85)
        bottom += phase_pct[phase].fillna(0).values
    ax.set_xticks(range(n))
    ax.set_xticklabels(phase_pct.index, rotation=90, fontsize=4)
    ax.set_ylabel("Proportion")
    ax.set_xlabel("Sample")
    ax.legend(frameon=False, fontsize=5)
    despine(ax)
    save_fig(fig, results_dir, "cell_cycle_phase_barplot", data=phase_pct)


def fig_cell_cycle_umap(adata: ad.AnnData, results_dir: Path) -> None:
    if "phase" not in adata.obs.columns or "X_pca" not in adata.obsm:
        return
    set_journal_style()
    # Viz-only cell-cycle UMAP. adata.copy() OOMs AND a full-cohort UMAP segfaults in
    # pynndescent at ~1.86M cells, so compute on a representative subsample of the PCA
    # embedding (this figure is the only consumer; 05 recomputes X_umap_unintegrated).
    n = adata.n_obs
    max_cells = 200_000
    if n > max_cells:
        rng = np.random.default_rng(RANDOM_SEED)
        idx = np.sort(rng.choice(n, size=max_cells, replace=False))
        LOG.info(f"  Cell-cycle UMAP on {max_cells:,}-cell subsample of {n:,} "
                 "(full-cohort pynndescent segfaults)...")
    else:
        idx = np.arange(n)
        LOG.info("  Computing UMAP from unintegrated PCA for cell cycle visualization...")
    tmp = ad.AnnData(obs=pd.DataFrame(index=[str(i) for i in range(len(idx))]))
    tmp.obsm["X_pca"] = np.asarray(adata.obsm["X_pca"])[idx]
    n_pcs = min(30, tmp.obsm["X_pca"].shape[1])
    sc.pp.neighbors(tmp, use_rep="X_pca", n_neighbors=15, n_pcs=n_pcs,
                    random_state=RANDOM_SEED)
    sc.tl.umap(tmp, random_state=RANDOM_SEED)
    umap = tmp.obsm["X_umap"]

    phase_colors = {"G1": "#4E79A7", "S": "#F28E2B", "G2M": "#E15759", "Unknown": "#BAB0AC"}
    colors = adata.obs["phase"].iloc[idx].map(phase_colors).fillna("#7F7F7F").values

    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN))
    ax.scatter(umap[:, 0], umap[:, 1], c=colors, s=0.5, alpha=0.5, rasterized=True)
    from matplotlib.patches import Patch
    patches = [Patch(color=c, label=p) for p, c in phase_colors.items()]
    ax.legend(handles=patches, frameon=False, fontsize=5, markerscale=2)
    ax.set_title("Cell cycle phases (unintegrated UMAP)", fontsize=7)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
    despine(ax)

    save_fig(fig, results_dir, "cell_cycle_umap")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Merge, normalize, HVG, PCA, cell cycle")
    parser.add_argument("--input-files", nargs="+", required=True,
                        help="Per-sample doublet-cleaned h5ad files")
    parser.add_argument("--metadata", default="", help="Sample metadata CSV (optional)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-top-genes", type=int, default=HVG_N_TOP_GENES)
    parser.add_argument("--n-pcs", type=int, default=N_PCS)
    parser.add_argument("--results-dir", default=".")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    ensure_dirs(results_dir / "figures", results_dir / "stats")

    LOG.info("=== Step 04: Normalize, HVG, PCA ===")

    # ------------------------------------------------------------------
    # 1. Merge
    # ------------------------------------------------------------------
    with Timer("Merge", LOG):
        adata = merge_samples(
            args.input_files,
            args.metadata if args.metadata else None,
        )

    # ------------------------------------------------------------------
    # 2. Normalize
    # ------------------------------------------------------------------
    with Timer("Normalize", LOG):
        adata = normalize(adata)

    # ------------------------------------------------------------------
    # 3. HVG
    # ------------------------------------------------------------------
    with Timer("HVG selection", LOG):
        adata = select_hvg(adata, n_top_genes=args.n_top_genes)

    # ------------------------------------------------------------------
    # 4. Cell cycle scoring (before PCA scaling)
    # ------------------------------------------------------------------
    with Timer("Cell cycle scoring", LOG):
        adata = score_cell_cycle(adata)

    # ------------------------------------------------------------------
    # 5. PCA
    # ------------------------------------------------------------------
    with Timer("PCA", LOG):
        adata = run_pca(adata, n_comps=args.n_pcs)

    # ------------------------------------------------------------------
    # 6. Figures
    # ------------------------------------------------------------------
    # Figures are non-essential diagnostics — a plotting edge case (e.g. pooled-HVG
    # leaving n_batches NaN, or a degenerate covariate) must NEVER crash stage 04
    # and forfeit the ~2h merge/PCA. Each figure runs independently; failures log + skip.
    with Timer("Figures", LOG):
        for _fn in (
            fig_hvg_mean_dispersion,
            fig_hvg_batch_detection,
            fig_pca_variance,
            fig_pca_loadings,
            fig_pca_covariate_correlations,
            fig_pca_colored_by_covariates,
            fig_cell_cycle_barplot,
            fig_cell_cycle_umap,
        ):
            try:
                _fn(adata, results_dir)
            except Exception as exc:
                LOG.warning(f"  figure {_fn.__name__} failed ({exc}); skipping")

    # ------------------------------------------------------------------
    # 7. Statistics
    # ------------------------------------------------------------------
    n_hvg = int(adata.var["highly_variable"].sum())

    hvg_df = adata.var[["highly_variable", "n_batches_hvg"]].copy()
    for col in ["means", "dispersions", "dispersions_norm"]:
        if col in adata.var.columns:
            hvg_df[col] = adata.var[col]
    save_stats(hvg_df, results_dir, "hvg_list")

    if "pca" in adata.uns and "variance_ratio" in adata.uns["pca"]:
        vr = adata.uns["pca"]["variance_ratio"] * 100
        pca_var_df = pd.DataFrame({
            "variance_pct": vr,
            "cumulative_pct": np.cumsum(vr),
        }, index=[f"PC{i+1}" for i in range(len(vr))])
        save_stats(pca_var_df, results_dir, "pca_variance_explained")

    if "phase" in adata.obs.columns and "sample_id" in adata.obs.columns:
        cc_per_sample = (
            adata.obs.groupby(["sample_id", "phase"])
            .size()
            .unstack(fill_value=0)
        )
        save_stats(cc_per_sample, results_dir, "cell_cycle_per_sample")

    norm_summary = pd.DataFrame([{
        "n_cells_total": adata.n_obs,
        "n_genes_total": adata.n_vars,
        "n_hvg": n_hvg,
        "normalization_method": "normalize_total + log1p",
        "target_sum": NORMALIZE_TARGET_SUM,
        "hvg_flavor": HVG_FLAVOR,
        "n_pcs": args.n_pcs,
    }]).T
    norm_summary.columns = ["value"]
    save_stats(norm_summary, results_dir, "normalization_summary")

    save_json({
        "n_cells": adata.n_obs,
        "n_hvg": n_hvg,
        "n_pcs": args.n_pcs,
        "samples": list(adata.obs.get("sample_id", pd.Series(["unknown"])).unique()),
        "software": get_software_versions(),
    }, results_dir, "normalization_run_info")

    # ------------------------------------------------------------------
    # 8. Save
    # ------------------------------------------------------------------
    save_h5ad(adata, args.output, LOG)
    LOG.info("=== Step 04 complete ===")


if __name__ == "__main__":
    main()
