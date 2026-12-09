"""
Step 03: Doublet detection using Scrublet + SOLO (per sample).

Consensus strategy:
  - Run Scrublet (fast, simulation-based)
  - Optionally run SOLO (deep learning, from scvi-tools)
  - Consensus doublet = called by BOTH methods
  - Store all scores in obs; remove consensus doublets

Outputs
-------
  data/    <sample_id>_doublets.h5ad
  figures/ doublet_score_histogram_<sample>.pdf/png
           doublet_rate_per_sample_barplot.pdf/png
           doublet_scrublet_vs_solo_scatter.pdf/png
           doublet_agreement_heatmap.pdf/png
           doublet_umap_overlay.pdf/png
  stats/   doublet_per_sample_summary.csv
           doublet_agreement_stats.csv
           doublet_per_cell.csv.gz
           doublet_aggregate_summary.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

from scforge.config import (
    DOUBLET_EXPECTED_RATE,
    SCRUBLET_N_PRIN_COMPS,
    SCRUBLET_MAX_RATE,
    DOUBLET_USE_SOLO_DEFAULT,
    RANDOM_SEED,
)
from scforge.figure_utils import (
    FIG_1P5_COL_IN,
    FIG_FULL_WIDTH_IN,
    confusion_heatmap,
    despine,
    save_fig,
    save_json,
    save_stats,
    set_journal_style,
)
from scforge.utils import (
    Timer,
    cohen_kappa,
    ensure_dirs,
    get_logger,
    get_software_versions,
    save_h5ad,
)

LOG = get_logger("03_doublet_detection")


# ============================================================================
# SCRUBLET
# ============================================================================

def _raw_count_matrix(adata: ad.AnnData):
    """Return RAW UMI counts for doublet detection.

    Scrublet/SOLO simulate doublets by SUMMING raw count profiles and model the
    KNN-in-PCA structure of integer UMIs. The ambient-corrected 'decontaminated'
    layer (CellBender-corrected) is smoothed/redistributed,
    which flattens the bimodal doublet-score distribution so the KDE auto-threshold
    can land above the data and under-call. Prefer the raw layer, which stage 02 writes as
    'counts_raw' (or 'counts'); X is raw at stage 03 (pre-normalization).
    Never use 'decontaminated'.
    """
    for k in ("counts_raw", "counts"):
        if k in adata.layers:
            return adata.layers[k]
    return adata.X


def run_scrublet(
    adata: ad.AnnData,
    expected_doublet_rate: float = DOUBLET_EXPECTED_RATE,
    n_prin_comps: int = SCRUBLET_N_PRIN_COMPS,
    random_state: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, float]:
    try:
        import scrublet as scr
    except ImportError:
        LOG.error("scrublet not installed. Run: pip install scrublet")
        raise

    from scipy.sparse import issparse
    count_matrix = _raw_count_matrix(adata)

    if issparse(count_matrix):
        count_matrix = count_matrix.copy()

    LOG.info(
        f"  Running Scrublet on {adata.n_obs:,} cells "
        f"(expected rate={expected_doublet_rate:.1%})"
    )

    scrub = scr.Scrublet(
        count_matrix,
        expected_doublet_rate=expected_doublet_rate,
        random_state=random_state,
    )
    # Cap PCs by input dims; Scrublet ALSO gene-filters internally, which can
    # shrink the matrix further (a ~28-cell sample drops to ~20 informative genes),
    # making its PCA raise "n_components=N must be between 1 and min(...)". Doublet
    # detection on such tiny samples is meaningless anyway — degrade to no-doublets
    # and KEEP the cells rather than crash the (388-sample) cohort.
    n_comps = min(n_prin_comps, adata.n_obs - 1, adata.n_vars - 1)
    no_call = (
        np.zeros(adata.n_obs),
        np.zeros(adata.n_obs, dtype=bool),
        float("nan"),
    )
    if adata.n_obs < 10:
        LOG.warning(f"  Scrublet skipped ({adata.n_obs} cells < 10); no doublet calls (kept)")
        return no_call
    try:
        doublet_scores, predicted = scrub.scrub_doublets(
            n_prin_comps=n_comps, verbose=False
        )
    except Exception as exc:
        LOG.warning(
            f"  Scrublet failed ({adata.n_obs} cells; {exc}); no doublet calls for "
            "this sample (cells kept)"
        )
        return no_call
    if predicted is None:
        # Scrublet couldn't auto-identify a threshold (common on small/degenerate
        # samples) -> treat as no confident doublet calls.
        LOG.warning("  Scrublet could not auto-threshold; no doublet calls (kept)")
        return np.asarray(doublet_scores), np.zeros(adata.n_obs, dtype=bool), float("nan")
    threshold = getattr(scrub, "threshold_", float("nan"))
    n_d = int(np.asarray(predicted).sum())
    rate = n_d / adata.n_obs
    # Rate-plausibility guard: an auto-threshold that calls > SCRUBLET_MAX_RATE of
    # cells is degenerate (KDE placed the cut inside the singlet mode on a small/
    # noisy sample). Reject it and make NO calls — keep the cells rather than
    # mass-delete 50-87% of a sample. Real 10x doublet rates are far below this.
    if rate > SCRUBLET_MAX_RATE:
        LOG.warning(
            f"  Scrublet auto-threshold implausible ({rate:.0%} > "
            f"{SCRUBLET_MAX_RATE:.0%} of cells); rejecting calls (cells kept)"
        )
        return np.asarray(doublet_scores), np.zeros(adata.n_obs, dtype=bool), float("nan")
    LOG.info(
        f"  Scrublet: {n_d:,} doublets ({100.0 * rate:.1f}%), "
        f"threshold={threshold:.4f}"
    )
    return doublet_scores, predicted, threshold


# ============================================================================
# SOLO (scvi-tools)
# ============================================================================

def run_solo(
    adata: ad.AnnData, random_state: int = RANDOM_SEED
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Run SOLO doublet detection. Returns ``(scores, calls, ok)``.

    ``ok=False`` signals SOLO did NOT produce a usable call (scvi-tools absent, or
    an internal failure such as the seurat_v3 HVG loess singularity that crashes on
    degenerate/low-variance samples) — the caller must then fall back to
    Scrublet-only rather than AND-ing with all-zeros (which would silently disable
    doublet removal for that sample). NEVER raises: at 388-sample cohort scale one
    bad sample must not terminate the whole run.
    """
    n = adata.n_obs
    fail = (np.zeros(n), np.zeros(n, dtype=bool), False)
    try:
        import scvi
        from scvi.external import SOLO
    except ImportError:
        LOG.warning("scvi-tools not installed -- skipping SOLO (Scrublet-only)")
        return fail

    from scipy.sparse import issparse
    LOG.info("  Running SOLO doublet detection...")
    try:
        solo_adata = adata.copy()

        X = _raw_count_matrix(solo_adata)   # raw counts, not the smoothed decontaminated layer
        if X is not solo_adata.X:
            if issparse(X):
                X = X.copy()
                X.data = np.round(X.data).astype(np.float32)
            else:
                X = np.round(X).astype(np.float32)
            solo_adata.X = X
        else:
            if issparse(solo_adata.X):
                solo_adata.X = solo_adata.X.astype(np.float32)

        # seurat_v3 HVG runs a loess fit that raises on near-singular (degenerate,
        # low-variance) samples — keep it INSIDE the try so such a sample degrades
        # to Scrublet-only instead of crashing the cohort.
        sc.pp.highly_variable_genes(
            solo_adata,
            flavor="seurat_v3",
            n_top_genes=min(2000, solo_adata.n_vars),
            inplace=True,
        )
        solo_adata = solo_adata[:, solo_adata.var["highly_variable"]].copy()

        scvi.model.SCVI.setup_anndata(solo_adata)
        scvi_model = scvi.model.SCVI(solo_adata, n_latent=10, n_layers=1)
        scvi_model.train(
            max_epochs=200,
            train_size=0.9,
            early_stopping=True,
            early_stopping_patience=20,
        )
        solo_model = SOLO.from_scvi_model(scvi_model)
        solo_model.train(max_epochs=200, train_size=0.9, early_stopping=True)
        preds = solo_model.predict(include_simulated_doublets=False)
        solo_scores = preds["doublet"].values
        solo_predicted = solo_scores > 0.5
        n_d = int(solo_predicted.sum())
        LOG.info(f"  SOLO: {n_d:,} doublets ({100.0 * n_d / n:.1f}%)")
        return solo_scores, solo_predicted, True
    except Exception as exc:
        LOG.warning(
            f"  SOLO failed ({exc}); degrading to Scrublet-only for this sample"
        )
        return fail


# ============================================================================
# FIGURES
# ============================================================================

def fig_score_histogram(
    adata: ad.AnnData, threshold: float, results_dir: Path
) -> None:
    set_journal_style()
    scores = adata.obs["scrublet_score"]
    sample_id = adata.obs["sample_id"].iloc[0]
    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN))
    ax.hist(scores, bins=60, color="#4E79A7", edgecolor="none", alpha=0.8, density=True)
    # threshold is NaN for tiny/degenerate samples where Scrublet couldn't fit;
    # skip the threshold annotations rather than crash on axvspan(NaN, ...).
    if np.isfinite(threshold):
        ax.axvline(threshold, color="#E15759", lw=1.0, ls="--",
                   label=f"Threshold={threshold:.3f}")
        ax.axvspan(threshold, float(scores.max()), alpha=0.1, color="#E15759")
        n_d = int((scores > threshold).sum())
    else:
        n_d = 0
    ax.set_xlabel("Scrublet doublet score")
    ax.set_ylabel("Density")
    ax.set_title(f"{sample_id}: n_doublets={n_d:,}", fontsize=7)
    if np.isfinite(threshold):
        ax.legend(frameon=False, fontsize=5)
    despine(ax)
    data_out = pd.DataFrame({"scrublet_score": scores.values,
                             "predicted_doublet": (scores > threshold).values},
                            index=adata.obs_names)
    save_fig(fig, results_dir, f"doublet_score_histogram_{sample_id}", data=data_out)


def fig_scrublet_solo_scatter(adata: ad.AnnData, results_dir: Path) -> None:
    if "solo_score" not in adata.obs.columns:
        return
    set_journal_style()
    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN))
    is_consensus = adata.obs["consensus_doublet"].astype(bool)
    for flag, color, label in [
        (True, "#E15759", "Consensus doublet"),
        (False, "#4E79A7", "Singlet"),
    ]:
        mask = is_consensus == flag
        ax.scatter(
            adata.obs.loc[mask, "scrublet_score"],
            adata.obs.loc[mask, "solo_score"],
            s=0.5, alpha=0.4, color=color, rasterized=True, label=label,
        )
    ax.axhline(0.5, color="#7F7F7F", lw=0.75, ls="--", label="SOLO threshold=0.5")
    ax.set_xlabel("Scrublet score")
    ax.set_ylabel("SOLO probability")
    ax.legend(markerscale=4, frameon=False, fontsize=5)
    despine(ax)
    data_out = adata.obs[["scrublet_score", "solo_score", "scrublet_call",
                           "solo_call", "consensus_doublet"]].copy()
    save_fig(fig, results_dir, "doublet_scrublet_vs_solo_scatter", data=data_out)


def fig_agreement_matrix(adata: ad.AnnData, results_dir: Path) -> None:
    if "solo_call" not in adata.obs.columns:
        return
    set_journal_style()
    from sklearn.metrics import confusion_matrix as skl_cm
    scrublet = adata.obs["scrublet_call"].astype(bool)
    solo = adata.obs["solo_call"].astype(bool)
    labels = [False, True]
    label_names = ["Singlet", "Doublet"]
    cm = pd.DataFrame(
        skl_cm(scrublet, solo, labels=labels),
        index=[f"Scrublet_{l}" for l in label_names],
        columns=[f"SOLO_{l}" for l in label_names],
    )
    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN))
    confusion_heatmap(cm, ax=ax, title="Scrublet vs SOLO agreement", normalize=True, fmt=".2f")
    save_fig(fig, results_dir, "doublet_agreement_heatmap", data=cm)


def fig_rate_barplot(per_sample_summary: pd.DataFrame, results_dir: Path) -> None:
    set_journal_style()
    methods = ["scrublet_doublet_pct", "solo_doublet_pct", "consensus_doublet_pct"]
    available = [m for m in methods if m in per_sample_summary.columns]
    if not available:
        return
    n = len(per_sample_summary)
    fig, ax = plt.subplots(figsize=(max(FIG_FULL_WIDTH_IN, n * 0.15), 2.5))
    x = np.arange(n)
    width = 0.8 / len(available)
    colors = ["#4E79A7", "#F28E2B", "#E15759"]
    for i, (method, color) in enumerate(zip(available, colors)):
        offset = (i - len(available) / 2 + 0.5) * width
        ax.bar(x + offset, per_sample_summary[method].values, width=width,
               color=color, label=method.replace("_doublet_pct", ""), edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels(per_sample_summary.index, rotation=90, fontsize=4)
    ax.set_ylabel("Doublet rate (%)")
    ax.set_xlabel("Sample")
    ax.legend(frameon=False, fontsize=5)
    despine(ax)
    save_fig(fig, results_dir, "doublet_rate_per_sample_barplot", data=per_sample_summary)


def fig_umap_overlay(adata: ad.AnnData, results_dir: Path) -> None:
    set_journal_style()
    if "X_umap" not in adata.obsm:
        LOG.info("  Computing quick UMAP for doublet visualization...")
        tmp = adata.copy()
        sc.pp.normalize_total(tmp, target_sum=1e4)
        sc.pp.log1p(tmp)
        sc.pp.highly_variable_genes(tmp, n_top_genes=min(2000, tmp.n_vars))
        tmp = tmp[:, tmp.var["highly_variable"]].copy()
        # Cap n_comps for tiny samples: sklearn PCA needs n_comps <= min(cells, genes).
        n_comps = max(2, min(30, tmp.n_obs - 1, tmp.n_vars - 1))
        sc.pp.pca(tmp, n_comps=n_comps, random_state=RANDOM_SEED)
        sc.pp.neighbors(tmp, n_pcs=n_comps, random_state=RANDOM_SEED)
        sc.tl.umap(tmp, random_state=RANDOM_SEED)
        adata.obsm["X_umap"] = tmp.obsm["X_umap"]

    fig, axes = plt.subplots(1, 2, figsize=(FIG_FULL_WIDTH_IN, 2.2))
    umap = adata.obsm["X_umap"]

    sc_plot = axes[0].scatter(umap[:, 0], umap[:, 1],
                              c=adata.obs["scrublet_score"].values,
                              cmap="YlOrRd", s=0.5, alpha=0.5, rasterized=True)
    plt.colorbar(sc_plot, ax=axes[0], shrink=0.6, label="Scrublet score")
    axes[0].set_title("Scrublet doublet score", fontsize=7)
    axes[0].set_xlabel("UMAP1"); axes[0].set_ylabel("UMAP2")
    despine(axes[0])

    from matplotlib.patches import Patch
    c_map = adata.obs["consensus_doublet"].map({True: "#E15759", False: "#D0D0D0"})
    axes[1].scatter(umap[:, 0], umap[:, 1], c=c_map.values, s=0.5, alpha=0.5, rasterized=True)
    axes[1].legend(handles=[Patch(color="#E15759", label="Doublet"),
                             Patch(color="#D0D0D0", label="Singlet")],
                   markerscale=2, frameon=False, fontsize=5)
    axes[1].set_title("Consensus doublet call", fontsize=7)
    axes[1].set_xlabel("UMAP1"); axes[1].set_ylabel("UMAP2")
    despine(axes[1])

    save_fig(fig, results_dir, "doublet_umap_overlay")


# ============================================================================
# PRE-DOUBLET CHECKPOINT (tag-don't-destroy)
# ============================================================================

def write_pre_doublet_checkpoint(
    adata: ad.AnnData,
    output_path: str | Path,
) -> Path:
    """
    Persist a "before" checkpoint of ALL cells prior to doublet removal
    (tag-don't-destroy).

    Writes ``<output_stem>.pre_doublet_filter.h5ad`` containing every cell
    (nothing removed) with a boolean ``is_doublet`` tag (mirroring the
    consensus call) plus the per-method scores/calls already present in
    ``.obs`` (scrublet_score/call, solo_score/call). Raw counts are left
    untouched and the input AnnData is not mutated.

    Returns the checkpoint path.
    """
    output_path = Path(output_path)
    # `.with_suffix("")` strips only ".h5ad"; build the suffixed name.
    ckpt_path = output_path.with_name(output_path.stem + ".pre_doublet_filter.h5ad")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Copy so writing the checkpoint never mutates the live object / raw counts.
    ckpt = adata.copy()
    ckpt.obs["is_doublet"] = ckpt.obs["consensus_doublet"].astype(bool)
    save_h5ad(ckpt, ckpt_path, LOG)
    return ckpt_path


# ============================================================================
# CONSENSUS
# ============================================================================

def doublet_consensus(scrublet_call, solo_call=None, use_solo=False, solo_ok=False):
    """Consensus doublet calls — **Scrublet is the sole caller**.

    SOLO/SCVI trained per-sample is diagnostic-only and NEVER gates removal, so
    consensus == Scrublet regardless of solo_call/use_solo/solo_ok (kept as
    params for call-site symmetry + provenance).
    """
    return np.asarray(scrublet_call, dtype=bool)


# ============================================================================
# MAIN
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Doublet detection (Scrublet; SOLO opt-in diagnostic)")
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    # SOLO defaults OFF; --use-solo enables the diagnostic, --no-use-solo forces off.
    parser.add_argument(
        "--use-solo", action=argparse.BooleanOptionalAction,
        default=DOUBLET_USE_SOLO_DEFAULT,
    )
    parser.add_argument("--expected-doublet-rate", type=float, default=DOUBLET_EXPECTED_RATE)
    parser.add_argument("--results-dir", default=".")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    ensure_dirs(results_dir / "figures", results_dir / "stats")

    LOG.info(f"=== Doublet detection: {args.sample_id} ===")

    adata = sc.read_h5ad(args.input)
    n_in = adata.n_obs
    LOG.info(f"  Input: {n_in:,} cells")

    # Scrublet
    with Timer("Scrublet", LOG):
        scrublet_scores, scrublet_calls, scrublet_threshold = run_scrublet(
            adata, expected_doublet_rate=args.expected_doublet_rate
        )
    adata.obs["scrublet_score"] = scrublet_scores
    adata.obs["scrublet_call"] = scrublet_calls

    # SOLO
    solo_ok = False
    if args.use_solo:
        with Timer("SOLO", LOG):
            solo_scores, solo_calls, solo_ok = run_solo(adata)
        adata.obs["solo_score"] = solo_scores
        adata.obs["solo_call"] = solo_calls
    else:
        adata.obs["solo_score"] = 0.0
        adata.obs["solo_call"] = False
    adata.uns["solo_ran"] = bool(solo_ok)

    # Consensus = Scrublet only (SOLO never gates removal; see doublet_consensus).
    adata.obs["consensus_doublet"] = doublet_consensus(
        adata.obs["scrublet_call"].values,
        solo_call=adata.obs["solo_call"].values,
        use_solo=args.use_solo,
        solo_ok=solo_ok,
    )
    consensus_mode = "scrublet_only"

    n_consensus = int(adata.obs["consensus_doublet"].sum())
    LOG.info(f"  Consensus doublets: {n_consensus:,} / {n_in:,} ({100.0*n_consensus/n_in:.1f}%)")

    # Figures (non-essential diagnostics — a plotting edge case on a degenerate/
    # tiny sample must NEVER crash the stage and drop the sample's cells).
    with Timer("Doublet figures", LOG):
        _figs = [(fig_score_histogram, (adata, scrublet_threshold, results_dir))]
        if args.use_solo and solo_ok:
            _figs.append((fig_scrublet_solo_scatter, (adata, results_dir)))
            _figs.append((fig_agreement_matrix, (adata, results_dir)))
        _figs.append((fig_umap_overlay, (adata, results_dir)))
        for _fn, _fargs in _figs:
            try:
                _fn(*_fargs)
            except Exception as exc:
                LOG.warning(f"  figure {_fn.__name__} failed ({exc}); skipping")

    # Statistics
    scrublet_n = int(adata.obs["scrublet_call"].sum())
    solo_n = int(adata.obs["solo_call"].sum()) if args.use_solo else 0
    per_sample = pd.DataFrame(
        [{
            "n_cells": n_in,
            "scrublet_doublet_n": scrublet_n,
            "scrublet_doublet_pct": round(100.0 * scrublet_n / n_in, 2),
            "solo_doublet_n": solo_n,
            "solo_doublet_pct": round(100.0 * solo_n / n_in, 2),
            "consensus_doublet_n": n_consensus,
            "consensus_doublet_pct": round(100.0 * n_consensus / n_in, 2),
            "scrublet_threshold": scrublet_threshold,
        }],
        index=[args.sample_id],
    )
    # Per-sample NAMESPACED filenames (`<name>__<sample_id>`): stage 03 runs
    # per-sample and publishes into a SHARED stats/ dir; fixed names clobber.
    # The `__<sample_id>` suffix keeps the files of different samples apart.
    # (The doublet score-histogram figure is already namespaced upstream.)
    sid = args.sample_id
    save_stats(per_sample, results_dir, f"doublet_per_sample_summary__{sid}")
    fig_rate_barplot(per_sample, results_dir)

    per_cell = adata.obs[[
        "scrublet_score", "scrublet_call", "solo_score", "solo_call", "consensus_doublet"
    ]].copy()
    save_stats(per_cell, results_dir, f"doublet_per_cell__{sid}", compressed=True)

    if args.use_solo:
        kappa = cohen_kappa(
            adata.obs["scrublet_call"].astype(str),
            adata.obs["solo_call"].astype(str)
        )
        agree_stats = pd.DataFrame(
            [{"metric": "cohen_kappa", "value": round(kappa, 4)}]
        ).set_index("metric")
        save_stats(agree_stats, results_dir, f"doublet_agreement_stats__{sid}")

    agg = pd.DataFrame([
        {"metric": "cells_in", "value": n_in},
        {"metric": "consensus_doublets_removed", "value": n_consensus},
        {"metric": "cells_after", "value": n_in - n_consensus},
        {"metric": "pct_doublets", "value": round(100.0 * n_consensus / n_in, 2)},
    ]).set_index("metric")
    save_stats(agg, results_dir, f"doublet_aggregate_summary__{sid}")

    save_json({
        "sample_id": args.sample_id,
        "scrublet_threshold": float(scrublet_threshold),
        "n_consensus_doublets": n_consensus,
        "consensus_mode": consensus_mode,   # 'scrublet_only' (SOLO never gates)
        "use_solo": args.use_solo,
        "solo_ran": bool(solo_ok),          # actual outcome, not just the request
        "scrublet_n": scrublet_n,
        "solo_n": solo_n,
        "software": get_software_versions(),
    }, results_dir, f"doublet_run_info__{sid}")

    # Pre-doublet checkpoint (tag-don't-destroy). Persist ALL cells with
    # is_doublet + per-method scores tagged and raw counts intact, BEFORE
    # removing any cell.
    pre_doublet_ckpt = write_pre_doublet_checkpoint(adata, args.output)
    LOG.info(f"  Saved pre-doublet checkpoint (all cells, tagged): {pre_doublet_ckpt}")

    # Remove doublets and save
    adata_clean = adata[~adata.obs["consensus_doublet"]].copy()
    LOG.info(f"  After removal: {adata_clean.n_obs:,} cells")
    save_h5ad(adata_clean, args.output, LOG)
    LOG.info("=== Step 03 complete ===")


if __name__ == "__main__":
    main()
