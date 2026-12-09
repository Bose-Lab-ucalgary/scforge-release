"""
Step 01: Load Cell Ranger outputs and perform adaptive per-sample QC.

Adaptive strategy:
  - MAD-based per-sample outlier detection (nmads=5 by default)
  - Hard guards: min_genes=200, min_counts=500, max_mito=20%
  - All filtering decisions stored in adata.obs for full audit trail

Outputs
-------
  data/   <sample_id>_qc.h5ad
  figures/ qc_violin_per_sample.pdf/png
           qc_scatter_counts_vs_genes.pdf/png
           qc_scatter_counts_vs_mito.pdf/png
           qc_sample_heatmap.pdf/png  (only when processing standalone)
           qc_cells_filtered_barplot.pdf/png
           qc_filtering_reason_pie.pdf/png
           qc_threshold_distribution.pdf/png
           qc_before_after_summary.pdf/png
  stats/  qc_per_sample_summary.csv
          qc_aggregate_summary.csv
          qc_outlier_flags.csv (per cell)
          qc_sample_quality_ranking.csv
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

# Allow running as a script from any location
from scforge.config import (
    HB_GENES,
    MALAT1,
    MT_PREFIX,
    QC_MAX_MITO,
    QC_MIN_COUNTS,
    QC_MIN_GENES,
    QC_NMADS,
    QC_MAX_RIBO,
    RIBO_PREFIXES,
    FIG_FULL_WIDTH_IN,
    FIG_1P5_COL_IN,
    FIG_SINGLE_COL_IN,
)
from scforge.figure_utils import (
    DIVERGING_CMAP,
    OKABE_ITO,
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
    mad,
    summarize_column,
)


LOG = get_logger("01_load_and_qc")


# ============================================================================
# QC METRIC COMPUTATION
# ============================================================================

def compute_qc_metrics(adata: ad.AnnData) -> ad.AnnData:
    """Tag gene sets and compute all QC metrics."""
    # Mitochondrial genes
    adata.var["mt"] = adata.var_names.str.startswith(MT_PREFIX)

    # Ribosomal genes
    adata.var["ribo"] = adata.var_names.str.startswith(RIBO_PREFIXES)

    # Hemoglobin genes (exact match)
    adata.var["hb"] = adata.var_names.isin(HB_GENES)

    # MALAT1 (nuclear RNA contaminant)
    adata.var["malat1"] = adata.var_names.isin(MALAT1)

    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt", "ribo", "hb"],
        percent_top=None,
        log1p=False,
        inplace=True,
    )

    LOG.info(
        f"QC metrics computed: "
        f"median n_genes={adata.obs['n_genes_by_counts'].median():.0f}, "
        f"median total_counts={adata.obs['total_counts'].median():.0f}, "
        f"median pct_mt={adata.obs['pct_counts_mt'].median():.1f}%"
    )
    return adata


# ============================================================================
# ADAPTIVE MAD-BASED QC
# ============================================================================

def adaptive_qc_filter(
    adata: ad.AnnData,
    sample_key: str = "sample_id",
    nmads: int = QC_NMADS,
    min_genes: int = QC_MIN_GENES,
    min_counts: int = QC_MIN_COUNTS,
    max_mito: float = QC_MAX_MITO,
) -> pd.DataFrame:
    """
    Compute per-cell outlier flags using MAD-based per-sample thresholds
    plus hard-floor/ceiling guards.

    Returns a DataFrame with one row per cell and boolean flag columns.
    """
    flags = pd.DataFrame(index=adata.obs_names)
    flags["pass_mito_mad"] = True
    flags["pass_counts_mad"] = True
    # Directional split of the bilateral counts-MAD test: a low-side MAD failure
    # is labelled low_counts and a high-side one high_counts (see
    # get_removal_reason). pass_counts_mad == pass_counts_mad_low & _high.
    flags["pass_counts_mad_low"] = True
    flags["pass_counts_mad_high"] = True
    flags["pass_genes_mad"] = True
    flags["pass_min_genes"] = adata.obs["n_genes_by_counts"] >= min_genes
    flags["pass_min_counts"] = adata.obs["total_counts"] >= min_counts
    flags["pass_max_mito"] = adata.obs["pct_counts_mt"] <= max_mito

    # Store computed thresholds for reporting
    threshold_records = []

    if sample_key in adata.obs.columns:
        samples = adata.obs[sample_key].unique()
    else:
        samples = ["all"]
        sample_key = None  # type: ignore[assignment]

    for sample in samples:
        if sample_key is not None:
            mask = adata.obs[sample_key] == sample
        else:
            mask = pd.Series(True, index=adata.obs_names)
        sub_obs = adata.obs.loc[mask]

        thresholds: dict[str, float] = {"sample": sample}

        # Mitochondrial -- upper outlier only
        mito = sub_obs["pct_counts_mt"]
        mito_mad = mad(mito)
        mito_upper = mito.median() + nmads * mito_mad
        thresholds["mito_median"] = mito.median()
        thresholds["mito_mad"] = mito_mad
        thresholds["mito_upper"] = mito_upper
        flags.loc[mask, "pass_mito_mad"] = mito.values <= mito_upper

        # Total counts -- bilateral outlier.
        # MAD bounds are computed on the LOG1P scale because total_counts is
        # heavily right-skewed; linear-scale MAD over-clips the legitimate
        # high-RNA tail (tumour/plasma cells) and under-clips the low tail.
        # The cell-level test stays on the log scale; thresholds are reported
        # back-transformed (expm1) so figures/CSVs stay in count units.
        counts = sub_obs["total_counts"]
        log_counts = np.log1p(counts.values)
        log_counts_median = np.median(log_counts)
        log_counts_mad = mad(log_counts)
        log_counts_lower = log_counts_median - nmads * log_counts_mad
        log_counts_upper = log_counts_median + nmads * log_counts_mad
        thresholds["counts_median"] = float(np.expm1(log_counts_median))
        thresholds["counts_mad"] = log_counts_mad  # in log1p units
        thresholds["counts_lower"] = float(np.expm1(log_counts_lower))
        thresholds["counts_upper"] = float(np.expm1(log_counts_upper))
        counts_low_ok = log_counts >= log_counts_lower
        counts_high_ok = log_counts <= log_counts_upper
        flags.loc[mask, "pass_counts_mad_low"] = counts_low_ok
        flags.loc[mask, "pass_counts_mad_high"] = counts_high_ok
        flags.loc[mask, "pass_counts_mad"] = counts_low_ok & counts_high_ok

        # n_genes -- lower outlier only. Same log1p rationale as total_counts.
        genes = sub_obs["n_genes_by_counts"]
        log_genes = np.log1p(genes.values)
        log_genes_median = np.median(log_genes)
        log_genes_mad = mad(log_genes)
        log_genes_lower = log_genes_median - nmads * log_genes_mad
        thresholds["genes_median"] = float(np.expm1(log_genes_median))
        thresholds["genes_mad"] = log_genes_mad  # in log1p units
        thresholds["genes_lower"] = float(np.expm1(log_genes_lower))
        flags.loc[mask, "pass_genes_mad"] = log_genes >= log_genes_lower

        threshold_records.append(thresholds)

    # Combine all criteria
    flags["pass_all"] = (
        flags["pass_mito_mad"]
        & flags["pass_counts_mad"]
        & flags["pass_genes_mad"]
        & flags["pass_min_genes"]
        & flags["pass_min_counts"]
        & flags["pass_max_mito"]
    )

    # Reason for removal (first failing criterion)
    def get_removal_reason(row: pd.Series) -> str:
        if row["pass_all"]:
            return "kept"
        reasons = []
        if not row["pass_max_mito"] or not row["pass_mito_mad"]:
            reasons.append("high_mito")
        if not row["pass_min_genes"] or not row["pass_genes_mad"]:
            reasons.append("low_genes")
        # Low counts: hard min_counts floor OR the low side of the counts MAD.
        if not row["pass_min_counts"] or not row.get("pass_counts_mad_low", True):
            reasons.append("low_counts")
        # High counts: only the high side of the counts MAD.
        if not row.get("pass_counts_mad_high", True):
            reasons.append("high_counts")
        return ",".join(reasons) if reasons else "other"

    flags["removal_reason"] = flags.apply(get_removal_reason, axis=1)

    # Single primary reason that PARTITIONS cells_removed (see
    # assign_primary_removal_reason); derived from the SAME boolean flags, not
    # by re-parsing the comma-joined removal_reason string.
    flags = assign_primary_removal_reason(flags)

    # Attach QC values for convenience
    for col in ["n_genes_by_counts", "total_counts", "pct_counts_mt",
                "pct_counts_ribo", "pct_counts_hb"]:
        if col in adata.obs.columns:
            flags[col] = adata.obs[col].values

    thresholds_df = pd.DataFrame(threshold_records).set_index("sample")
    return flags, thresholds_df


# ============================================================================
# REMOVAL-REASON PARTITION (buckets must sum to cells_removed exactly)
# ============================================================================

# Priority order for collapsing a multi-reason removal into ONE primary reason.
# A cell failing several criteria is attributed to the first match here. This
# makes the per-reason buckets a true partition of cells_removed. The full
# comma-joined ``removal_reason`` is retained for audit (richer signal).
PRIMARY_REASON_PRIORITY = ["high_mito", "low_genes", "low_counts", "high_counts"]


def assign_primary_removal_reason(flags: pd.DataFrame) -> pd.DataFrame:
    """Add a ``primary_removal_reason`` column that PARTITIONS removed cells.

    Each removed cell is assigned exactly one reason via PRIMARY_REASON_PRIORITY,
    derived directly from the boolean flags (NOT by re-parsing the comma string).
    Kept cells get "kept". Returns the same DataFrame (mutated and returned).
    """
    fail_high_mito = (~flags["pass_max_mito"]) | (~flags["pass_mito_mad"])
    fail_low_genes = (~flags["pass_min_genes"]) | (~flags["pass_genes_mad"])
    # low_counts = hard floor OR low side of the counts MAD.
    fail_low_counts = (~flags["pass_min_counts"]) | (
        ~flags.get("pass_counts_mad_low", pd.Series(True, index=flags.index))
    )
    # high_counts = high side of the counts MAD only.
    fail_high_counts = ~flags.get(
        "pass_counts_mad_high", pd.Series(True, index=flags.index)
    )

    reason_masks = {
        "high_mito": fail_high_mito,
        "low_genes": fail_low_genes,
        "low_counts": fail_low_counts,
        "high_counts": fail_high_counts,
    }

    primary = pd.Series("kept", index=flags.index, dtype=object)
    removed = ~flags["pass_all"]
    # Assign in reverse priority so earlier-priority reasons overwrite later.
    for reason in reversed(PRIMARY_REASON_PRIORITY):
        sel = removed & reason_masks[reason]
        primary.loc[sel] = reason
    # Safety net: a removed cell not matched by any standard reason (only
    # reachable on an externally-built flags frame) keeps an "other"
    # bucket instead of silently staying "kept" and breaking kept+Σ==total.
    primary.loc[removed & (primary == "kept")] = "other"
    flags["primary_removal_reason"] = primary
    return flags


def build_aggregate_summary(
    n_cells_raw: int,
    n_kept: int,
    flags: pd.DataFrame,
) -> pd.DataFrame:
    """Build the long-format aggregate QC summary.

    The per-reason buckets are computed from ``primary_removal_reason`` via
    value_counts so sum(removed_*) == cells_removed EXACTLY. Also emits
    ``cells_removed_multi_reason`` (cells with >1 distinct failing criterion).
    Returns a DataFrame with columns [metric, value].
    """
    if "primary_removal_reason" not in flags.columns:
        flags = assign_primary_removal_reason(flags)

    n_removed = int(n_cells_raw) - int(n_kept)
    bucket_counts = flags["primary_removal_reason"].value_counts()

    # Count cells with more than one distinct failing criterion (audit signal).
    def _n_reasons(rr: str) -> int:
        if not isinstance(rr, str) or rr in ("kept", "other", ""):
            return 0
        return len([p for p in rr.split(",") if p])

    multi_reason = int(
        flags.loc[~flags["pass_all"], "removal_reason"].map(_n_reasons).gt(1).sum()
    )

    records = [
        {"metric": "cells_before_qc", "value": int(n_cells_raw)},
        {"metric": "cells_after_qc", "value": int(n_kept)},
        {"metric": "cells_removed", "value": int(n_removed)},
        {
            "metric": "pct_removed",
            "value": round(100.0 * n_removed / max(int(n_cells_raw), 1), 2),
        },
        *[
            {"metric": f"removed_{r}", "value": int(bucket_counts.get(r, 0))}
            for r in PRIMARY_REASON_PRIORITY
        ],
        {"metric": "cells_removed_multi_reason", "value": multi_reason},
    ]
    return pd.DataFrame(records)


# ============================================================================
# FIGURES
# ============================================================================

def fig_violin_qc(
    adata: ad.AnnData,
    sample_key: str,
    thresholds_df: pd.DataFrame,
    results_dir: Path,
) -> None:
    """Violin plot of QC metrics per sample with adaptive threshold lines."""
    set_journal_style()
    metrics = [
        ("n_genes_by_counts", "Genes per cell"),
        ("total_counts", "UMI counts"),
        ("pct_counts_mt", "Mitochondrial %"),
        ("pct_counts_ribo", "Ribosomal %"),
        ("pct_counts_hb", "Hemoglobin %"),
    ]
    n_metrics = len(metrics)
    samples = adata.obs[sample_key].cat.categories if hasattr(
        adata.obs[sample_key], "cat") else adata.obs[sample_key].unique()
    n_samples = len(samples)

    fig, axes = plt.subplots(
        n_metrics, 1,
        figsize=(max(FIG_FULL_WIDTH_IN, n_samples * 0.15), n_metrics * 2.0),
        sharex=True,
    )
    fig.suptitle("QC metrics per sample (pre-filtering)", fontsize=9, y=1.01)

    for ax, (metric, label) in zip(axes, metrics):
        plot_data = [
            adata.obs.loc[adata.obs[sample_key] == s, metric].values
            for s in samples
        ]
        parts = ax.violinplot(
            plot_data,
            positions=range(n_samples),
            showmedians=True,
            showextrema=False,
            widths=0.7,
        )
        for pc in parts["bodies"]:
            pc.set_facecolor("#4E79A7")
            pc.set_alpha(0.5)
        parts["cmedians"].set_color("#E15759")
        parts["cmedians"].set_linewidth(1.0)

        # Adaptive threshold lines
        if metric == "pct_counts_mt" and "mito_upper" in thresholds_df.columns:
            for i, s in enumerate(samples):
                if s in thresholds_df.index:
                    ax.scatter(
                        i, thresholds_df.loc[s, "mito_upper"],
                        marker="_", s=80, color="#D55E00", zorder=5, linewidths=1.5
                    )
        elif metric == "n_genes_by_counts" and "genes_lower" in thresholds_df.columns:
            for i, s in enumerate(samples):
                if s in thresholds_df.index:
                    ax.scatter(
                        i, thresholds_df.loc[s, "genes_lower"],
                        marker="_", s=80, color="#D55E00", zorder=5, linewidths=1.5
                    )

        ax.set_ylabel(label, fontsize=6)
        despine(ax)

    axes[-1].set_xticks(range(n_samples))
    axes[-1].set_xticklabels(samples, rotation=90, fontsize=4)
    axes[-1].set_xlabel("Sample", fontsize=7)

    save_fig(fig, results_dir, "qc_violin_per_sample")


def fig_scatter_counts_genes(
    adata: ad.AnnData,
    flags: pd.DataFrame,
    results_dir: Path,
) -> None:
    """Scatter: total_counts vs n_genes colored by pct_mt."""
    set_journal_style()
    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN))
    pct_mt = adata.obs["pct_counts_mt"].values
    sc_plot = ax.scatter(
        adata.obs["total_counts"],
        adata.obs["n_genes_by_counts"],
        c=pct_mt,
        cmap=SEQUENTIAL_CMAP,
        s=0.3,
        alpha=0.4,
        rasterized=True,
        vmin=0, vmax=min(pct_mt.max(), 30),
    )
    cbar = plt.colorbar(sc_plot, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("Mitochondrial %", fontsize=6)
    cbar.ax.tick_params(labelsize=5)
    ax.set_xlabel("Total UMI counts")
    ax.set_ylabel("Genes detected")
    n_fail = (~flags["pass_all"]).sum()
    ax.set_title(f"All cells (red = filtered, n_removed={n_fail:,})", fontsize=7)
    # Overlay filtered cells as red dots
    removed = ~flags["pass_all"]
    ax.scatter(
        adata.obs.loc[removed, "total_counts"],
        adata.obs.loc[removed, "n_genes_by_counts"],
        s=0.5, color="#E15759", alpha=0.3, rasterized=True, label="Filtered",
    )
    despine(ax)

    data_out = adata.obs[["total_counts", "n_genes_by_counts", "pct_counts_mt"]].copy()
    data_out["filtered"] = (~flags["pass_all"]).values
    save_fig(fig, results_dir, "qc_scatter_counts_vs_genes", data=data_out)


def fig_scatter_counts_mito(
    adata: ad.AnnData,
    flags: pd.DataFrame,
    results_dir: Path,
) -> None:
    """Scatter: total_counts vs pct_mito colored by pass/fail."""
    set_journal_style()
    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN))
    passed = flags["pass_all"]
    ax.scatter(
        adata.obs.loc[passed, "total_counts"],
        adata.obs.loc[passed, "pct_counts_mt"],
        s=0.3, alpha=0.3, color="#4E79A7", rasterized=True, label="Kept",
    )
    ax.scatter(
        adata.obs.loc[~passed, "total_counts"],
        adata.obs.loc[~passed, "pct_counts_mt"],
        s=0.4, alpha=0.4, color="#E15759", rasterized=True, label="Filtered",
    )
    ax.axhline(QC_MAX_MITO, color="#D55E00", lw=0.75, ls="--", label=f"Max mito ({QC_MAX_MITO}%)")
    ax.set_xlabel("Total UMI counts")
    ax.set_ylabel("Mitochondrial %")
    ax.legend(markerscale=4, frameon=False, fontsize=5)
    despine(ax)

    data_out = adata.obs[["total_counts", "pct_counts_mt"]].copy()
    data_out["pass_all"] = passed.values
    save_fig(fig, results_dir, "qc_scatter_counts_vs_mito", data=data_out)


def fig_cells_filtered_barplot(
    flags: pd.DataFrame,
    adata: ad.AnnData,
    sample_key: str,
    results_dir: Path,
) -> None:
    """Stacked bar: cells kept vs removed by criterion per sample."""
    set_journal_style()
    samples = adata.obs[sample_key].unique()

    # Bucket by the canonical PARTITION (primary_removal_reason) so the stacked
    # bars sum exactly to total per sample and match the stats CSV (independent masks would double-count, e.g. a low-counts-MAD cell
    # in both low_counts and high_counts).
    if "primary_removal_reason" not in flags.columns:
        flags = assign_primary_removal_reason(flags.copy())  # don't mutate caller's df

    records = []
    for s in samples:
        s_mask = adata.obs[sample_key] == s
        reason = flags.loc[s_mask, "primary_removal_reason"]
        vc = reason.value_counts()
        records.append(
            {
                "sample": s,
                "kept": int(vc.get("kept", 0)),
                "high_mito": int(vc.get("high_mito", 0)),
                "low_genes": int(vc.get("low_genes", 0)),
                "low_counts": int(vc.get("low_counts", 0)),
                "high_counts": int(vc.get("high_counts", 0)),
                "other": int(vc.get("other", 0)),
                "total": int(len(reason)),
            }
        )
    df = pd.DataFrame(records).set_index("sample")

    palette = {
        "kept": "#59A14F",
        "high_mito": "#E15759",
        "low_genes": "#F28E2B",
        "low_counts": "#EDC948",
        "high_counts": "#4E79A7",
        "other": "#7F7F7F",
    }
    plot_cols = ["kept", "high_mito", "low_genes", "low_counts", "high_counts", "other"]
    plot_df = df[plot_cols]

    n = len(samples)
    fig, ax = plt.subplots(figsize=(max(FIG_FULL_WIDTH_IN, n * 0.12), 2.5))
    bottom = np.zeros(n)
    for col in plot_cols:
        color = palette[col]
        ax.bar(range(n), plot_df[col].values, bottom=bottom,
               color=color, label=col.replace("_", " ").title(), width=0.85, edgecolor="none")
        bottom += plot_df[col].fillna(0).values

    ax.set_xticks(range(n))
    ax.set_xticklabels(plot_df.index, rotation=90, fontsize=4)
    ax.set_xlabel("Sample")
    ax.set_ylabel("Number of cells")
    ax.legend(frameon=False, fontsize=5, bbox_to_anchor=(1.01, 1), loc="upper left")
    despine(ax)

    save_fig(fig, results_dir, "qc_cells_filtered_barplot", data=df)


def fig_filtering_reason_pie(flags: pd.DataFrame, results_dir: Path) -> None:
    """Pie chart: aggregate proportion removed by each criterion."""
    set_journal_style()
    removed = flags[~flags["pass_all"]]
    # Use the partitioning primary reason so the wedges sum to n_removed.
    if "primary_removal_reason" in removed.columns:
        reasons = removed["primary_removal_reason"].value_counts()
    else:
        reasons = removed["removal_reason"].str.split(",").str[0].value_counts()
    kept_n = flags["pass_all"].sum()
    full_counts = pd.concat(
        [reasons, pd.Series({"kept": kept_n})]
    )

    colors = ["#59A14F", "#E15759", "#F28E2B", "#EDC948", "#4E79A7", "#7F7F7F"]
    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN))
    wedges, texts, autotexts = ax.pie(
        full_counts.values,
        labels=full_counts.index,
        autopct="%1.1f%%",
        colors=colors[: len(full_counts)],
        startangle=90,
        pctdistance=0.75,
    )
    for t in texts:
        t.set_fontsize(5)
    for at in autotexts:
        at.set_fontsize(5)
    ax.set_title("Cell filtering summary", fontsize=7)

    save_fig(fig, results_dir, "qc_filtering_reason_pie",
             data=pd.DataFrame({"count": full_counts}))


def fig_threshold_distribution(
    thresholds_df: pd.DataFrame,
    results_dir: Path,
) -> None:
    """Histograms of adaptive thresholds across samples."""
    set_journal_style()
    plot_items = [
        ("mito_upper", "Adaptive mito upper threshold (%)"),
        ("genes_lower", "Adaptive genes lower threshold"),
        ("counts_lower", "Adaptive counts lower threshold"),
        ("counts_upper", "Adaptive counts upper threshold"),
    ]
    available = [item for item in plot_items if item[0] in thresholds_df.columns]
    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(FIG_FULL_WIDTH_IN, 2.0))
    if n == 1:
        axes = [axes]
    for ax, (col, label) in zip(axes, available):
        vals = thresholds_df[col].dropna()
        ax.hist(vals, bins=min(30, len(vals)), color="#4E79A7", edgecolor="none", alpha=0.8)
        ax.axvline(vals.median(), color="#E15759", lw=1.0, ls="--", label=f"Median={vals.median():.1f}")
        ax.set_xlabel(label, fontsize=6)
        ax.set_ylabel("# samples" if ax == axes[0] else "")
        ax.legend(fontsize=5, frameon=False)
        despine(ax)

    fig.suptitle("Distribution of adaptive QC thresholds across samples", fontsize=8)
    save_fig(fig, results_dir, "qc_threshold_distribution", data=thresholds_df)


def fig_before_after_summary(
    per_sample_summary: pd.DataFrame,
    results_dir: Path,
) -> None:
    """Paired bar: cells before and after filtering per sample."""
    set_journal_style()
    df = per_sample_summary
    n = len(df)
    fig, ax = plt.subplots(figsize=(max(FIG_FULL_WIDTH_IN, n * 0.12), 2.5))

    x = np.arange(n)
    width = 0.38
    ax.bar(x - width / 2, df["n_cells_before"], width=width, color="#4E79A7",
           label="Before QC", edgecolor="none")
    ax.bar(x + width / 2, df["n_cells_after"], width=width, color="#59A14F",
           label="After QC", edgecolor="none")

    ax.set_xticks(x)
    ax.set_xticklabels(df.index, rotation=90, fontsize=4)
    ax.set_ylabel("Number of cells")
    ax.set_xlabel("Sample")
    ax.legend(frameon=False, fontsize=6)
    despine(ax)

    save_fig(fig, results_dir, "qc_before_after_summary", data=df)


def fig_sample_qc_heatmap(
    per_sample_summary: pd.DataFrame,
    results_dir: Path,
) -> None:
    """Heatmap of per-sample median QC metrics with hierarchical clustering."""
    import seaborn as sns
    set_journal_style()

    metric_cols = [c for c in per_sample_summary.columns
                   if any(m in c for m in ["median_n_genes", "median_total", "median_pct_mt",
                                            "median_pct_ribo", "median_pct_hb", "pct_removed"])]
    if not metric_cols:
        return

    hm_data = per_sample_summary[metric_cols].fillna(0)
    # Z-score across samples
    hm_norm = (hm_data - hm_data.mean()) / (hm_data.std() + 1e-9)

    n_samples = len(hm_norm)
    fig_h = max(4.0, n_samples * 0.12)
    fig = plt.figure(figsize=(FIG_1P5_COL_IN, fig_h))
    ax = fig.add_subplot(111)
    sns.heatmap(
        hm_norm,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        vmin=-3, vmax=3,
        yticklabels=True,
        xticklabels=[c.replace("median_", "").replace("_", " ") for c in metric_cols],
        linewidths=0.1,
        linecolor="white",
        cbar_kws={"label": "Z-score", "shrink": 0.4},
    )
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=4)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=6)
    ax.set_title("Per-sample QC metrics (Z-scored)", fontsize=7)

    save_fig(fig, results_dir, "qc_sample_heatmap", data=hm_data)


# ============================================================================
# STATISTICS
# ============================================================================

def compute_per_sample_summary(
    adata_before: ad.AnnData,
    adata_after: ad.AnnData,
    flags: pd.DataFrame,
    thresholds_df: pd.DataFrame,
    sample_key: str,
) -> pd.DataFrame:
    """Compute comprehensive per-sample QC summary."""
    metrics = ["n_genes_by_counts", "total_counts", "pct_counts_mt",
               "pct_counts_ribo", "pct_counts_hb"]
    records = []
    for sample in adata_before.obs[sample_key].unique():
        s_before = adata_before[adata_before.obs[sample_key] == sample]
        s_after = adata_after[adata_after.obs[sample_key] == sample] if adata_after is not None else None
        n_before = s_before.n_obs
        n_after = s_after.n_obs if s_after is not None else (flags.loc[adata_before.obs[sample_key] == sample, "pass_all"].sum())
        row: dict = {
            "n_cells_before": n_before,
            "n_cells_after": n_after,
            "n_cells_removed": n_before - n_after,
            "pct_removed": 100.0 * (n_before - n_after) / max(n_before, 1),
        }
        for m in metrics:
            if m in s_before.obs.columns:
                row[f"median_{m}"] = s_before.obs[m].median()
                row[f"mean_{m}"] = s_before.obs[m].mean()
                row[f"sd_{m}"] = s_before.obs[m].std()
        # Add thresholds
        if sample in thresholds_df.index:
            for col in thresholds_df.columns:
                row[f"threshold_{col}"] = thresholds_df.loc[sample, col]
        records.append({"sample_id": sample, **row})

    return pd.DataFrame(records).set_index("sample_id")


# ============================================================================
# PRE-QC CHECKPOINT (tag-don't-destroy)
# ============================================================================

def write_pre_qc_checkpoint(
    adata: ad.AnnData,
    output_path: str | Path,
) -> Path:
    """
    Persist a "before" checkpoint of the FULL pre-filter AnnData
    (tag-don't-destroy).

    Writes ``<output_stem>.pre_qc.h5ad`` containing every cell (nothing
    removed), with the per-cell QC flags and ``removal_reason`` already tagged
    in ``.obs``. This makes the QC decision auditable -- including the
    pathological 0-cell-drop case where no filtered output is written at all.
    Nothing in the input AnnData is mutated.

    Returns the checkpoint path.
    """
    output_path = Path(output_path)
    # `.with_suffix("")` strips only ".h5ad"; build "<stem>.pre_qc.h5ad".
    ckpt_path = output_path.with_name(output_path.stem + ".pre_qc.h5ad")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Copy so writing the checkpoint never touches the live object / raw counts.
    adata.copy().write_h5ad(ckpt_path, compression="gzip")
    return ckpt_path


# Reason string for the 0-cell adaptive-QC drop path.
ZERO_CELL_DROP_REASON = "zero_cells_post_adaptive_qc"


def write_drop_record(
    results_dir: str | Path,
    sample_id: str,
    n_cells_raw: int,
    qc_params: dict,
) -> None:
    """Write a machine-readable record for a sample dropped at the 0-cell path.

    Emits two stats artifacts BEFORE the early return so a stats-only consumer
    can tell a clean drop from a crash (a crashed sample has neither):

      * ``qc_run_info__<sid>.json`` -- same provenance schema as the normal
        path PLUS ``dropped: True``, ``drop_reason``, ``n_cells_kept: 0``.
      * ``qc_aggregate_summary__<sid>.csv`` -- a long sentinel with
        ``cells_after_qc == 0`` so the cohort consolidator rolls the dropped
        sample in (and attrition code can treat n_after==0 as DROPPED).
    """
    save_json(
        {
            "sample_id": sample_id,
            "dropped": True,
            "drop_reason": ZERO_CELL_DROP_REASON,
            "n_cells_raw": int(n_cells_raw),
            "n_cells_kept": 0,
            "qc_params": qc_params,
            "software": get_software_versions(),
        },
        results_dir,
        f"qc_run_info__{sample_id}",
    )

    drop_agg = pd.DataFrame(
        [
            {"metric": "cells_before_qc", "value": int(n_cells_raw)},
            {"metric": "cells_after_qc", "value": 0},
            {"metric": "cells_removed", "value": int(n_cells_raw)},
            {"metric": "pct_removed", "value": 100.0},
            {"metric": "dropped", "value": 1},
        ]
    ).set_index("metric")
    save_stats(drop_agg, results_dir, f"qc_aggregate_summary__{sample_id}")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Load Cell Ranger and perform QC")
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--cellranger-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--nmads", type=int, default=QC_NMADS)
    parser.add_argument("--min-genes", type=int, default=QC_MIN_GENES)
    parser.add_argument("--min-counts", type=int, default=QC_MIN_COUNTS)
    parser.add_argument("--max-mito", type=float, default=QC_MAX_MITO)
    parser.add_argument("--results-dir", default=".")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    ensure_dirs(results_dir / "figures", results_dir / "stats", results_dir / "data")

    LOG.info(f"=== Processing sample: {args.sample_id} ===")

    # ------------------------------------------------------------------
    # 1. Load Cell Ranger filtered matrix
    # ------------------------------------------------------------------
    with Timer("Load Cell Ranger matrix", LOG):
        adata = load_cellranger_matrix(args.cellranger_dir, use_filtered=True, logger=LOG)
        adata.obs["sample_id"] = args.sample_id
        adata.obs["sample_id"] = adata.obs["sample_id"].astype("category")
        n_cells_raw = adata.n_obs

    # ------------------------------------------------------------------
    # 2. Compute QC metrics
    # ------------------------------------------------------------------
    with Timer("Compute QC metrics", LOG):
        adata = compute_qc_metrics(adata)

    # ------------------------------------------------------------------
    # 3. Adaptive QC filtering
    # ------------------------------------------------------------------
    with Timer("Adaptive QC filtering", LOG):
        flags, thresholds_df = adaptive_qc_filter(
            adata,
            sample_key="sample_id",
            nmads=args.nmads,
            min_genes=args.min_genes,
            min_counts=args.min_counts,
            max_mito=args.max_mito,
        )

    # Attach flags to adata.obs
    for col in flags.columns:
        adata.obs[col] = flags[col].values

    # ------------------------------------------------------------------
    # 3b. Pre-QC checkpoint (tag-don't-destroy). Persist the FULL
    # pre-filter object with flags + removal_reason tagged, nothing removed.
    # Written BEFORE the 0-cell-drop bail-out so even dropped samples are
    # auditable.
    # ------------------------------------------------------------------
    pre_qc_ckpt = write_pre_qc_checkpoint(adata, args.output)
    LOG.info(f"Saved pre-QC checkpoint (all cells, tagged): {pre_qc_ckpt}")

    n_kept = flags["pass_all"].sum()
    n_removed = n_cells_raw - n_kept
    LOG.info(
        f"  Kept {n_kept:,} / {n_cells_raw:,} cells "
        f"({100.0 * n_kept / n_cells_raw:.1f}%); "
        f"removed {n_removed:,} ({100.0 * n_removed / n_cells_raw:.1f}%)"
    )

    # ------------------------------------------------------------------
    # 4. Figures (pre-filter on full adata)
    # ------------------------------------------------------------------
    with Timer("Generate QC figures", LOG):
        fig_violin_qc(adata, "sample_id", thresholds_df, results_dir)
        fig_scatter_counts_genes(adata, flags, results_dir)
        fig_scatter_counts_mito(adata, flags, results_dir)
        fig_cells_filtered_barplot(flags, adata, "sample_id", results_dir)
        fig_filtering_reason_pie(flags, results_dir)
        fig_threshold_distribution(thresholds_df, results_dir)

    # ------------------------------------------------------------------
    # 4b. DROP a sample that lost ALL cells to adaptive QC.
    # ------------------------------------------------------------------
    # A sample can lose every cell. A 0-cell h5ad cannot be processed by the next
    # step, so the sample is dropped here: log loudly, do NOT write the output
    # h5ad (exit 0). With `optional: true` on the Nextflow channel the sample
    # leaves the pipeline. The script exits BEFORE the post-filter summary/figures,
    # which are meaningless on an empty object. The pre-filter QC figures above
    # are still saved.
    if n_kept == 0:
        LOG.warning(
            "\n" + "=" * 70 + "\n"
            f"  SAMPLE DROPPED: {args.sample_id} retained 0 / {n_cells_raw:,} "
            f"cells after adaptive QC.\n"
            f"  No output h5ad will be written; this sample is excluded from the "
            f"cohort.\n"
            + "=" * 70
        )
        # Emit a machine-readable drop record BEFORE returning so a stats-only
        # consumer can distinguish this clean drop from a crash.
        write_drop_record(
            results_dir=results_dir,
            sample_id=args.sample_id,
            n_cells_raw=n_cells_raw,
            qc_params={
                "nmads": args.nmads,
                "min_genes": args.min_genes,
                "min_counts": args.min_counts,
                "max_mito": args.max_mito,
            },
        )
        LOG.info("=== Step 01 complete (sample dropped: 0 cells post-QC) ===")
        return

    # ------------------------------------------------------------------
    # 5. Filter and save stats
    # ------------------------------------------------------------------
    adata_filtered = adata[flags["pass_all"]].copy()

    per_sample_summary = compute_per_sample_summary(
        adata_before=adata,
        adata_after=adata_filtered,
        flags=flags,
        thresholds_df=thresholds_df,
        sample_key="sample_id",
    )
    fig_before_after_summary(per_sample_summary, results_dir)
    fig_sample_qc_heatmap(per_sample_summary, results_dir)

    # Aggregate summary -- per-reason buckets PARTITION cells_removed (derived
    # from primary_removal_reason via value_counts), plus a multi-reason count.
    agg_summary = build_aggregate_summary(
        n_cells_raw=n_cells_raw, n_kept=int(n_kept), flags=flags
    )

    # Quality ranking score (composite: high genes, high counts, low mito)
    qc_rank = per_sample_summary.copy()
    if "median_n_genes_by_counts" in qc_rank.columns:
        qc_rank["quality_score"] = (
            qc_rank.get("median_n_genes_by_counts", pd.Series(0, index=qc_rank.index)).rank(pct=True) * 0.4
            + qc_rank.get("median_total_counts", pd.Series(0, index=qc_rank.index)).rank(pct=True) * 0.3
            + (1 - qc_rank.get("median_pct_counts_mt", pd.Series(0, index=qc_rank.index)).rank(pct=True)) * 0.2
            + (1 - qc_rank.get("pct_removed", pd.Series(0, index=qc_rank.index)).rank(pct=True)) * 0.1
        )
        qc_rank = qc_rank.sort_values("quality_score", ascending=False)

    # Save stats (per-sample NAMESPACED filenames: `<name>__<sample_id>`).
    # Stages 01/02/03 run as per-sample Nextflow processes and publish into a
    # SHARED stats/ dir; fixed filenames collide (last-writer-wins). The
    # `__<sample_id>` suffix keeps the files of different samples apart.
    sid = args.sample_id
    save_stats(per_sample_summary, results_dir, f"qc_per_sample_summary__{sid}")
    save_stats(agg_summary.set_index("metric"), results_dir, f"qc_aggregate_summary__{sid}")
    save_stats(flags, results_dir, f"qc_outlier_flags__{sid}", compressed=True)
    if "quality_score" in qc_rank.columns:
        save_stats(qc_rank[["quality_score", "pct_removed", "n_cells_before", "n_cells_after"]],
                   results_dir, f"qc_sample_quality_ranking__{sid}")

    # Software versions
    save_json(
        {
            "sample_id": args.sample_id,
            "n_cells_raw": n_cells_raw,
            "n_cells_kept": int(n_kept),
            "qc_params": {
                "nmads": args.nmads,
                "min_genes": args.min_genes,
                "min_counts": args.min_counts,
                "max_mito": args.max_mito,
            },
            "software": get_software_versions(),
        },
        results_dir,
        f"qc_run_info__{sid}",
    )

    # ------------------------------------------------------------------
    # 6. Save filtered h5ad
    # ------------------------------------------------------------------
    # (0-cell samples already returned in step 4b above and never reach here.)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata_filtered.write_h5ad(out_path, compression="gzip")
    LOG.info(f"Saved filtered AnnData: {out_path}")
    LOG.info("=== Step 01 complete ===")


if __name__ == "__main__":
    main()
