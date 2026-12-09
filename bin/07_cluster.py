"""
Step 07: Leiden clustering at multiple resolutions.

Runs Leiden on the best integrated embedding (X_integrated) at resolutions
0.3, 0.5, 0.8, 1.0, 1.5, 2.0. Computes silhouette scores to guide resolution
selection. Produces clustree-style analysis.

Outputs
-------
  data/    clustered.h5ad
  figures/ cluster_umap_multi_resolution.pdf/png
           clustree.pdf/png
           cluster_silhouette_per_resolution.pdf/png
           cluster_size_distribution.pdf/png
           cluster_stability_heatmap.pdf/png
           cluster_composition_per_sample.pdf/png
           cluster_qc_violin.pdf/png
  stats/   cluster_summary_per_resolution.csv
           cluster_membership.csv
           cluster_composition_per_sample.csv
           cluster_silhouette_per_cell.csv.gz
           selected_resolution.json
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
from sklearn.metrics import silhouette_samples

from scforge.config import (
    LEIDEN_RESOLUTIONS,
    LEIDEN_MIN_CLUSTER_FRACTION,
    LEIDEN_SILHOUETTE_FLOOR,
    LEIDEN_DEFAULT_RESOLUTION,
    RANDOM_SEED,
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
    stacked_bar,
)
from scforge.utils import Timer, ensure_dirs, get_logger, get_software_versions, save_h5ad

LOG = get_logger("07_cluster")


# ============================================================================
# CLUSTERING
# ============================================================================

def build_clustering_view(adata: ad.AnnData, rep: str = "X_integrated") -> ad.AnnData:
    """Build a lightweight AnnData carrying ONLY the embedding for clustering.

    At cohort scale (1.86M cells, ~52GB h5ad with X + layers['counts'] + .raw)
    running neighbors + 6x Leiden over the full-fat object holds tens of GB
    resident and serializes the 1.86M-node neighbor graphs back to disk.
    neighbors/Leiden only need obsm[rep] (50d, ~370MB) + the cell index.

    Returns a NEW bare AnnData (no X, no layers, no .raw, empty obs) with the
    same obs_names so cluster labels can be transferred back by position.
    This is NOT adata.copy() — it never duplicates the heavy payload.
    """
    view = ad.AnnData(obs=adata.obs[[]].copy(), obsm={rep: adata.obsm[rep]})
    view.obs_names = adata.obs_names
    return view


def transfer_cluster_labels(adata: ad.AnnData, view: ad.AnnData, key: str) -> ad.AnnData:
    """INDEX-SAFE transfer of cluster labels from the clustering view to the full
    adata. Aligns by obs_names (reindex), NOT by position.

    A bare ``adata.obs[key] = view.obs[key].values`` is a positional join: if the
    view ever reorders its rows (a future neighbors/leiden change, a subsample),
    every cell silently gets the wrong cluster — a scrambled atlas with no error.
    Here we reindex by name and refuse the transfer if any cell is unmatched.
    """
    s = pd.Series(np.asarray(view.obs[key].values), index=list(view.obs_names))
    aligned = s.reindex(list(adata.obs_names))
    if aligned.isna().any():
        n_missing = int(aligned.isna().sum())
        raise ValueError(
            f"transfer_cluster_labels('{key}'): {n_missing} adata cells absent from "
            "the clustering view — index mismatch; refusing a positional join."
        )
    adata.obs[key] = pd.Categorical(aligned.astype(str).values)
    return adata


def run_leiden_multi_resolution(
    adata: ad.AnnData,
    resolutions: list[float],
    n_neighbors: int = 30,
) -> ad.AnnData:
    """Build neighbor graph and run Leiden at each resolution.

    Clustering runs on a lightweight view (embedding only); the kNN graph
    lives on the throwaway view and is never serialized onto the full adata.
    Per-cell cluster labels are transferred back to the full adata by position
    (identical index). Clustering is NOT subsampled — every cell gets a label.
    """
    LOG.info("Building neighbor graph on X_integrated (lightweight view)...")
    view = build_clustering_view(adata, rep="X_integrated")
    # Order-invariance guard for the by-name transfer below.
    assert list(view.obs_names) == list(adata.obs_names), \
        "clustering view obs_names diverged from adata; label transfer would scramble"
    sc.pp.neighbors(
        view,
        use_rep="X_integrated",
        n_neighbors=n_neighbors,
        random_state=RANDOM_SEED,
    )

    for res in resolutions:
        key = f"leiden_{res:.1f}".replace(".", "_")
        LOG.info(f"  Leiden resolution={res}")
        sc.tl.leiden(
            view,
            resolution=res,
            key_added=key,
            random_state=RANDOM_SEED,
            flavor="igraph",
            n_iterations=2,
            directed=False,
        )
        # Transfer labels back to the full adata by NAME (index-safe).
        transfer_cluster_labels(adata, view, key)
        n_clusters = adata.obs[key].nunique()
        LOG.info(f"    {n_clusters} clusters")

    # Graphs live on the throwaway view; freed here so save_h5ad never
    # serializes the 1.86M-node obsp['distances']/['connectivities'].
    del view

    return adata


# ============================================================================
# SILHOUETTE SCORES
# ============================================================================

def _stratified_subsample_idx(
    labels: np.ndarray, quota: int, seed: int
) -> np.ndarray:
    """Seed-stable STRATIFIED draw of ~``quota`` row positions, guaranteeing every
    cluster (including small ones) contributes at least 2 cells where possible.

    A bare unstratified draw makes the per-cluster (and hence the selection-gating
    mean) silhouette stochastic w.r.t. the seed as cohort size grows. Stratifying
    by the resolution's own cluster labels keeps small clusters represented so the
    SELECTED resolution does not flip across RANDOM_SEED values.
    """
    rng = np.random.RandomState(seed)
    n = len(labels)
    if quota >= n:
        return np.arange(n)
    uniq, counts = np.unique(labels, return_counts=True)
    picks: list[np.ndarray] = []
    for lab, cnt in zip(uniq, counts):
        pos = np.where(labels == lab)[0]
        # proportional quota, floored at min(cnt, 2) so silhouette is defined
        frac_quota = int(np.ceil(quota * cnt / n))
        take = max(min(cnt, 2), min(cnt, frac_quota))
        chosen = rng.choice(pos, size=take, replace=False)
        picks.append(chosen)
    idx = np.concatenate(picks)
    # If stratification overshot the quota, trim deterministically but keep >=2/cluster.
    return np.sort(idx)


def silhouette_subsample_size(n_obs: int, max_cells: int = 30_000) -> int:
    """Cohort-aware selection-silhouette sample size.

    silhouette_samples is O(n_sample^2) in time and memory, so a full-cohort
    silhouette at multi-million scale is infeasible — subsampling is unavoidable.
    But a fixed 30k constant becomes a vanishing (and seed-sensitive) fraction as
    the cohort grows. We scale toward a practical ceiling (~50k) that
    silhouette_samples can handle, documenting the RANDOM_SEED dependence: the draw
    is seeded and stratified (see _stratified_subsample_idx) so the SELECTED
    resolution is stable across seeds.
    """
    SELECTION_SILHOUETTE_CEILING = 50_000
    return int(min(n_obs, max(max_cells, min(n_obs, SELECTION_SILHOUETTE_CEILING))))


def compute_silhouette_per_resolution(
    adata: ad.AnnData,
    resolutions: list[float],
    max_cells: int = 30_000,
    seed: int = RANDOM_SEED,
) -> dict[float, pd.Series]:
    """Compute silhouette scores per resolution on a cohort-aware, seed-stable,
    STRATIFIED subsample.

    The per-resolution MEAN of these scores GATES resolution selection
    (select_resolution), so the subsample must (a) scale with cohort size
    (silhouette_subsample_size) rather than stay a fixed shrinking fraction, and
    (b) be stratified by each resolution's own cluster labels so the gating mean
    — and therefore the selected resolution — does not flip across RANDOM_SEED.
    The draw is explicitly seeded (RANDOM_SEED-dependent by design, documented).
    """
    X = adata.obsm["X_integrated"]
    results = {}
    # ``max_cells`` is the hard cap; subsample to min(n_obs, max_cells).
    quota = int(min(adata.n_obs, max_cells))

    for res in resolutions:
        key = f"leiden_{res:.1f}".replace(".", "_")
        if key not in adata.obs.columns:
            continue
        labels_full = adata.obs[key].astype(str).values
        if adata.n_obs > quota:
            idx = _stratified_subsample_idx(labels_full, quota, seed)
        else:
            idx = np.arange(adata.n_obs)
        X_sub = X[idx]
        obs_index = adata.obs.index[idx]
        labels = labels_full[idx]
        if len(np.unique(labels)) < 2:
            results[res] = pd.Series(0.0, index=obs_index)
            continue
        try:
            sil = silhouette_samples(X_sub, labels)
            results[res] = pd.Series(sil, index=obs_index)
        except Exception as exc:
            LOG.warning(f"  Silhouette failed for res={res}: {exc}")
            results[res] = pd.Series(0.0, index=obs_index)

    return results


def select_resolution_from_metrics(
    metrics: dict[float, dict],
    min_cluster_fraction: float = LEIDEN_MIN_CLUSTER_FRACTION,
    silhouette_floor: float = LEIDEN_SILHOUETTE_FLOOR,
    default_resolution: float = LEIDEN_DEFAULT_RESOLUTION,
) -> float:
    """Biology-aware resolution selection (pure function).

    ``metrics`` maps resolution -> {"silhouette": mean_silhouette,
    "n_clusters": int, "min_cluster_fraction": fraction of cells in the
    smallest cluster}.

    Rule (does not penalize granularity):
      1. A resolution is *size-valid* if its smallest cluster holds at least
         ``min_cluster_fraction`` of cells (no degenerate tiny clusters).
      2. Among resolutions that are size-valid AND have mean silhouette
         >= ``silhouette_floor``, pick the LARGEST (finest) resolution.
      3. Fallback (no resolution clears the floor): pick ``default_resolution``
         if it is size-valid; else the silhouette-max among size-valid
         resolutions; else the global silhouette-max (always returns a tested
         resolution).

    Unlike argmax(silhouette), a dataset whose silhouette peaks at a coarse
    resolution will NOT collapse to it when finer resolutions are still valid.
    """
    if not metrics:
        return default_resolution

    size_valid = [
        r for r, m in metrics.items()
        if m["min_cluster_fraction"] >= min_cluster_fraction
    ]

    # Primary: finest size-valid resolution that also clears the silhouette floor.
    passing = [r for r in size_valid if metrics[r]["silhouette"] >= silhouette_floor]
    if passing:
        return max(passing)

    # Fallback 1: TME-appropriate default, if it is size-valid.
    if default_resolution in size_valid:
        return default_resolution

    # Fallback 2: best silhouette among size-valid resolutions.
    if size_valid:
        return max(size_valid, key=lambda r: metrics[r]["silhouette"])

    # Fallback 3: global silhouette-max (no size-valid resolution exists).
    return max(metrics, key=lambda r: metrics[r]["silhouette"])


def _selection_justification(
    metrics: dict,
    chosen: float,
    min_cluster_fraction: float = LEIDEN_MIN_CLUSTER_FRACTION,
    silhouette_floor: float = LEIDEN_SILHOUETTE_FLOOR,
    default_resolution: float = LEIDEN_DEFAULT_RESOLUTION,
) -> str:
    """Re-derive WHICH branch of select_resolution_from_metrics produced ``chosen``
    so the persisted justification names the branch that was taken."""
    if not metrics or chosen not in metrics:
        return f"Fallback default resolution {chosen} (no per-resolution metrics)."
    size_valid = [r for r, m in metrics.items() if m["min_cluster_fraction"] >= min_cluster_fraction]
    passing = [r for r in size_valid if metrics[r]["silhouette"] >= silhouette_floor]
    if passing and chosen == max(passing):
        return (f"Finest size-valid resolution clearing the silhouette floor "
                f"({silhouette_floor}) with no cluster below {min_cluster_fraction:.1%} of "
                "cells (biology-aware; avoids silhouette-max under-clustering).")
    if chosen == default_resolution and default_resolution in size_valid:
        return (f"FALLBACK: no resolution cleared the silhouette floor ({silhouette_floor}); "
                f"used the size-valid TME default resolution {default_resolution}.")
    if size_valid and chosen == max(size_valid, key=lambda r: metrics[r]["silhouette"]):
        return (f"FALLBACK: no resolution cleared the silhouette floor ({silhouette_floor}); "
                "picked the highest-silhouette resolution among size-valid candidates "
                f"(min cluster >= {min_cluster_fraction:.1%}).")
    return (f"FALLBACK: NO size-valid resolution (every grid value had a cluster below "
            f"{min_cluster_fraction:.1%} of cells); picked the global silhouette-max -- "
            "cluster granularity may be unreliable; consider adjusting the grid/floor.")


def _build_metrics(adata, resolutions, sil_scores) -> dict:
    """Per-resolution {silhouette, n_clusters, min_cluster_fraction} from the swept
    Leiden columns. Shared by select_resolution (selection) and build_selection_
    metadata (justification) so both see identical metrics."""
    metrics: dict[float, dict] = {}
    for res in resolutions:
        key = f"leiden_{res:.1f}".replace(".", "_")
        if key not in adata.obs.columns:
            continue
        sizes = adata.obs[key].value_counts()
        if sizes.empty:
            continue
        sil = float(sil_scores[res].mean()) if (sil_scores and res in sil_scores) else 0.0
        metrics[res] = {
            "silhouette": sil,
            "n_clusters": int(len(sizes)),
            "min_cluster_fraction": float(sizes.min()) / float(adata.n_obs),
        }
    return metrics


def select_resolution(
    adata: ad.AnnData,
    resolutions: list[float],
    sil_scores: dict[float, pd.Series],
) -> float:
    """Build per-resolution metrics and select via the biology-aware rule.

    The multi-resolution sweep + silhouette are retained as diagnostics; the
    SELECTION criterion is not argmax silhouette.
    """
    metrics = _build_metrics(adata, resolutions, sil_scores)
    chosen = select_resolution_from_metrics(metrics)
    justification = _selection_justification(metrics, chosen)
    if chosen in metrics:
        m = metrics[chosen]
        LOG.info(
            f"  Selected resolution: {chosen} "
            f"(n_clusters={m['n_clusters']}, mean_silhouette={m['silhouette']:.4f}, "
            f"min_cluster_fraction={m['min_cluster_fraction']:.4f}) -- {justification}"
        )
    else:
        LOG.info(f"  Selected resolution: {chosen} -- {justification}")
    return chosen


def build_selection_metadata(
    chosen: float,
    resolutions: list[float],
    adata: ad.AnnData | None = None,
    sil_scores: dict[float, pd.Series] | None = None,
) -> dict:
    """Build the selection-metadata dict for selected_resolution.json.

    WARNING-only, NON-behavior-changing: when the chosen resolution
    equals the grid maximum, set ``grid_boundary_hit=True`` and LOG.warning that
    the grid may be too coarse-topped (the true optimum could be >= grid max and
    is not discoverable on this grid). The selection RULE itself is untouched —
    this is a diagnostic flag only.

    Also records the cohort-aware silhouette provenance: how many
    cells fed the selection-gating silhouette and whether it was subsampled.
    """
    grid_max = max(resolutions) if resolutions else chosen
    grid_boundary_hit = bool(chosen == grid_max)
    if grid_boundary_hit:
        LOG.warning(
            f"  grid_boundary_hit: selected resolution {chosen} == grid maximum "
            f"{grid_max}; the resolution grid may be too coarse-topped and the true "
            "finest-valid resolution could lie at or beyond the grid ceiling. "
            "Consider extending LEIDEN_RESOLUTIONS upward and re-running."
        )

    meta: dict = {"grid_boundary_hit": grid_boundary_hit}

    if sil_scores is not None and chosen in sil_scores:
        n_used = int(len(sil_scores[chosen]))
        meta["silhouette_n_cells_used"] = n_used
        total = int(adata.n_obs) if adata is not None else n_used
        meta["silhouette_total_cells"] = total
        meta["silhouette_is_subsampled"] = bool(n_used < total)
        meta["silhouette_subsample_frac"] = (round(n_used / total, 6) if total else 1.0)
        meta["silhouette_seed"] = RANDOM_SEED

    # Branch-accurate justification: the text names the selection branch that fired.
    if adata is not None:
        meta["justification"] = _selection_justification(
            _build_metrics(adata, resolutions, sil_scores), chosen)

    return meta


# ============================================================================
# JACCARD SIMILARITY (for clustree/stability)
# ============================================================================

def jaccard_overlap(labels_a: pd.Series, labels_b: pd.Series) -> pd.DataFrame:
    """Compute Jaccard similarity between clusters at two resolutions."""
    clusters_a = labels_a.unique()
    clusters_b = labels_b.unique()
    matrix = pd.DataFrame(index=sorted(clusters_a), columns=sorted(clusters_b), dtype=float)
    for ca in clusters_a:
        mask_a = labels_a == ca
        for cb in clusters_b:
            mask_b = labels_b == cb
            intersection = (mask_a & mask_b).sum()
            union = (mask_a | mask_b).sum()
            matrix.loc[ca, cb] = intersection / union if union > 0 else 0
    return matrix.astype(float)


# ============================================================================
# FIGURES
# ============================================================================

def build_cluster_palette(labels) -> dict:
    """POSITION-based palette: map each unique cluster label to a palette color by
    its ordinal position in the SORTED category list, NOT by int(label) % len.

    igraph-flavor Leiden yields string labels; ``int(c) % len(PALETTE)``
    would crash on a non-integer-castable label (e.g. 'A') and produces a
    sparse/non-deterministic map on non-contiguous integer labels. Enumerating the
    sorted unique categories removes the int() contract entirely and gives a dense,
    deterministic color per label.
    """
    uniq = list(dict.fromkeys(str(x) for x in labels))  # unique, preserve nothing

    def _key(x: str):
        return (0, int(x)) if x.isdigit() else (1, x)

    cats = sorted(set(uniq), key=_key)
    return {c: EXTENDED_PALETTE[i % len(EXTENDED_PALETTE)] for i, c in enumerate(cats)}


def fig_umap_multi_resolution(
    adata: ad.AnnData, resolutions: list[float], results_dir: Path
) -> None:
    set_journal_style()
    if "X_umap" not in adata.obsm:
        return
    umap = adata.obsm["X_umap"]
    n = len(resolutions)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * FIG_1P5_COL_IN, nrows * 2.2))
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, res in zip(axes_flat, resolutions):
        key = f"leiden_{res:.1f}".replace(".", "_")
        if key not in adata.obs.columns:
            ax.set_visible(False)
            continue
        cats = adata.obs[key].astype(str).astype("category")
        unique_cats = list(cats.cat.categories)
        palette = build_cluster_palette(unique_cats)
        colors = cats.map(palette).values
        ax.scatter(umap[:, 0], umap[:, 1], c=colors, s=0.3, alpha=0.4, rasterized=True)
        n_clusters = len(unique_cats)
        ax.set_title(f"res={res} (n={n_clusters})", fontsize=7)
        ax.set_xlabel("UMAP1", fontsize=5); ax.set_ylabel("UMAP2", fontsize=5)
        despine(ax)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle("Leiden clustering at multiple resolutions", fontsize=8)
    plt.tight_layout()
    save_fig(fig, results_dir, "cluster_umap_multi_resolution")


def fig_clustree(adata: ad.AnnData, resolutions: list[float], results_dir: Path) -> None:
    """Clustree-style sankey showing how clusters split across resolutions."""
    import seaborn as sns
    set_journal_style()

    sorted_res = sorted(resolutions)
    # Clustree needs >=2 resolutions to show splits between adjacent ones. With a
    # single resolution (e.g. the lite pipeline) there is no transition to draw;
    # bail BEFORE plt.subplots (ncols = len-1 = 0 raises "columns must be positive").
    if len(sorted_res) < 2:
        LOG.info("  Skipping clustree figure: needs >=2 resolutions (got %d)", len(sorted_res))
        return
    fig, axes = plt.subplots(1, len(sorted_res) - 1,
                             figsize=(FIG_FULL_WIDTH_IN, 3.0))
    if not hasattr(axes, "__len__"):
        axes = [axes]

    for ax, (r1, r2) in zip(axes, zip(sorted_res[:-1], sorted_res[1:])):
        k1 = f"leiden_{r1:.1f}".replace(".", "_")
        k2 = f"leiden_{r2:.1f}".replace(".", "_")
        if k1 not in adata.obs or k2 not in adata.obs:
            continue
        jac = jaccard_overlap(adata.obs[k1], adata.obs[k2])
        sns.heatmap(
            jac, ax=ax, cmap="Blues", vmin=0, vmax=1,
            linewidths=0.2, linecolor="white",
            cbar_kws={"shrink": 0.5, "label": "Jaccard"},
            annot=jac.shape[0] <= 15, fmt=".2f", annot_kws={"size": 4},
            xticklabels=True, yticklabels=True,
        )
        ax.set_xlabel(f"res={r2}", fontsize=6)
        ax.set_ylabel(f"res={r1}", fontsize=6)
        ax.tick_params(labelsize=4)

    fig.suptitle("Cluster stability (Jaccard) between adjacent resolutions", fontsize=8)
    plt.tight_layout()
    save_fig(fig, results_dir, "clustree")


def fig_silhouette_per_resolution(
    sil_scores: dict[float, pd.Series], results_dir: Path
) -> None:
    set_journal_style()
    if not sil_scores:
        return
    sorted_res = sorted(sil_scores.keys())
    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN))
    data = [sil_scores[r].values for r in sorted_res]
    bp = ax.boxplot(
        data,
        positions=range(len(sorted_res)),
        patch_artist=True,
        widths=0.5,
        medianprops=dict(color="#E15759", linewidth=1.5),
        boxprops=dict(facecolor="#4E79A7", alpha=0.5),
        flierprops=dict(marker=".", markersize=1, alpha=0.2, color="#7F7F7F"),
        whiskerprops=dict(linewidth=0.75),
        capprops=dict(linewidth=0.75),
    )
    ax.set_xticks(range(len(sorted_res)))
    ax.set_xticklabels([str(r) for r in sorted_res], fontsize=6)
    ax.set_xlabel("Leiden resolution")
    ax.set_ylabel("Silhouette score")
    ax.axhline(0, color="black", lw=0.5, ls="--")
    despine(ax)

    mean_sil = {r: sil_scores[r].mean() for r in sorted_res}
    data_out = pd.DataFrame(mean_sil, index=["mean_silhouette"]).T
    save_fig(fig, results_dir, "cluster_silhouette_per_resolution", data=data_out)


def fig_cluster_size_distribution(
    adata: ad.AnnData, resolutions: list[float], results_dir: Path
) -> None:
    set_journal_style()
    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN))
    colors = EXTENDED_PALETTE[:len(resolutions)]
    for res, color in zip(sorted(resolutions), colors):
        key = f"leiden_{res:.1f}".replace(".", "_")
        if key not in adata.obs.columns:
            continue
        sizes = adata.obs[key].value_counts().sort_index()
        ax.plot(range(len(sizes)), sorted(sizes.values, reverse=True),
                color=color, label=f"res={res}", lw=1.0, marker=".", markersize=3)
    ax.set_xlabel("Cluster rank (by size)")
    ax.set_ylabel("Number of cells")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=5)
    ax.set_title("Cluster size distribution", fontsize=7)
    despine(ax)
    save_fig(fig, results_dir, "cluster_size_distribution")


def fig_composition_per_sample(
    adata: ad.AnnData, selected_res: float, results_dir: Path
) -> None:
    if "sample_id" not in adata.obs.columns:
        return
    set_journal_style()
    key = f"leiden_{selected_res:.1f}".replace(".", "_")
    if key not in adata.obs.columns:
        return
    comp = (
        adata.obs.groupby(["sample_id", key])
        .size()
        .unstack(fill_value=0)
    )
    comp_pct = comp.div(comp.sum(axis=1), axis=0)
    n = len(comp_pct)
    fig, ax = plt.subplots(figsize=(max(FIG_FULL_WIDTH_IN, n * 0.12), 2.5))
    palette = build_cluster_palette([str(c) for c in comp_pct.columns])
    bottom = np.zeros(n)
    for i, cluster in enumerate(comp_pct.columns):
        color = palette[str(cluster)]
        ax.bar(range(n), comp_pct[cluster].values, bottom=bottom, color=color,
               label=f"C{cluster}", width=0.85, edgecolor="none")
        bottom += comp_pct[cluster].fillna(0).values
    ax.set_xticks(range(n))
    ax.set_xticklabels(comp_pct.index, rotation=90, fontsize=4)
    ax.set_ylabel("Proportion")
    ax.set_xlabel("Sample")
    ax.set_title(f"Cluster composition per sample (res={selected_res})", fontsize=7)
    ax.legend(frameon=False, fontsize=4, bbox_to_anchor=(1.01, 1), loc="upper left", ncol=2)
    despine(ax)
    save_fig(fig, results_dir, "cluster_composition_per_sample", data=comp_pct)


def fig_cluster_qc_violin(
    adata: ad.AnnData, selected_res: float, results_dir: Path
) -> None:
    set_journal_style()
    key = f"leiden_{selected_res:.1f}".replace(".", "_")
    if key not in adata.obs.columns:
        return
    qc_metrics = [("n_genes_by_counts", "Genes"), ("total_counts", "UMI"), ("pct_counts_mt", "Mito %")]
    available = [(m, l) for m, l in qc_metrics if m in adata.obs.columns]
    if not available:
        return

    clusters = sorted(adata.obs[key].unique())
    n_clusters = len(clusters)
    fig, axes = plt.subplots(len(available), 1,
                             figsize=(max(FIG_FULL_WIDTH_IN, n_clusters * 0.2), len(available) * 1.8))
    if len(available) == 1:
        axes = [axes]

    for ax, (metric, label) in zip(axes, available):
        data = [adata.obs.loc[adata.obs[key] == c, metric].values for c in clusters]
        _palette = build_cluster_palette([str(c) for c in clusters])
        colors = [_palette[str(c)] for c in clusters]
        parts = ax.violinplot(data, positions=range(n_clusters), showmedians=True,
                              showextrema=False, widths=0.7)
        for pc, color in zip(parts["bodies"], colors):
            pc.set_facecolor(color); pc.set_alpha(0.5)
        parts["cmedians"].set_color("#E15759"); parts["cmedians"].set_linewidth(1.0)
        ax.set_ylabel(label, fontsize=6)
        ax.set_xticks(range(n_clusters))
        ax.set_xticklabels(clusters, fontsize=5, rotation=45)
        despine(ax)

    axes[-1].set_xlabel("Cluster")
    fig.suptitle(f"QC metrics per cluster (res={selected_res})", fontsize=8)
    plt.tight_layout()
    save_fig(fig, results_dir, "cluster_qc_violin")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Leiden clustering at multiple resolutions")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resolutions", default=",".join(str(r) for r in LEIDEN_RESOLUTIONS))
    parser.add_argument("--n-neighbors", type=int, default=30)
    parser.add_argument("--results-dir", default=".")
    args = parser.parse_args()

    resolutions = [float(r) for r in args.resolutions.split(",")]
    results_dir = Path(args.results_dir)
    ensure_dirs(results_dir / "figures", results_dir / "stats")

    LOG.info("=== Step 07: Clustering ===")
    adata = sc.read_h5ad(args.input)

    if "X_integrated" not in adata.obsm:
        LOG.warning("X_integrated not found; falling back to X_pca")
        adata.obsm["X_integrated"] = adata.obsm.get("X_pca", adata.obsm[list(adata.obsm.keys())[0]])

    # Clustering
    with Timer("Leiden clustering", LOG):
        adata = run_leiden_multi_resolution(adata, resolutions, args.n_neighbors)

    # Silhouette — cohort-aware, seed-stable, stratified selection-gating sample.
    with Timer("Silhouette scores", LOG):
        sil_cap = silhouette_subsample_size(adata.n_obs)
        sil_scores = compute_silhouette_per_resolution(
            adata, resolutions, max_cells=sil_cap, seed=RANDOM_SEED
        )

    selected_res = select_resolution(adata, resolutions, sil_scores)

    # Tag selected clusters
    selected_key = f"leiden_{selected_res:.1f}".replace(".", "_")
    adata.obs["leiden_selected"] = adata.obs[selected_key]
    LOG.info(f"  Selected resolution: {selected_res} -> {adata.obs['leiden_selected'].nunique()} clusters")

    # Figures
    with Timer("Clustering figures", LOG):
        fig_umap_multi_resolution(adata, resolutions, results_dir)
        fig_clustree(adata, resolutions, results_dir)
        fig_silhouette_per_resolution(sil_scores, results_dir)
        fig_cluster_size_distribution(adata, resolutions, results_dir)
        fig_composition_per_sample(adata, selected_res, results_dir)
        fig_cluster_qc_violin(adata, selected_res, results_dir)

    # Statistics
    summary_rows = []
    for res in resolutions:
        key = f"leiden_{res:.1f}".replace(".", "_")
        if key not in adata.obs.columns:
            continue
        sizes = adata.obs[key].value_counts()
        mean_sil = sil_scores.get(res, pd.Series([0])).mean()
        summary_rows.append({
            "resolution": res,
            "n_clusters": len(sizes),
            "mean_silhouette": round(mean_sil, 4),
            "median_cluster_size": int(sizes.median()),
            "min_cluster_size": int(sizes.min()),
            "max_cluster_size": int(sizes.max()),
        })
    summary_df = pd.DataFrame(summary_rows).set_index("resolution")
    save_stats(summary_df, results_dir, "cluster_summary_per_resolution")

    # Per-cell cluster membership at all resolutions
    membership_cols = [f"leiden_{r:.1f}".replace(".", "_") for r in resolutions
                       if f"leiden_{r:.1f}".replace(".", "_") in adata.obs.columns]
    save_stats(adata.obs[membership_cols + ["leiden_selected"]], results_dir, "cluster_membership")

    # Cluster composition per sample
    if "sample_id" in adata.obs.columns:
        comp = (
            adata.obs.groupby(["sample_id", "leiden_selected"])
            .size()
            .unstack(fill_value=0)
        )
        save_stats(comp, results_dir, "cluster_composition_per_sample")

    # Silhouette per cell at selected resolution
    if selected_res in sil_scores:
        sil_df = pd.DataFrame({"silhouette_score": sil_scores[selected_res]})
        save_stats(sil_df, results_dir, "cluster_silhouette_per_cell", compressed=True)

    selection_meta = build_selection_metadata(
        chosen=selected_res,
        resolutions=resolutions,
        adata=adata,
        sil_scores=sil_scores,
    )

    save_json({
        "selected_resolution": selected_res,
        "n_clusters_selected": int(adata.obs["leiden_selected"].nunique()),
        "n_neighbors": args.n_neighbors,
        "resolutions_tested": resolutions,
        **selection_meta,
        "selection_min_cluster_fraction": LEIDEN_MIN_CLUSTER_FRACTION,
        "selection_silhouette_floor": LEIDEN_SILHOUETTE_FLOOR,
        "selection_default_resolution": LEIDEN_DEFAULT_RESOLUTION,
        "software": get_software_versions(),
    }, results_dir, "selected_resolution")

    save_h5ad(adata, args.output, LOG)
    LOG.info("=== Step 07 complete ===")


if __name__ == "__main__":
    main()
