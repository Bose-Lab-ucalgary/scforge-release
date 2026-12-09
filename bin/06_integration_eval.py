"""
Step 06: Integration evaluation using scIB metrics.

Evaluates each integration embedding on:
  Bio-conservation:  NMI, ARI, ASW_label, isolated_label_silhouette
  Batch-correction:  ASW_batch, graph_conn, iLISI (via scib or manual)

The embedding with the best weighted overall score is written to
adata.obsm["X_integrated"] and used for all downstream steps.

Outputs
-------
  data/    best_integration.h5ad
  figures/ scib_radar_chart.pdf/png
           scib_bar_chart.pdf/png
           scib_lisi_distribution.pdf/png
           scib_summary_table.pdf/png
  stats/   scib_metrics_full.csv
           scib_metrics_wide.csv
           scib_overall_score.csv
           scib_selected_method.txt
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

from scforge.config import (
    BATCH_KEY,
    RANDOM_SEED,
    SCIB_BATCH_METRICS,
    SCIB_BATCH_WEIGHT,
    SCIB_BIO_METRICS,
    SCIB_BIO_WEIGHT,
    SCIB_EVAL_MAX_CELLS,
    SCIB_BATCH_MIXING_K,
    SCIB_STRUCTURE_LEIDEN_RES,
    WSE_BATCH_FAMILY_WEIGHT,
    WSE_STRUCTURE_FAMILY_WEIGHT,
    WSE_NEAR_TIE_EPS,
    WSE_SELECTION_REASONS,
    WSE_METHOD_FALLBACK_ORDER,
    FIG_FULL_WIDTH_IN,
    FIG_1P5_COL_IN,
)
from scforge.figure_utils import (
    EXTENDED_PALETTE,
    despine,
    save_fig,
    save_json,
    save_stats,
    set_journal_style,
)
from scforge.utils import Timer, ensure_dirs, get_logger, get_software_versions, save_h5ad

LOG = get_logger("06_integration_eval")

EMBEDDING_KEYS = {
    "harmony": "X_harmony",
    "scVI": "X_scVI",
    "scANVI": "X_scANVI",
}

# iLISI is a SECONDARY label-free batch metric. It comes from the JAX
# package ``scib-metrics`` (NOT Theis ``scib``). On some hosts JAX/scib-metrics
# is uninstallable or pulls a conflicting dep set; selection must NEVER hard-fail
# on its absence. Guard the import ONCE and record the status in run_info.
try:  # pragma: no cover - import-availability branch
    from scib_metrics import ilisi_knn as _ilisi_knn
    from scib_metrics.nearest_neighbors import NeighborsResults as _NeighborsResults
    _ILISI_AVAILABLE = True
except Exception as _ilisi_exc:  # pragma: no cover
    _ilisi_knn = None
    _NeighborsResults = None
    _ILISI_AVAILABLE = False
    LOG.info(f"iLISI (scib_metrics) unavailable; selection runs without it: {_ilisi_exc}")


# ============================================================================
# COHORT-SCALE SUBSAMPLE (lightweight)
# ============================================================================

def _eval_subsample(
    adata: ad.AnnData,
    embedding_keys: list[str],
    batch_key: str,
    label_key: str | None,
    max_cells: int,
    seed: int,
) -> ad.AnnData:
    """Build a LIGHTWEIGHT AnnData for scIB metric computation.

    Stage 06 only needs the metric RANKING to pick the best embedding, and the
    scib metrics (silhouette_batch / graph_connectivity / iLISI) converge fine
    on a representative stratified subsample. So we never copy/neighbors the
    full 1.86M-cell object (segfault + OOM landmine); instead we carry ONLY the
    requested X_* embeddings plus 1-2 obs columns into a fresh AnnData with a
    dummy 1-column X (scib never reads X when ``embed=`` is set).

    Subsampling is stratified by ``batch_key`` so every sample contributes at
    least one cell. When ``n_obs <= max_cells`` all cells are kept.
    """
    n = adata.n_obs
    if n <= max_cells:
        idx = np.arange(n)
    else:
        rng = np.random.default_rng(seed)
        # stratified by batch so every sample contributes
        codes = pd.Categorical(adata.obs[batch_key]).codes
        idx_parts = []
        for c in np.unique(codes):
            cell_idx = np.where(codes == c)[0]
            take = max(1, int(round(len(cell_idx) * max_cells / n)))
            take = min(take, len(cell_idx))
            idx_parts.append(rng.choice(cell_idx, size=take, replace=False))
        idx = np.sort(np.concatenate(idx_parts))

    obs_cols = [batch_key] + (
        [label_key] if (label_key and label_key in adata.obs.columns) else []
    )
    sub = ad.AnnData(
        # scib never reads X when embed= is set; keep a tiny placeholder
        X=np.zeros((len(idx), 1), dtype="float32"),
        obs=adata.obs.iloc[idx][obs_cols].copy(),
    )
    for k in embedding_keys:
        if k in adata.obsm:
            sub.obsm[k] = np.asarray(adata.obsm[k])[idx]
    return sub


# ============================================================================
# LABEL-FREE METRIC PANEL  (batch_mixing, structure_preservation, ilisi)
# ============================================================================
# Stage 06 runs BEFORE any cell-type label exists, so a bio/label scIB benchmark
# cannot run. These metrics need ONLY the embedding + the batch key (sample_id),
# so they are scientifically meaningful here (the label-based benchmark is step 06b).

# Formula string recorded in run_info so the metric is reproducible/auditable.
BATCH_MIXING_FORMULA = (
    "mean_cell( H(sample_id | kNN_k) / log(min(B_global, k)) ); "
    f"k={SCIB_BATCH_MIXING_K}"
)


def batch_mixing_entropy(
    embedding: np.ndarray,
    batch_codes: np.ndarray,
    k: int = SCIB_BATCH_MIXING_K,
) -> float:
    """PRIMARY label-free batch metric: mean per-cell normalized Shannon entropy
    of ``sample_id`` among each cell's ``k`` nearest neighbours on ``embedding``.

    Higher = better mixed. Pure numpy/sklearn (no GLIBC-blocked deps). Each
    cell's entropy is normalized by ``log(min(B_global, k))`` where
    ``B_global`` is the cohort-wide number of batches -- this caps the
    denominator at the neighbourhood capacity so the metric is comparable across
    cohorts with very uneven sample sizes.
    """
    from sklearn.neighbors import NearestNeighbors

    embedding = np.asarray(embedding, dtype="float64")
    batch_codes = np.asarray(batch_codes)
    n = embedding.shape[0]
    if n == 0:
        return float("nan")
    B_global = int(np.unique(batch_codes).size)
    if B_global <= 1:
        # only one batch present -> mixing is undefined / trivially perfect; the
        # metric carries no discriminative signal and will be dropped as constant
        return float("nan")

    k_eff = int(min(k, max(1, n - 1)))
    nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(embedding)
    _dist, idx = nn.kneighbors(embedding)
    idx = idx[:, 1:]  # drop self

    neigh_batches = batch_codes[idx]  # (n, k_eff)
    denom = np.log(min(B_global, k_eff))
    if denom <= 0:
        return float("nan")

    ent = np.empty(n, dtype="float64")
    for i in range(n):
        _vals, counts = np.unique(neigh_batches[i], return_counts=True)
        p = counts / counts.sum()
        ent[i] = -np.sum(p * np.log(p)) / denom
    return float(np.clip(ent.mean(), 0.0, 1.0))


def structure_preservation(
    embedding: np.ndarray,
    resolution: float = SCIB_STRUCTURE_LEIDEN_RES,
    seed: int = RANDOM_SEED,
) -> float:
    """TIE-BREAK / structure metric: Leiden on the embedding's OWN kNN graph at a
    fixed ``resolution``, then the mean intra-cluster silhouette of those
    clusters in the embedding's space. Higher = better-preserved structure.

    Fixed resolution keeps the knob identical across methods (a fairness choice;
    sensitivity to resolution is not evaluated). Returns NaN
    when Leiden collapses to a single cluster (silhouette undefined).
    """
    from sklearn.metrics import silhouette_samples

    embedding = np.asarray(embedding, dtype="float32")
    n = embedding.shape[0]
    if n < 3:
        return float("nan")

    tmp = ad.AnnData(X=np.zeros((n, 1), dtype="float32"))
    tmp.obsm["X_emb"] = embedding
    sc.pp.neighbors(tmp, use_rep="X_emb", n_neighbors=min(30, n - 1),
                    random_state=seed)
    try:
        sc.tl.leiden(tmp, resolution=resolution, random_state=seed,
                     key_added="_struct_leiden", flavor="igraph", n_iterations=2,
                     directed=False)
    except TypeError:
        # older scanpy without the igraph flavor kwarg
        sc.tl.leiden(tmp, resolution=resolution, random_state=seed,
                     key_added="_struct_leiden")

    labels = pd.Categorical(tmp.obs["_struct_leiden"]).codes
    if np.unique(labels).size < 2:
        return float("nan")
    try:
        sil = silhouette_samples(embedding, labels)
    except Exception:
        return float("nan")
    return float((sil.mean() + 1.0) / 2.0)  # map [-1,1] -> [0,1]


def compute_ilisi(embedding: np.ndarray, batch_codes: np.ndarray,
                  k: int = SCIB_BATCH_MIXING_K) -> float:
    """SECONDARY label-free batch metric via ``scib_metrics.ilisi_knn``.

    Returns NaN (caller treats as omitted) if scib_metrics is unavailable or the
    call fails -- selection NEVER hard-fails on its absence.
    """
    if not _ILISI_AVAILABLE:
        return float("nan")
    try:
        from sklearn.neighbors import NearestNeighbors

        embedding = np.asarray(embedding, dtype="float32")
        n = embedding.shape[0]
        k_eff = int(min(max(k, 90), n - 1))  # ilisi prefers a larger neighbourhood
        nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(embedding)
        dist, idx = nn.kneighbors(embedding)
        nr = _NeighborsResults(indices=idx, distances=dist)
        return float(_ilisi_knn(nr, np.asarray(batch_codes)))
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning(f"iLISI computation failed; omitting: {exc}")
        return float("nan")


def evaluate_label_free(
    adata: ad.AnnData,
    methods: list[str],
    embedding_keys: dict[str, str],
    batch_key: str,
) -> pd.DataFrame:
    """Compute the label-free panel for every available embedding.

    Columns: ``batch_mixing`` (always), ``ilisi`` (only if scib_metrics
    importable AND finite), ``structure_preservation`` (always attempted).
    Indexed by method. NaN cells are kept; ``compute_overall_score`` drops
    all-NaN / constant columns downstream.
    """
    batch_codes = pd.Categorical(adata.obs[batch_key]).codes
    rows = []
    index = []
    for method in methods:
        emb_key = embedding_keys.get(method)
        if emb_key is None or emb_key not in adata.obsm:
            LOG.warning(f"  Embedding {emb_key} not found for {method}; skipping")
            continue
        E = np.asarray(adata.obsm[emb_key])
        LOG.info(f"  Label-free metrics: {method}")
        row: dict[str, float] = {
            "batch_mixing": batch_mixing_entropy(E, batch_codes),
            "structure_preservation": structure_preservation(E),
        }
        if _ILISI_AVAILABLE:
            il = compute_ilisi(E, batch_codes)
            if np.isfinite(il):
                row["ilisi"] = il
        rows.append(row)
        index.append(method)

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, index=index)
    df.index.name = "method"
    return df


# Which raw metric belongs to which family.
_BATCH_FAMILY_METRICS = ("batch_mixing", "ilisi")
_STRUCTURE_FAMILY_METRICS = ("structure_preservation",)


# ============================================================================
# METRIC COMPUTATION (scib path)
# ============================================================================

def compute_metrics_scib(
    adata: ad.AnnData,
    embedding_key: str,
    batch_key: str,
    label_key: str | None,
) -> dict[str, float]:
    """Try scib-metrics; fall back to manual silhouette-based metrics."""
    metrics: dict[str, float] = {}

    try:
        import scib  # type: ignore[import]
        LOG.info(f"    Running scib-metrics for {embedding_key}...")

        sc.pp.neighbors(adata, use_rep=embedding_key, n_neighbors=30,
                        random_state=RANDOM_SEED)

        # Grouping label for batch metrics: prefer a real cell-type label when
        # present; at stage 06 it is absent, so fall back to batch_key so the
        # silhouette_batch / graph_connectivity calls are well-formed.
        lk = label_key if (label_key and label_key in adata.obs.columns) else batch_key

        # Batch correction metrics (always available; no cell-type label needed)
        try:
            metrics["ASW_label/batch"] = float(
                scib.metrics.silhouette_batch(adata, batch_key=batch_key,
                                              label_key=lk, embed=embedding_key,
                                              verbose=False)
            )
        except Exception:
            pass

        try:
            metrics["graph_conn"] = float(
                scib.metrics.graph_connectivity(adata, label_key=lk)
            )
        except Exception:
            pass

        # iLISI: scib's knn_graph binary requires GLIBC_2.38, unavailable on
        # this host. Log ONCE (not silent) so provenance states WHY
        # the metric is missing; selection proceeds on the other batch metrics.
        try:
            metrics["iLISI"] = float(
                scib.metrics.ilisi_graph(adata, batch_key=batch_key)
            )
        except Exception:
            LOG.warning(
                "iLISI unavailable: scib knn_graph binary requires GLIBC_2.38 "
                "on this host; skipped"
            )

        # Bio conservation metrics (require a real cell-type label_key)
        if label_key and label_key in adata.obs.columns:
            try:
                metrics["ASW_label"] = float(
                    scib.metrics.silhouette(adata, label_key=label_key,
                                            embed=embedding_key)
                )
            except Exception:
                pass
            try:
                metrics["cLISI"] = float(
                    scib.metrics.clisi_graph(adata, label_key=label_key)
                )
            except Exception:
                pass

        return metrics

    except ImportError:
        LOG.warning("scib not installed; using fallback silhouette metrics")

    # Fallback: manual silhouette
    return compute_metrics_manual(adata, embedding_key, batch_key, label_key)


def compute_metrics_manual(
    adata: ad.AnnData,
    embedding_key: str,
    batch_key: str,
    label_key: str | None,
) -> dict[str, float]:
    """Manual silhouette-based metrics as fallback."""
    from sklearn.metrics import silhouette_samples
    metrics: dict[str, float] = {}

    X = adata.obsm[embedding_key]

    # Batch ASW: lower is better (we want batches to mix)
    batch_labels = pd.Categorical(adata.obs[batch_key]).codes
    if len(np.unique(batch_labels)) > 1:
        try:
            sil = silhouette_samples(X, batch_labels)
            # Convert so that higher = better batch mixing (1 - |ASW|)
            metrics["ASW_batch"] = float(1.0 - np.abs(sil).mean())
        except Exception as exc:
            LOG.debug(f"    ASW_batch failed: {exc}")

    # Graph connectivity
    try:
        # Lightweight view: only the embedding the neighbors call reads, never a
        # full adata.copy() (X + layers + raw + obsm) which OOMs at cohort scale.
        tmp = ad.AnnData(X=np.zeros((adata.n_obs, 1), dtype="float32"))
        tmp.obsm[embedding_key] = np.asarray(adata.obsm[embedding_key])
        sc.pp.neighbors(tmp, use_rep=embedding_key, n_neighbors=30, random_state=RANDOM_SEED)
        # Fraction of cells reachable from each cell type
        adj = tmp.obsp["connectivities"]
        from scipy.sparse.csgraph import connected_components
        n_comp, _ = connected_components(adj, directed=False)
        metrics["graph_conn"] = float(1.0 / n_comp)  # higher = more connected
    except Exception:
        pass

    # Label silhouette (bio conservation)
    if label_key and label_key in adata.obs.columns:
        label_vals = pd.Categorical(adata.obs[label_key]).codes
        if len(np.unique(label_vals)) > 1:
            try:
                sil = silhouette_samples(X, label_vals)
                # silhouette_samples returns a per-cell array; reduce to scalar
                # (float(array) would raise TypeError)
                metrics["ASW_label"] = float(((sil + 1) / 2).mean())
            except Exception:
                pass

    return metrics


def evaluate_all_methods(
    adata: ad.AnnData,
    methods: list[str],
    batch_key: str,
    label_key: str | None,
) -> pd.DataFrame:
    """Run scIB evaluation for each available integration method."""
    all_metrics = []
    for method in methods:
        emb_key = EMBEDDING_KEYS.get(method)
        if emb_key is None or emb_key not in adata.obsm:
            LOG.warning(f"  Embedding {emb_key} not found for method {method}; skipping")
            continue
        LOG.info(f"  Evaluating: {method}")
        with Timer(f"  scIB {method}", LOG):
            m = compute_metrics_scib(adata, emb_key, batch_key, label_key)
        m["method"] = method
        all_metrics.append(m)

    if not all_metrics:
        LOG.warning("No integration methods could be evaluated")
        return pd.DataFrame()

    df = pd.DataFrame(all_metrics).set_index("method")
    return df


def _metric_family(col: str) -> str | None:
    """Classify a raw metric column into 'batch' or 'structure' (else None).

    Handles both the label-free panel (batch_mixing, ilisi,
    structure_preservation) and the scib batch metrics."""
    if col in _BATCH_FAMILY_METRICS or col in set(SCIB_BATCH_METRICS):
        return "batch"
    if col in _STRUCTURE_FAMILY_METRICS:
        return "structure"
    # bio metrics never appear at stage 06 (no label); ignore if present
    return None


def compute_overall_score(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Scorer.

    1. DROP any metric column that is all-NaN OR constant across methods (zero
       range). Do NOT impute 0.5 -- a constant column carries no ranking signal
       and imputing it fabricates a benchmark contribution.
    2. Min-max normalize each SURVIVING column to [0,1] across methods.
    3. batch_score     = mean of surviving batch-family _norm columns.
       structure_score = mean of surviving structure-family _norm columns.
    4. overall = 0.6*batch + 0.4*structure when both families survive; else the
       single surviving family; else NaN (degenerate -> caller falls back to the
       documented order).

    The set of dropped columns and the families used are recorded in
    ``result.attrs`` so provenance is derived at runtime, never hardcoded.
    """
    result = metrics_df.copy()
    dropped: list[str] = []
    surviving: list[str] = []

    for col in metrics_df.columns:
        series = pd.to_numeric(metrics_df[col], errors="coerce")
        finite = series.dropna()
        col_range = (finite.max() - finite.min()) if len(finite) else 0.0
        if len(finite) == 0 or not np.isfinite(col_range) or col_range <= 0:
            dropped.append(col)
            continue
        result[f"{col}_norm"] = (series - finite.min()) / col_range
        surviving.append(col)

    batch_norm = [f"{c}_norm" for c in surviving if _metric_family(c) == "batch"]
    struct_norm = [f"{c}_norm" for c in surviving if _metric_family(c) == "structure"]

    families_used: list[str] = []
    if batch_norm:
        result["batch_correction_score"] = result[batch_norm].mean(axis=1)
        families_used.append("batch")
    if struct_norm:
        result["structure_score"] = result[struct_norm].mean(axis=1)
        families_used.append("structure")

    if batch_norm and struct_norm:
        result["overall_score"] = (
            WSE_BATCH_FAMILY_WEIGHT * result["batch_correction_score"]
            + WSE_STRUCTURE_FAMILY_WEIGHT * result["structure_score"]
        )
    elif batch_norm:
        result["overall_score"] = result["batch_correction_score"]
    elif struct_norm:
        result["overall_score"] = result["structure_score"]
    else:
        result["overall_score"] = np.nan

    if result["overall_score"].notna().any():
        result["rank"] = (
            result["overall_score"].rank(ascending=False, method="min").astype("Int64")
        )

    result.attrs["dropped_constant_or_nan"] = dropped
    result.attrs["metrics_computed"] = surviving
    result.attrs["metric_families_used"] = families_used
    return result


def select_best_method(
    scores_df: pd.DataFrame,
    available_methods: list[str],
) -> tuple[str, str, dict]:
    """Selection. Returns ``(best_method, reason, run_info)``.

    reason ∈ WSE_SELECTION_REASONS -- NEVER 'weighted_score'/'bio_conservation'.
    Near-tie (|top1-top2| < eps) and degenerate (no finite overall) pick by the
    documented order scVI > scANVI > harmony. run_info is provenance:
    families used / metrics computed / dropped columns are read from
    scores_df.attrs (derived at runtime), ilisi_status reflects the guard, and
    label_key_used is always None at stage 06.
    """
    families_used = list(scores_df.attrs.get("metric_families_used", [])) if scores_df is not None else []
    metrics_computed = list(scores_df.attrs.get("metrics_computed", [])) if scores_df is not None else []
    dropped = list(scores_df.attrs.get("dropped_constant_or_nan", [])) if scores_df is not None else []

    if _ILISI_AVAILABLE:
        ilisi_status = "computed" if "ilisi" in metrics_computed else "dropped_constant_or_nan"
    else:
        ilisi_status = "unavailable"

    def _ordered_fallback(candidates: list[str] | None = None) -> str:
        """Pick by the documented order, restricted to ``candidates``.

        When ``candidates`` is None the choice spans every available method
        (used for the fully-degenerate no-finite-score case). When a candidate
        set is given (e.g. the near-tied top set) the documented order is
        applied WITHIN that set only -- so a clear loser that merely happens to
        be first in WSE_METHOD_FALLBACK_ORDER can never win a near-tie.
        """
        pool = available_methods if candidates is None else candidates
        for m in WSE_METHOD_FALLBACK_ORDER:
            if m in pool:
                return m
        return pool[0] if pool else available_methods[0]

    overall = (
        scores_df["overall_score"] if (scores_df is not None and "overall_score" in scores_df)
        else pd.Series(dtype=float)
    )
    finite = overall.dropna()
    # API contract: never select a method outside ``available_methods``,
    # even when it is the argmax or near-tied at the top. Restrict the scored
    # candidates to the available set UP FRONT so top_method, the tied set, and the
    # degenerate fallback are all available-only by construction (the scores frame
    # may carry methods that are not selectable for this run).
    finite = finite[finite.index.isin(available_methods)]

    if len(finite) == 0:
        best = _ordered_fallback()
        reason = "degenerate"
    else:
        ranked = finite.sort_values(ascending=False)
        top_method = ranked.index[0]
        if len(ranked) >= 2 and (ranked.iloc[0] - ranked.iloc[1]) < WSE_NEAR_TIE_EPS:
            # The near-tie is defined by the TOP score: every method within
            # WSE_NEAR_TIE_EPS of the max is "tied". The documented-order
            # tie-break must be restricted to THAT set, never the full method
            # list -- otherwise a clear loser that is first in
            # WSE_METHOD_FALLBACK_ORDER (and finite) could win the tie. ``tied`` is
            # built from ``ranked.index`` (already available-only) and always
            # contains top_method, so _ordered_fallback(tied) always returns a
            # tied member -- no argmax fallback is reachable here.
            top_score = ranked.iloc[0]
            tied = [m for m in ranked.index
                    if (top_score - ranked.loc[m]) < WSE_NEAR_TIE_EPS]
            best = _ordered_fallback(tied)
            reason = "near_tie"
        else:
            best = top_method
            if families_used == ["batch", "structure"] or set(families_used) == {"batch", "structure"}:
                reason = "batch_plus_structure"
            elif families_used == ["batch"]:
                reason = "batch_only"
            elif families_used == ["structure"]:
                reason = "structure_only"
            else:
                reason = "degenerate"

    assert reason in WSE_SELECTION_REASONS, reason

    run_info = {
        "selected_method": best,
        "selection_reason": reason,
        "metric_families_used": families_used,
        "metrics_computed": metrics_computed,
        "dropped_constant_or_nan": dropped,
        "ilisi_status": ilisi_status,
        "tie_break_order": list(WSE_METHOD_FALLBACK_ORDER),
        "label_key_used": None,
    }
    return best, reason, run_info


# ============================================================================
# FIGURES
# ============================================================================

def fig_radar_chart(metrics_df: pd.DataFrame, results_dir: Path) -> None:
    set_journal_style()
    metric_cols = [c for c in metrics_df.columns
                   if not c.endswith(("_norm", "_score")) and c != "rank"]
    if not metric_cols or len(metrics_df) == 0:
        return

    # Normalize for radar
    norm_data = metrics_df[metric_cols].copy()
    for col in metric_cols:
        col_range = norm_data[col].max() - norm_data[col].min()
        if col_range > 0:
            norm_data[col] = (norm_data[col] - norm_data[col].min()) / col_range
        else:
            norm_data[col] = 0.5

    n_metrics = len(metric_cols)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN),
                           subplot_kw=dict(polar=True))

    methods = list(norm_data.index)
    colors = EXTENDED_PALETTE[: len(methods)]

    for method, color in zip(methods, colors):
        vals = norm_data.loc[method, metric_cols].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, "o-", linewidth=1.0, color=color, markersize=3, label=method)
        ax.fill(angles, vals, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_cols, size=5)
    ax.set_ylim(0, 1)
    ax.tick_params(labelsize=5)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), frameon=False, fontsize=5)
    ax.set_title("Integration method comparison\n(scIB metrics, normalized)", fontsize=7, pad=15)

    save_fig(fig, results_dir, "scib_radar_chart", data=norm_data)


def fig_bar_chart(scores_df: pd.DataFrame, results_dir: Path) -> None:
    set_journal_style()
    metric_cols = [c for c in scores_df.columns
                   if not c.endswith(("_norm", "_score")) and c != "rank"
                   and scores_df[c].notna().any()]
    if not metric_cols:
        return

    n_metrics = len(metric_cols)
    n_methods = len(scores_df)
    width = 0.8 / n_methods
    colors = EXTENDED_PALETTE[:n_methods]

    fig, ax = plt.subplots(figsize=(FIG_FULL_WIDTH_IN, 2.5))
    x = np.arange(n_metrics)

    for i, (method, color) in enumerate(zip(scores_df.index, colors)):
        offset = (i - n_methods / 2 + 0.5) * width
        vals = [scores_df.loc[method, m] if m in scores_df.columns else 0 for m in metric_cols]
        bars = ax.bar(x + offset, vals, width=width, color=color, label=method, edgecolor="none")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_cols, rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("Metric score")
    ax.legend(frameon=False, fontsize=5)
    ax.set_title("scIB integration evaluation", fontsize=7)
    despine(ax)

    save_fig(fig, results_dir, "scib_bar_chart", data=scores_df[metric_cols])


def fig_lisi_distribution(metrics_df: pd.DataFrame, results_dir: Path) -> None:
    set_journal_style()
    lisi_cols = [c for c in ["iLISI", "cLISI"] if c in metrics_df.columns]
    if not lisi_cols:
        return

    fig, axes = plt.subplots(1, len(lisi_cols), figsize=(len(lisi_cols) * FIG_1P5_COL_IN, 2.2))
    if len(lisi_cols) == 1:
        axes = [axes]

    colors = EXTENDED_PALETTE[:len(metrics_df)]
    for ax, col in zip(axes, lisi_cols):
        methods = metrics_df.index.tolist()
        vals = [metrics_df.loc[m, col] for m in methods]
        bars = ax.bar(range(len(methods)), vals, color=colors, edgecolor="none")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=6)
        ax.set_ylabel(col)
        despine(ax)

    plt.tight_layout()
    save_fig(fig, results_dir, "scib_lisi_distribution", data=metrics_df[lisi_cols])


def fig_summary_table(scores_df: pd.DataFrame, results_dir: Path) -> None:
    """Render the metrics table as a figure (for supplementary)."""
    set_journal_style()
    display_cols = [c for c in scores_df.columns
                    if c not in [c2 for c2 in scores_df.columns if "_norm" in c2]]
    if not display_cols:
        return

    display_data = scores_df[display_cols].round(3)

    fig, ax = plt.subplots(figsize=(FIG_FULL_WIDTH_IN, max(2.0, 0.5 * len(scores_df) + 1.0)))
    ax.axis("off")
    table = ax.table(
        cellText=display_data.values,
        rowLabels=display_data.index,
        colLabels=display_data.columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(6)
    table.scale(1.2, 1.4)
    ax.set_title("scIB integration benchmark summary", fontsize=8, y=0.95)

    save_fig(fig, results_dir, "scib_summary_table", data=display_data)


# ============================================================================
# SELECTION PROVENANCE
# ============================================================================

def selection_justification(
    best_method: str,
    scores_df: "pd.DataFrame",
    available_methods: list[str],
    bio_weight: float,
    batch_weight: float,
) -> tuple[str, str]:
    """Return ``(human_text, reason_code)`` describing WHY ``best_method`` was chosen.

    Two regimes, and the artifact must not conflate them:

    * ``weighted_score`` — scIB metrics were computed; the method with the highest
      weighted overall score won. The text reports the numeric score.
    * ``order_fallback`` — metrics could not be computed (scib absent or every
      metric failed), so ``main`` fell back to ``available_methods[0]`` by LIST
      ORDER. This is NOT a metric-based choice; saying "highest weighted overall
      score" here would bake a false benchmark claim into the recorded provenance.
    """
    if scores_df is None or scores_df.empty:
        return (
            "order-fallback: scIB metrics unavailable (scib not installed or all "
            f"metrics failed); selected '{best_method}' as the first available "
            f"embedding by list order from {list(available_methods)}. "
            "This is NOT a metric-based selection.",
            "order_fallback",
        )
    score = float(scores_df.loc[best_method, "overall_score"])
    return (
        f"highest weighted overall score={score:.3f} "
        f"(bio_weight={bio_weight}, batch_weight={batch_weight})",
        "weighted_score",
    )


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate integration methods with scIB")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-key", default=BATCH_KEY)
    parser.add_argument("--label-key", default="",
                        help="(stage 06 is pre-annotation: leave EMPTY). Defaults "
                             "to '' so no bio/label metric can silently apply "
                             "before annotation exists. A real label benchmark "
                             "runs only post-annotation (06b).")
    parser.add_argument("--results-dir", default=".")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    ensure_dirs(results_dir / "figures", results_dir / "stats")

    LOG.info("=== Step 06: Integration evaluation ===")
    adata = sc.read_h5ad(args.input)

    # Determine which methods were run
    available_methods = [m for m, k in EMBEDDING_KEYS.items() if k in adata.obsm]
    LOG.info(f"  Available embeddings: {available_methods}")

    if not available_methods:
        # Fallback: use PCA as single method
        LOG.warning("  No integration embeddings found; using unintegrated PCA")
        adata.obsm["X_integrated"] = adata.obsm["X_pca"]
        save_h5ad(adata, args.output, LOG)
        return

    # Stage 06 is PRE-annotation. The default --label-key is '' so no
    # bio/label metric can silently apply before any cell-type label exists; a
    # real bio benchmark runs only post-annotation (06b). label_key resolves to
    # None here and selection runs purely on the label-free panel below.
    label_key = args.label_key if args.label_key in adata.obs.columns else None
    if label_key is not None:
        LOG.warning(
            f"  --label-key='{label_key}' present pre-annotation; stage 06 still "
            "ignores it for selection (label-free panel only)."
        )
        label_key = None

    # ------------------------------------------------------------------
    # Build a LIGHTWEIGHT, stratified subsample ONCE for metric computation.
    # The full-cohort neighbors graph (1.86M cells) segfaults pynndescent and a
    # full adata.copy() OOMs the host; the metric RANKING converges on a
    # representative subsample. X_integrated/X_umap are still assigned on the
    # FULL adata below from the winning embedding key.
    # ------------------------------------------------------------------
    eval_embedding_keys = [EMBEDDING_KEYS[m] for m in available_methods]
    eval_adata = _eval_subsample(
        adata,
        embedding_keys=eval_embedding_keys,
        batch_key=args.batch_key,
        label_key=label_key,
        max_cells=SCIB_EVAL_MAX_CELLS,
        seed=RANDOM_SEED,
    )
    scib_eval_subsampled = eval_adata.n_obs < adata.n_obs
    LOG.info(
        f"  Label-free metrics computed on {eval_adata.n_obs:,} cells "
        f"(subsampled={scib_eval_subsampled}; full cohort={adata.n_obs:,})"
    )

    # ------------------------------------------------------------------
    # Label-free evaluation + selection
    # ------------------------------------------------------------------
    embedding_key_map = {m: EMBEDDING_KEYS[m] for m in available_methods}
    with Timer("label-free integration evaluation", LOG):
        metrics_df = evaluate_label_free(
            eval_adata, available_methods, embedding_key_map, args.batch_key
        )

    if metrics_df.empty:
        LOG.warning("No label-free metrics computed; falling back to documented order")
        scores_df = pd.DataFrame()
        best_method, selection_reason, selection_info = select_best_method(
            scores_df, available_methods
        )
    else:
        scores_df = compute_overall_score(metrics_df)
        best_method, selection_reason, selection_info = select_best_method(
            scores_df, available_methods
        )
        LOG.info(
            f"  Best method: {best_method} (reason={selection_reason})"
        )

    # ------------------------------------------------------------------
    # Store best embedding as X_integrated
    # ------------------------------------------------------------------
    best_embedding_key = EMBEDDING_KEYS[best_method]
    adata.obsm["X_integrated"] = adata.obsm[best_embedding_key]
    # Copy the UMAP from best method as the canonical UMAP
    umap_key = f"X_umap_{best_method}"
    if umap_key in adata.obsm:
        adata.obsm["X_umap"] = adata.obsm[umap_key]
    LOG.info(f"  Set X_integrated = {best_embedding_key}")

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    if not scores_df.empty:
        fig_radar_chart(scores_df, results_dir)
        fig_bar_chart(scores_df, results_dir)
        fig_summary_table(scores_df, results_dir)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    if not metrics_df.empty:
        # Long format
        metrics_long = metrics_df.stack().reset_index()
        metrics_long.columns = ["method", "metric_name", "metric_value"]
        save_stats(metrics_long.set_index("method"), results_dir, "scib_metrics_full")
        save_stats(metrics_df, results_dir, "scib_metrics_wide")

    if not scores_df.empty:
        score_cols = [c for c in ["batch_correction_score", "structure_score",
                                  "overall_score", "rank"] if c in scores_df.columns]
        save_stats(scores_df[score_cols], results_dir, "scib_overall_score")

    # ------------------------------------------------------------------
    # Selection provenance. selection_reason is one of
    # WSE_SELECTION_REASONS -- never 'weighted_score'/'bio_conservation'.
    # ------------------------------------------------------------------
    if selection_reason == "degenerate":
        LOG.warning(
            "  Selection provenance: degenerate (no finite label-free score); "
            f"fell back to documented order -> '{best_method}'"
        )
    sel_file = Path(results_dir) / "stats" / "scib_selected_method.txt"
    sel_file.write_text(f"{best_method}\n")

    run_info = {
        "selected_method": best_method,
        "selected_embedding": EMBEDDING_KEYS.get(best_method),
        "available_methods": available_methods,
        "selection_reason": selection_reason,
        "metric_families_used": selection_info["metric_families_used"],
        "metrics_computed": selection_info["metrics_computed"],
        "dropped_constant_or_nan": selection_info["dropped_constant_or_nan"],
        "ilisi_status": selection_info["ilisi_status"],
        "tie_break_order": selection_info["tie_break_order"],
        # Stage 06 is pre-annotation: no bio/label metric ran. Serializes as null.
        "label_key_used": selection_info["label_key_used"],
        "batch_family_weight": WSE_BATCH_FAMILY_WEIGHT,
        "structure_family_weight": WSE_STRUCTURE_FAMILY_WEIGHT,
        "batch_mixing_formula": BATCH_MIXING_FORMULA,
        "structure_leiden_resolution": SCIB_STRUCTURE_LEIDEN_RES,
        # Provenance: metrics were computed on a stratified subsample,
        # NOT the full cohort. A reader must not assume full-cohort metrics.
        "eval_n_cells": int(eval_adata.n_obs),
        "eval_subsampled": bool(scib_eval_subsampled),
        "eval_max_cells": SCIB_EVAL_MAX_CELLS,
        "n_cells_total": int(adata.n_obs),
        "software": get_software_versions(),
    }
    save_json(run_info, results_dir, "integration_eval_run_info")
    save_json(run_info, results_dir, "integration_selection_run_info")

    save_h5ad(adata, args.output, LOG)
    LOG.info("=== Step 06 complete ===")


if __name__ == "__main__":
    main()
