"""Step 06b: REPORT-ONLY full Theis scIB integration benchmark (post-annotation).

This step runs AFTER consensus
annotation (09) and computes the FULL Theis scIB panel against the first real
biological label in the DAG (``consensus_coarse``) for EVERY embedding present
in ``obsm`` (``X_harmony`` / ``X_scVI`` / ``X_scANVI``), on a stratified
subsample (cap ~100k). It then derives a ``weighted_score`` per embedding and
checks whether the benchmark's argmax AGREES with the method that stage 06
already selected (``scib_selected_method.txt``).

It is strictly REPORT-ONLY:
  * Emits ONLY ``stats/*.csv``, ``stats/*.json`` and ``figures/*``.
  * NEVER writes an h5ad. NEVER writes the frozen integrated embedding back to
    obsm. Cannot mutate the pipeline data object.
  * On disagreement it FLAGS only (``selection_agrees_with_benchmark=false``);
    it does NOT re-pick, because re-picking would require re-running 07-09.

Robustness:
  * Takes ALL params via CLI -- it never reads the shared config module.
  * Guards ``scib_metrics`` imports and EVERY metric call: a missing dep or a
    failed metric is logged and skipped (recorded as NaN), never a crash.
  * Excludes the ``consensus_coarse == "Unknown"`` artifact bucket from bio
    scoring; records ``n_unknown_excluded``.

Panel (scib_metrics, JAX package -- NOT Theis ``scib``):
  bio   : NMI, ARI, ASW_label, isolated_label_silhouette, cLISI
  batch : ASW_batch, graph_connectivity(label_key=consensus_coarse), iLISI

CLI
---
  --input <consensus.h5ad>
  --batch-key <key>                  (e.g. sample_id)
  --label-key <consensus_coarse>
  --selected-method-file <path to 06's scib_selected_method.txt>
  --results-dir <dir>
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

# figure_utils/utils are pure local helpers (no config import); allowed.
from scforge.figure_utils import (  # noqa: E402
    EXTENDED_PALETTE,
    despine,
    save_fig,
    save_json,
    save_stats,
    set_journal_style,
)
from scforge.utils import ensure_dirs, get_logger, get_software_versions  # noqa: E402

LOG = get_logger("06b_integration_benchmark")

# These params are intentionally NOT taken from config.py -- 06b is fully
# CLI-parameterised so the parent wires them. The defaults below are only used
# when a value is genuinely fixed by the method definition.
SCIB_EVAL_MAX_CELLS_DEFAULT = 100_000
RANDOM_SEED = 42
NEIGHBORS_K = 90  # scib_metrics graph metrics prefer a larger neighbourhood
UNKNOWN_LABEL = "Unknown"

EMBEDDING_CANDIDATES = ("X_harmony", "X_scVI", "X_scANVI")

# Weighted_score family weights (Theis convention: 0.6 bio / 0.4 batch).
BIO_FAMILY_WEIGHT = 0.6
BATCH_FAMILY_WEIGHT = 0.4

# scib_metrics import guard -- a missing dep must NEVER crash 06b.
try:  # pragma: no cover - import-availability branch
    import scib_metrics as _scib_metrics
    from scib_metrics.nearest_neighbors import NeighborsResults as _NeighborsResults
    _SCIB_METRICS_AVAILABLE = True
except Exception as _scib_exc:  # pragma: no cover
    _scib_metrics = None
    _NeighborsResults = None
    _SCIB_METRICS_AVAILABLE = False
    logging.getLogger("06b_integration_benchmark").warning(
        f"scib_metrics unavailable; bio/batch panel will be all-NaN: {_scib_exc}"
    )


# Indirection wrappers so individual metrics can be monkeypatched/guarded
# independently and a failure in one never aborts the panel.

def _graph_connectivity(neighbors, labels):
    return float(_scib_metrics.graph_connectivity(neighbors, labels))


def _ilisi(neighbors, batches):
    return float(_scib_metrics.ilisi_knn(neighbors, batches))


def _clisi(neighbors, labels):
    return float(_scib_metrics.clisi_knn(neighbors, labels))


def _nmi_ari(neighbors, labels):
    d = _scib_metrics.nmi_ari_cluster_labels_leiden(
        neighbors, labels, seed=RANDOM_SEED
    )
    return float(d["nmi"]), float(d["ari"])


def _silhouette_label(X, labels):
    return float(_scib_metrics.silhouette_label(X, labels))


def _silhouette_batch(X, labels, batch):
    return float(_scib_metrics.silhouette_batch(X, labels, batch))


def _isolated_labels(X, labels, batch):
    return float(_scib_metrics.isolated_labels(X, labels, batch))


# ============================================================================
# STRATIFIED SUBSAMPLE  (the logic of 06_integration_eval._eval_subsample, copied
# rather than imported)
# ============================================================================

def eval_subsample(
    adata: ad.AnnData,
    embedding_keys: list[str],
    batch_key: str,
    label_key: str | None,
    max_cells: int,
    seed: int,
) -> ad.AnnData:
    """Build a LIGHTWEIGHT AnnData carrying only the requested embeddings +
    the batch/label obs columns, subsampled stratified-by-batch so every sample
    contributes at least one cell. When ``n_obs <= max_cells`` all cells are
    kept. (Logic mirrors 06_integration_eval._eval_subsample.)"""
    n = adata.n_obs
    if n <= max_cells:
        idx = np.arange(n)
    else:
        rng = np.random.default_rng(seed)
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
        X=np.zeros((len(idx), 1), dtype="float32"),
        obs=adata.obs.iloc[idx][obs_cols].copy(),
    )
    for k in embedding_keys:
        if k in adata.obsm:
            sub.obsm[k] = np.asarray(adata.obsm[k])[idx]
    return sub


# ============================================================================
# FULL Theis scIB PANEL (every metric individually guarded)
# ============================================================================

def _neighbors_for(embedding: np.ndarray, k: int) -> "object | None":
    """Build a scib_metrics NeighborsResults for the graph-based metrics. Returns
    None if scib_metrics is unavailable or kNN construction fails."""
    if not _SCIB_METRICS_AVAILABLE:
        return None
    try:
        from sklearn.neighbors import NearestNeighbors

        embedding = np.asarray(embedding, dtype="float32")
        n = embedding.shape[0]
        k_eff = int(min(k, max(2, n - 1)))
        nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(embedding)
        dist, idx = nn.kneighbors(embedding)
        return _NeighborsResults(indices=idx, distances=dist)
    except Exception as exc:  # pragma: no cover - defensive
        LOG.warning(f"  kNN construction failed; graph metrics skipped: {exc}")
        return None


def _safe(name: str, fn):
    """Call a metric; log+return NaN on any failure (never crash)."""
    try:
        v = fn()
        return float(v) if np.isfinite(v) else float("nan")
    except Exception as exc:
        LOG.warning(f"  metric '{name}' failed; recorded NaN: {exc}")
        return float("nan")


def compute_scib_panel(
    adata: ad.AnnData,
    batch_key: str,
    label_key: str,
    embedding_keys: list[str],
    results_dir: "str | Path",
    *,
    k: int = NEIGHBORS_K,
) -> pd.DataFrame:
    """Compute the full Theis scIB bio+batch panel for every embedding in
    ``embedding_keys`` against ``label_key`` (the biological label) and
    ``batch_key``.

    Bio metrics exclude ``label_key == "Unknown"`` cells. Returns a
    DataFrame indexed by embedding key with one column per metric (NaN where a
    metric was unavailable or failed). ``df.attrs`` records bio/batch column
    membership + ``n_unknown_excluded`` + ``label_key`` for provenance.
    """
    bio_cols = ["NMI", "ARI", "ASW_label", "isolated_label_silhouette", "cLISI"]
    batch_cols = ["ASW_batch", "graph_connectivity", "iLISI"]

    full_batch = pd.Categorical(adata.obs[batch_key]).codes

    # Bio scoring excludes the Unknown artifact bucket.
    label_str = adata.obs[label_key].astype(str).to_numpy()
    bio_mask = label_str != UNKNOWN_LABEL
    n_unknown = int((~bio_mask).sum())
    label_codes_bio = pd.Categorical(label_str[bio_mask]).codes
    batch_codes_bio = full_batch[bio_mask]

    rows: dict[str, dict[str, float]] = {}
    for emb_key in embedding_keys:
        if emb_key not in adata.obsm:
            continue
        LOG.info(f"  scIB panel: {emb_key}")
        E_full = np.asarray(adata.obsm[emb_key], dtype="float32")
        E_bio = E_full[bio_mask]
        row: dict[str, float] = {c: float("nan") for c in bio_cols + batch_cols}

        if not _SCIB_METRICS_AVAILABLE:
            rows[emb_key] = row
            continue

        # ---- batch family (uses ALL cells + batch_key) --------------------
        nbrs_full = _neighbors_for(E_full, k)
        row["ASW_batch"] = _safe(
            "ASW_batch",
            lambda: _silhouette_batch(
                E_full, pd.Categorical(adata.obs[label_key]).codes, full_batch
            ),
        )
        if nbrs_full is not None:
            # graph_connectivity is a BATCH-family metric but is grouped by the
            # biological LABEL (consensus_coarse), NOT the batch key. This is the
            # whole point of running it post-annotation -- it measures whether
            # each cell type forms a connected component.
            row["graph_connectivity"] = _safe(
                "graph_connectivity",
                lambda: _graph_connectivity(
                    nbrs_full, pd.Categorical(adata.obs[label_key]).codes
                ),
            )
            row["iLISI"] = _safe("iLISI", lambda: _ilisi(nbrs_full, full_batch))

        # ---- bio family (excludes Unknown) --------------------------------
        if label_codes_bio is not None and np.unique(label_codes_bio).size >= 2:
            nbrs_bio = _neighbors_for(E_bio, k)
            if nbrs_bio is not None:
                nmi, ari = _safe_pair("NMI/ARI", lambda: _nmi_ari(nbrs_bio, label_codes_bio))
                row["NMI"], row["ARI"] = nmi, ari
                row["cLISI"] = _safe("cLISI", lambda: _clisi(nbrs_bio, label_codes_bio))
            row["ASW_label"] = _safe(
                "ASW_label", lambda: _silhouette_label(E_bio, label_codes_bio)
            )
            row["isolated_label_silhouette"] = _safe(
                "isolated_label_silhouette",
                lambda: _isolated_labels(E_bio, label_codes_bio, batch_codes_bio),
            )
        rows[emb_key] = row

    df = pd.DataFrame.from_dict(rows, orient="index", columns=bio_cols + batch_cols)
    df.index.name = "embedding"
    df.attrs["bio_cols"] = bio_cols
    df.attrs["batch_cols"] = batch_cols
    df.attrs["n_unknown_excluded"] = n_unknown
    df.attrs["label_key"] = label_key
    df.attrs["batch_key"] = batch_key
    return df


def _safe_pair(name: str, fn):
    """Like _safe but for a (a, b) tuple-returning metric."""
    try:
        a, b = fn()
        a = float(a) if np.isfinite(a) else float("nan")
        b = float(b) if np.isfinite(b) else float("nan")
        return a, b
    except Exception as exc:
        LOG.warning(f"  metric '{name}' failed; recorded NaN: {exc}")
        return float("nan"), float("nan")


# ============================================================================
# WEIGHTED SCORE (Theis 0.6 bio / 0.4 batch over min-max normalised metrics)
# ============================================================================

def weighted_score(panel: pd.DataFrame) -> dict[str, float]:
    """Theis-style weighted_score per embedding.

    1. min-max normalise each metric column across embeddings (drop all-NaN /
       constant columns -- they carry no ranking signal).
    2. bio_score   = mean of surviving normalised bio columns.
       batch_score = mean of surviving normalised batch columns.
    3. weighted = 0.6*bio + 0.4*batch when both families survive; else the
       single surviving family; else NaN.
    Returns ``{embedding: score}``.
    """
    bio_cols = list(panel.attrs.get("bio_cols", []))
    batch_cols = list(panel.attrs.get("batch_cols", []))

    norm = pd.DataFrame(index=panel.index)
    surviving_bio, surviving_batch = [], []
    for col in panel.columns:
        series = pd.to_numeric(panel[col], errors="coerce")
        finite = series.dropna()
        rng = (finite.max() - finite.min()) if len(finite) else 0.0
        if len(finite) == 0 or not np.isfinite(rng) or rng <= 0:
            continue
        norm[col] = (series - finite.min()) / rng
        if col in bio_cols:
            surviving_bio.append(col)
        elif col in batch_cols:
            surviving_batch.append(col)

    bio_score = norm[surviving_bio].mean(axis=1) if surviving_bio else None
    batch_score = norm[surviving_batch].mean(axis=1) if surviving_batch else None

    if bio_score is not None and batch_score is not None:
        overall = BIO_FAMILY_WEIGHT * bio_score + BATCH_FAMILY_WEIGHT * batch_score
    elif bio_score is not None:
        overall = bio_score
    elif batch_score is not None:
        overall = batch_score
    else:
        overall = pd.Series(np.nan, index=panel.index)

    return {str(k): float(v) for k, v in overall.items()}


# ============================================================================
# FIGURES
# ============================================================================

def fig_benchmark_bar(panel: pd.DataFrame, ws: dict[str, float],
                      results_dir: "str | Path") -> None:
    set_journal_style()
    metric_cols = [c for c in panel.columns if panel[c].notna().any()]
    if not metric_cols or len(panel) == 0:
        return
    n_methods = len(panel)
    width = 0.8 / max(1, n_methods)
    colors = EXTENDED_PALETTE[:n_methods]
    fig, ax = plt.subplots(figsize=(8.0, 2.6))
    x = np.arange(len(metric_cols))
    for i, (m, color) in enumerate(zip(panel.index, colors)):
        offset = (i - n_methods / 2 + 0.5) * width
        vals = [panel.loc[m, c] for c in metric_cols]
        ax.bar(x + offset, vals, width=width, color=color, label=str(m),
               edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_cols, rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("scIB metric")
    ax.legend(frameon=False, fontsize=5)
    ax.set_title("06b full scIB benchmark (post-annotation)", fontsize=7)
    despine(ax)
    save_fig(fig, results_dir, "scib_benchmark_bar", data=panel[metric_cols])


def fig_benchmark_radar(panel: pd.DataFrame, results_dir: "str | Path") -> None:
    set_journal_style()
    metric_cols = [c for c in panel.columns if panel[c].notna().any()]
    if len(metric_cols) < 3 or len(panel) == 0:
        return
    norm = panel[metric_cols].copy()
    for col in metric_cols:
        rng = norm[col].max() - norm[col].min()
        norm[col] = (norm[col] - norm[col].min()) / rng if rng > 0 else 0.5
    angles = np.linspace(0, 2 * np.pi, len(metric_cols), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(4.0, 4.0), subplot_kw=dict(polar=True))
    colors = EXTENDED_PALETTE[: len(panel)]
    for m, color in zip(norm.index, colors):
        vals = norm.loc[m, metric_cols].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, "o-", linewidth=1.0, color=color, markersize=3,
                label=str(m))
        ax.fill(angles, vals, alpha=0.1, color=color)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_cols, size=5)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), frameon=False, fontsize=5)
    ax.set_title("06b scIB benchmark\n(normalized)", fontsize=7, pad=15)
    save_fig(fig, results_dir, "scib_benchmark_radar", data=norm)


# ============================================================================
# MAIN
# ============================================================================

def _read_selected_method(path: "str | Path") -> "str | None":
    try:
        txt = Path(path).read_text().strip()
        return txt.splitlines()[0].strip() if txt else None
    except Exception as exc:
        LOG.warning(f"  could not read selected-method file '{path}': {exc}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="06b report-only full scIB integration benchmark"
    )
    parser.add_argument("--input", required=True,
                        help="consensus.h5ad (carries X_harmony/X_scVI/X_scANVI + consensus_coarse)")
    parser.add_argument("--batch-key", required=True)
    parser.add_argument("--label-key", required=True,
                        help="biological label key (e.g. consensus_coarse)")
    parser.add_argument("--selected-method-file", required=True,
                        help="path to 06's stats/scib_selected_method.txt")
    parser.add_argument("--results-dir", default=".")
    parser.add_argument("--max-cells", type=int, default=SCIB_EVAL_MAX_CELLS_DEFAULT)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    ensure_dirs(results_dir / "figures", results_dir / "stats")

    LOG.info("=== Step 06b: report-only scIB integration benchmark ===")
    adata = sc.read_h5ad(args.input)

    if args.label_key not in adata.obs.columns:
        LOG.warning(
            f"  label-key '{args.label_key}' absent from obs; benchmark cannot "
            "score bio metrics. Writing degenerate run_info."
        )

    available = [e for e in EMBEDDING_CANDIDATES if e in adata.obsm]
    LOG.info(f"  Embeddings present: {available}")

    selected_method = _read_selected_method(args.selected_method_file)
    LOG.info(f"  Stage-06 selected method: {selected_method}")

    if not available or args.label_key not in adata.obs.columns:
        run_info = {
            "label_key": args.label_key,
            "batch_key": args.batch_key,
            "embeddings_benchmarked": available,
            "selected_method": selected_method,
            "benchmark_best": None,
            "selection_agrees_with_benchmark": None,
            "weighted_scores": {},
            "scib_metrics_available": _SCIB_METRICS_AVAILABLE,
            "degenerate_reason": (
                "no embeddings" if not available else "label_key absent"
            ),
            "software": get_software_versions(),
        }
        save_json(run_info, results_dir, "integration_benchmark_run_info")
        LOG.info("=== Step 06b complete (degenerate) ===")
        return

    # Stratified subsample (cap ~100k); mirror 06's logic.
    sub = eval_subsample(
        adata, embedding_keys=available, batch_key=args.batch_key,
        label_key=args.label_key, max_cells=args.max_cells, seed=RANDOM_SEED,
    )
    subsampled = sub.n_obs < adata.n_obs
    LOG.info(
        f"  Benchmark on {sub.n_obs:,} cells (subsampled={subsampled}; "
        f"full cohort={adata.n_obs:,})"
    )

    panel = compute_scib_panel(
        sub, batch_key=args.batch_key, label_key=args.label_key,
        embedding_keys=available, results_dir=results_dir,
    )
    ws = weighted_score(panel)

    # Benchmark's preferred embedding (argmax of weighted_score over finite).
    finite_ws = {k: v for k, v in ws.items() if np.isfinite(v)}
    benchmark_best = (
        max(finite_ws, key=finite_ws.get) if finite_ws else None
    )

    # REPORT-ONLY: does the benchmark argmax AGREE with stage-06's pick?
    # FLAG only -- never re-pick. Normalize the naming convention: 06 writes the
    # SHORT method name ('scVI'), 06b keys are X-prefixed obsm keys ('X_scVI') —
    # strip the 'X_' prefix + casefold both sides so the comparison is meaningful.
    def _norm_method(m):
        if m is None:
            return None
        s = str(m).strip()
        s = s[2:] if s.lower().startswith("x_") else s
        return s.casefold()
    if benchmark_best is None or selected_method is None:
        agrees = None
    else:
        agrees = bool(_norm_method(benchmark_best) == _norm_method(selected_method))
    if agrees is False:
        LOG.warning(
            f"  selection_agrees_with_benchmark=FALSE: stage-06 picked "
            f"'{selected_method}' but 06b benchmark argmax is '{benchmark_best}'. "
            "FLAG ONLY -- not re-picking (would require re-running 07-09)."
        )

    # ---- figures -------------------------------------------------------
    fig_benchmark_bar(panel, ws, results_dir)
    fig_benchmark_radar(panel, results_dir)

    # ---- stats ---------------------------------------------------------
    save_stats(panel, results_dir, "scib_benchmark_metrics_wide")
    overall_df = pd.DataFrame(
        {"weighted_score": pd.Series(ws)}
    ).sort_values("weighted_score", ascending=False)
    overall_df.index.name = "embedding"
    save_stats(overall_df, results_dir, "scib_benchmark_overall_score")

    run_info = {
        "label_key": args.label_key,
        "batch_key": args.batch_key,
        "embeddings_benchmarked": available,
        "selected_method": selected_method,
        "benchmark_best": benchmark_best,
        "selection_agrees_with_benchmark": agrees,
        "weighted_scores": ws,
        "bio_metrics": list(panel.attrs.get("bio_cols", [])),
        "batch_metrics": list(panel.attrs.get("batch_cols", [])),
        "bio_family_weight": BIO_FAMILY_WEIGHT,
        "batch_family_weight": BATCH_FAMILY_WEIGHT,
        "n_unknown_excluded": int(panel.attrs.get("n_unknown_excluded", 0)),
        "scib_metrics_available": _SCIB_METRICS_AVAILABLE,
        "report_only": True,
        "eval_n_cells": int(sub.n_obs),
        "eval_subsampled": bool(subsampled),
        "n_cells_total": int(adata.n_obs),
        "software": get_software_versions(),
    }
    save_json(run_info, results_dir, "integration_benchmark_run_info")
    LOG.info(
        f"  benchmark_best={benchmark_best}  selected={selected_method}  "
        f"agrees={agrees}"
    )
    LOG.info("=== Step 06b complete (report-only; no h5ad written) ===")


if __name__ == "__main__":
    main()
