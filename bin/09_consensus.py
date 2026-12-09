"""
Step 09: Consensus cell type label assignment.

Reconciles CellTypist, popV, and marker-score annotations:
  - All three agree   -> high confidence
  - Two agree         -> medium confidence
  - None agree        -> unresolved (flagged for manual inspection)

Outputs
-------
  data/    consensus.h5ad
  figures/ consensus_umap_final.pdf/png                 (THE main atlas figure)
           consensus_umap_with_confidence.pdf/png
           consensus_sankey.pdf/png
           consensus_confusion_matrix_ct_vs_popv.pdf/png
           consensus_confusion_matrix_ct_vs_marker.pdf/png
           consensus_confusion_matrix_popv_vs_marker.pdf/png
           consensus_cell_type_proportions.pdf/png
           consensus_composition_per_sample.pdf/png
           consensus_composition_per_patient.pdf/png
           consensus_unresolved_inspection.pdf/png
  stats/   consensus_labels.csv
           consensus_summary.csv
           consensus_agreement_stats.csv
           consensus_composition_per_sample.csv
           consensus_unresolved_details.csv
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
    CELL_TYPE_ORDER,
    COARSE_CELL_TYPES,
    CELLTYPIST_COARSE_MAP,
    POPV_COARSE_MAP,
    COARSE_UNKNOWN,
    HNSCC_MARKERS,
    FIG_FULL_WIDTH_IN,
    FIG_1P5_COL_IN,
    FIG_SINGLE_COL_IN,
)
from scforge.figure_utils import (
    CONFIDENCE_PALETTE,
    HNSCC_PALETTE,
    EXTENDED_PALETTE,
    confusion_heatmap,
    despine,
    get_cell_type_colors,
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
    save_h5ad,
)

LOG = get_logger("09_consensus")


def fill_missing_labels(series: pd.Series, fill: str = "Unknown") -> pd.Series:
    """Fill NaN in a label column, robust to pandas Categorical dtype.

    Label columns arrive from upstream annotators (e.g. CellTypist) as pandas
    Categorical. `Series.fillna("Unknown")` then raises "Cannot setitem on a
    Categorical with a new category" because "Unknown" is not an existing
    category. Coerce a Categorical to object first; downstream consensus compares
    labels by value (string), not by category code, so this is also semantically
    correct. Object/string columns are filled unchanged.
    """
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.astype(object)
    return series.fillna(fill)


# ============================================================================
# CONSENSUS LOGIC
# ============================================================================

# Tokens that mean "no call" in any vocabulary.
_UNKNOWN_TOKENS = {"Unknown", "Unresolved", "nan", "NaN", "None", ""}

# Per-method fine-label -> coarse-class resolver. marker uses ScForge fine
# labels (COARSE_CELL_TYPES); celltypist uses the immune ontology
# (CELLTYPIST_COARSE_MAP); popV layers its overrides on top of the ScForge map
# (a reference-backed popV typically reuses ScForge labels).
_VOCAB_MAPS: dict[str, dict[str, str]] = {
    "celltypist": CELLTYPIST_COARSE_MAP,
    "marker": COARSE_CELL_TYPES,
    "popv": {**COARSE_CELL_TYPES, **POPV_COARSE_MAP},
}


def harmonize_label(label: object, vocab: str) -> str:
    """Map one fine label from a given annotator vocabulary to the shared
    COARSE class space. Unknown / unmapped labels collapse to COARSE_UNKNOWN.

    The consensus compares biology, not raw strings: "Epithelial
    cells" (CellTypist) and "Epithelial_Tumor" (marker) both -> "Epithelial".
    """
    if label is None or (isinstance(label, float) and pd.isna(label)):
        return COARSE_UNKNOWN
    label = str(label)
    if label in _UNKNOWN_TOKENS:
        return COARSE_UNKNOWN
    return _VOCAB_MAPS.get(vocab, {}).get(label, COARSE_UNKNOWN)


def harmonize_series(labels: pd.Series, vocab: str) -> pd.Series:
    """Vectorized harmonize_label over a Series, preserving the index."""
    return pd.Series(
        [harmonize_label(x, vocab) for x in labels.values],
        index=labels.index,
        name=f"{vocab}_coarse_harmonized",
    )


def detect_degenerate_methods(
    method_labels: dict[str, pd.Series],
    unknown_frac_threshold: float = 0.95,
) -> set[str]:
    """Identify methods that are effectively all-Unknown/all-missing.

    popV with no reference returns ALL "Unknown" (uncertainty
    1.0). Such a method must neither vote nor count against agreement, so it is
    excluded from the denominator and from dissent. A method is degenerate when
    >= `unknown_frac_threshold` of its labels are unknown/missing.

    Returns the set of degenerate method names.
    """
    degenerate: set[str] = set()
    for name, labels in method_labels.items():
        if labels is None or len(labels) == 0:
            degenerate.add(name)
            continue
        unk = sum(
            1
            for x in labels.values
            if x is None
            or (isinstance(x, float) and pd.isna(x))
            or str(x) in _UNKNOWN_TOKENS
        )
        if unk / len(labels) >= unknown_frac_threshold:
            degenerate.add(name)
    return degenerate


# Numeric confidence in [0, 1] per method (higher = more confident).
def _conf_scale(values: pd.Series, kind: str) -> np.ndarray:
    """Coerce a per-method confidence column to a comparable [0, 1]-ish score.

    celltypist_prob   : already a probability in [0, 1]            -> as-is
    popv_uncertainty  : uncertainty in [0, 1]                       -> 1 - x
    marker_score_max  : unbounded module score (can be negative)    -> bounded
                        per-cell squash v -> v/(v+1) on the non-negative part,
                        which is monotonic and dataset-INDEPENDENT (so a single
                        cell keeps its signal, unlike a within-dataset min-max).
    """
    v = pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if kind == "uncertainty":
        return 1.0 - v
    if kind == "score":
        vp = np.clip(v, 0.0, None)
        return vp / (vp + 1.0)
    return v  # already a probability


def coarse_agreement_rate(
    labels_a: pd.Series,
    labels_b: pd.Series,
    vocab_a: str,
    vocab_b: str,
) -> float:
    """Fraction of cells where two methods agree on the HARMONIZED coarse class,
    counting only cells where BOTH have a non-Unknown coarse call.
    """
    ca = harmonize_series(labels_a, vocab_a).to_numpy()
    cb = harmonize_series(labels_b, vocab_b).to_numpy()
    usable = (ca != COARSE_UNKNOWN) & (cb != COARSE_UNKNOWN)
    if usable.sum() == 0:
        return 0.0
    return float((ca[usable] == cb[usable]).mean())


def coarse_kappa_pairwise(
    method_labels: dict[str, pd.Series],
    unknown_frac_threshold: float = 0.95,
) -> dict[str, float]:
    """Cohen's kappa on the coarse harmonized labels, pairwise, EXCLUDING
    degenerate methods. Cells where either method is Unknown-coarse are dropped
    from that pair (kappa on an all-same-class column is undefined / 0).
    """
    from sklearn.metrics import cohen_kappa_score

    degenerate = detect_degenerate_methods(method_labels, unknown_frac_threshold)
    usable_methods = [m for m in method_labels if m not in degenerate]
    coarse = {m: harmonize_series(method_labels[m], m) for m in usable_methods}

    out: dict[str, float] = {}
    for i, m1 in enumerate(usable_methods):
        for m2 in usable_methods[i + 1:]:
            c1, c2 = coarse[m1].to_numpy(), coarse[m2].to_numpy()
            keep = (c1 != COARSE_UNKNOWN) & (c2 != COARSE_UNKNOWN)
            if keep.sum() == 0:
                continue
            try:
                k = cohen_kappa_score(c1[keep], c2[keep])
            except Exception:
                continue
            out[f"{m1}__vs__{m2}"] = float(0.0 if np.isnan(k) else k)
    return out


def assign_consensus(
    celltypist_labels: pd.Series,
    popv_labels: pd.Series,
    marker_labels: pd.Series,
    celltypist_conf: pd.Series | None = None,
    popv_uncertainty: pd.Series | None = None,
    marker_conf: pd.Series | None = None,
    unknown_frac_threshold: float = 0.95,
) -> pd.DataFrame:
    """Assign a consensus coarse cell-type label and a confidence tier.

    Two rules:

    Degenerate methods — (>= `unknown_frac_threshold` Unknown across
      the dataset, e.g. popV with no reference) are EXCLUDED from voting, the
      denominator, and dissent. The vote is taken only over usable methods.

    Harmonized vote — voting/agreement happen on the HARMONIZED COARSE space, so the same
      biology expressed in different vocabularies counts as agreement.

    Confidence-aware vote: per cell, each usable method's coarse class is
    weighted by its (scaled) confidence; the consensus is the class with the
    highest summed confidence. On a tie in summed confidence the higher single
    confidence wins -- i.e. confidence is at minimum the tie-breaker.

    Confidence tiers (over the number of usable, non-Unknown methods on a cell):
      all >=2 usable methods agree            -> "high"
      majority (>=2 of >=3) agree             -> "medium"
      exactly one usable voter (unopposed)    -> "single_method"
      >=2 voters but no majority (conflict)   -> "low"
      no usable call                          -> "unresolved"

    Returns a DataFrame keeping the fine per-method labels PLUS:
      consensus_coarse, consensus_label, confidence, n_methods_agree,
      n_methods_used.
    """
    n = len(celltypist_labels)
    idx = celltypist_labels.index

    method_fine = {
        "celltypist": celltypist_labels,
        "popv": popv_labels,
        "marker": marker_labels,
    }
    degenerate = detect_degenerate_methods(method_fine, unknown_frac_threshold)
    if degenerate:
        LOG.info(
            f"  Degenerate methods excluded from consensus (>="
            f"{unknown_frac_threshold:.0%} Unknown): {sorted(degenerate)}"
        )
    usable_methods = [m for m in method_fine if m not in degenerate]

    # Harmonize each usable method to coarse and scale its confidence to [0,1].
    conf_inputs = {
        "celltypist": (celltypist_conf, "prob"),
        "popv": (popv_uncertainty, "uncertainty"),
        "marker": (marker_conf, "score"),
    }
    coarse = {}
    conf = {}
    for m in usable_methods:
        coarse[m] = harmonize_series(method_fine[m], m).to_numpy()
        c_series, kind = conf_inputs[m]
        if c_series is None:
            conf[m] = np.full(n, 0.5)
        else:
            conf[m] = _conf_scale(c_series, kind)

    consensus_coarse: list[str] = []
    confidence_levels: list[str] = []
    n_agree_list: list[int] = []
    n_used_list: list[int] = []

    for i in range(n):
        # Per-cell coarse calls (drop Unknown), with confidence weights.
        votes: dict[str, float] = {}
        best_single: dict[str, float] = {}
        n_used = 0
        for m in usable_methods:
            cls = coarse[m][i]
            if cls == COARSE_UNKNOWN:
                continue
            n_used += 1
            w = float(conf[m][i])
            votes[cls] = votes.get(cls, 0.0) + w
            best_single[cls] = max(best_single.get(cls, 0.0), w)

        n_used_list.append(n_used)

        if n_used == 0:
            consensus_coarse.append("Unresolved")
            confidence_levels.append("unresolved")
            n_agree_list.append(0)
            continue

        # Confidence-aware winner: max summed confidence, tie-break on the
        # single highest-confidence call for that class.
        winner = max(votes, key=lambda c: (votes[c], best_single[c]))
        n_agree = sum(1 for m in usable_methods if coarse[m][i] == winner)
        consensus_coarse.append(winner)
        n_agree_list.append(n_agree)

        if n_agree == n_used and n_used >= 2:
            confidence_levels.append("high")
        elif n_agree >= 2:
            confidence_levels.append("medium")        # >=2 agree but not unanimous (needs >=3 voters)
        elif n_used == 1:
            confidence_levels.append("single_method")  # exactly one usable voter; no corroboration possible
        else:
            confidence_levels.append("low")            # >=2 voters but no majority agreement (genuine conflict)

    result = pd.DataFrame({
        "celltypist_label": celltypist_labels.values,
        "popv_label": popv_labels.values,
        "marker_label": marker_labels.values,
    }, index=idx)
    result["consensus_coarse"] = consensus_coarse
    # consensus_label is kept for figures: the coarse call.
    result["consensus_label"] = consensus_coarse
    result["confidence"] = confidence_levels
    result["n_methods_agree"] = n_agree_list
    result["n_methods_used"] = n_used_list
    return result


# ============================================================================
# FIGURES
# ============================================================================

def fig_consensus_umap(adata: ad.AnnData, results_dir: Path) -> None:
    """THE publication-ready atlas UMAP: colored by consensus labels."""
    if "X_umap" not in adata.obsm or "consensus_label" not in adata.obs.columns:
        return
    set_journal_style()
    umap = adata.obsm["X_umap"]
    cats = adata.obs["consensus_label"].astype("category")
    unique_cats = list(cats.cat.categories)
    colors = get_cell_type_colors(unique_cats)
    palette = dict(zip(unique_cats, colors))
    c = cats.map(palette).values

    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN * 1.8, FIG_1P5_COL_IN * 1.8))
    ax.scatter(umap[:, 0], umap[:, 1], c=c, s=0.5, alpha=0.5, rasterized=True)

    from matplotlib.patches import Patch
    patches = [Patch(color=palette[ct], label=ct) for ct in unique_cats]
    ncol = max(1, len(patches) // 25 + 1)
    ax.legend(handles=patches, fontsize=4, frameon=False,
              bbox_to_anchor=(1.01, 1), loc="upper left", ncol=ncol)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
    ax.set_title(f"HNSCC single-cell atlas (n={adata.n_obs:,} cells)", fontsize=9)
    despine(ax)
    plt.tight_layout()

    n_by_type = adata.obs["consensus_label"].value_counts().reset_index()
    n_by_type.columns = ["cell_type", "n_cells"]
    save_fig(fig, results_dir, "consensus_umap_final", data=n_by_type)


def fig_consensus_confidence_umap(adata: ad.AnnData, results_dir: Path) -> None:
    if "X_umap" not in adata.obsm or "confidence" not in adata.obs.columns:
        return
    set_journal_style()
    umap = adata.obsm["X_umap"]
    conf_colors = adata.obs["confidence"].map(CONFIDENCE_PALETTE).fillna("#7F7F7F").values

    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN * 1.5, FIG_1P5_COL_IN * 1.5))
    ax.scatter(umap[:, 0], umap[:, 1], c=conf_colors, s=0.5, alpha=0.5, rasterized=True)

    from matplotlib.patches import Patch
    patches = [Patch(color=c, label=l) for l, c in CONFIDENCE_PALETTE.items()]
    ax.legend(handles=patches, fontsize=5, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
    ax.set_title("Annotation confidence", fontsize=8)
    despine(ax)
    plt.tight_layout()
    save_fig(fig, results_dir, "consensus_umap_with_confidence")


def fig_sankey(consensus_df: pd.DataFrame, results_dir: Path) -> None:
    """Alluvial/sankey in the shared COARSE space: CT_coarse -> popV_coarse ->
    consensus_coarse. Nodes are coarse classes only (~<=9), so flow widths
    reflect biological (dis)agreement, not vocabulary mismatch."""
    set_journal_style()
    # Coarse columns (harmonized) are the comparison space; consensus_label is
    # already coarse.
    ct_col = "celltypist_coarse_h" if "celltypist_coarse_h" in consensus_df.columns else "celltypist_label"
    pv_col = "popv_coarse_h" if "popv_coarse_h" in consensus_df.columns else "popv_label"
    try:
        import plotly.graph_objects as go
        # Build alluvial nodes and links
        all_sources = list(consensus_df[ct_col].unique())
        all_middle = list(consensus_df[pv_col].unique())
        all_end = list(consensus_df["consensus_label"].unique())

        nodes = (
            [f"CT:{s}" for s in all_sources]
            + [f"PV:{m}" for m in all_middle]
            + [f"CON:{e}" for e in all_end]
        )
        node_idx = {n: i for i, n in enumerate(nodes)}

        links_src, links_tgt, links_val = [], [], []

        # CellTypist -> popV
        for (ct, pv), count in consensus_df.groupby([ct_col, pv_col]).size().items():
            links_src.append(node_idx[f"CT:{ct}"])
            links_tgt.append(node_idx[f"PV:{pv}"])
            links_val.append(count)

        # popV -> Consensus
        for (pv, con), count in consensus_df.groupby([pv_col, "consensus_label"]).size().items():
            links_src.append(node_idx[f"PV:{pv}"])
            links_tgt.append(node_idx[f"CON:{con}"])
            links_val.append(count)

        fig_go = go.Figure(go.Sankey(
            node=dict(label=nodes, pad=10, thickness=15),
            link=dict(source=links_src, target=links_tgt, value=links_val),
        ))
        fig_go.update_layout(title_text="Annotation method agreement flow", font_size=8)
        fig_dir = Path(results_dir) / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        try:
            fig_go.write_image(str(fig_dir / "consensus_sankey.pdf"))
            fig_go.write_image(str(fig_dir / "consensus_sankey.png"))
        except Exception:
            fig_go.write_html(str(fig_dir / "consensus_sankey.html"))

    except ImportError:
        # Fallback: simple matplotlib stacked bar
        LOG.warning("  plotly not available; using simplified sankey (stacked bar)")
        _fig_sankey_fallback(consensus_df, results_dir)


# method -> (raw fine label col, vocab) for coarse agreement on the fly.
_SANKEY_PAIR_SPEC = [
    ("celltypist", "popv", "CellTypist vs popV"),
    ("celltypist", "marker", "CellTypist vs Marker"),
    ("popv", "marker", "popV vs Marker"),
]
_METHOD_LABEL_COL = {
    "celltypist": "celltypist_label",
    "popv": "popv_label",
    "marker": "marker_label",
}
_METHOD_COARSE_COL = {
    "celltypist": "celltypist_coarse_h",
    "popv": "popv_coarse_h",
    "marker": "marker_coarse_h",
}


def _sankey_fallback_pair_agreement(consensus_df: pd.DataFrame) -> dict[str, float]:
    """Pairwise COARSE agreement rate for each method pair (range [0,1]).

    Computed in the shared coarse space so biologically-concordant /
    vocabulary-divergent labels (e.g. popV 'Epithelial' vs marker
    'Epithelial_Tumor') count as agreement -- NOT raw string equality across
    incompatible vocabularies (which artificially deflates the bars). Prefers
    pre-derived *_coarse_h columns; otherwise harmonizes the raw fine labels via
    the same vocab maps used by the consensus vote.
    """
    out: dict[str, float] = {}
    for m_a, m_b, title in _SANKEY_PAIR_SPEC:
        ca_h, cb_h = _METHOD_COARSE_COL[m_a], _METHOD_COARSE_COL[m_b]
        if ca_h in consensus_df.columns and cb_h in consensus_df.columns:
            ca = consensus_df[ca_h].astype(str).to_numpy()
            cb = consensus_df[cb_h].astype(str).to_numpy()
            usable = (ca != COARSE_UNKNOWN) & (cb != COARSE_UNKNOWN)
            out[title] = (
                float((ca[usable] == cb[usable]).mean()) if usable.sum() else 0.0
            )
        else:
            la, lb = _METHOD_LABEL_COL[m_a], _METHOD_LABEL_COL[m_b]
            if la in consensus_df.columns and lb in consensus_df.columns:
                out[title] = coarse_agreement_rate(
                    consensus_df[la], consensus_df[lb], vocab_a=m_a, vocab_b=m_b
                )
    return out


def _fig_sankey_fallback(consensus_df: pd.DataFrame, results_dir: Path) -> None:
    """Simplified version: grouped bar showing COARSE agreement between method
    pairs (apples-to-apples, see _sankey_fallback_pair_agreement)."""
    set_journal_style()
    agreements = _sankey_fallback_pair_agreement(consensus_df)
    if not agreements:
        return
    available = list(agreements.items())

    fig, axes = plt.subplots(1, len(available),
                             figsize=(len(available) * FIG_1P5_COL_IN, 2.5))
    if len(available) == 1:
        axes = [axes]

    n = len(consensus_df)
    for ax, (title, frac) in zip(axes, available):
        agreement = frac * 100
        n_agree = int(round(frac * n))
        ax.bar(["Agree", "Disagree"], [n_agree, n - n_agree],
               color=["#59A14F", "#E15759"], edgecolor="none")
        ax.set_title(f"{title}\n({agreement:.1f}% agree, coarse)", fontsize=6)
        ax.set_ylabel("Cells")
        despine(ax)

    plt.tight_layout()
    save_fig(fig, results_dir, "consensus_sankey")


# Raw fine-label columns -> their annotator vocabulary, for on-the-fly coarse
# harmonization inside the figure (so a confusion matrix is always coarse-vs-
# coarse even if a caller passes the raw *_label columns).
_LABEL_COL_VOCAB = {
    "celltypist_label": "celltypist",
    "popv_label": "popv",
    "marker_label": "marker",
}


def fig_confusion_matrix(
    df: pd.DataFrame, col_a: str, col_b: str, name: str, results_dir: Path
) -> None:
    if col_a not in df.columns or col_b not in df.columns:
        return
    set_journal_style()
    # A confusion matrix across two different annotator
    # vocabularies (CellTypist immune ontology vs marker ScForge-fine vs popV
    # ref ontology) can never land on the diagonal. Harmonize any recognized
    # raw fine-label column to the shared COARSE space first, so the comparison
    # is apples-to-apples. Pre-harmonized *_coarse_h columns pass through.
    df = df.copy()
    title_a, title_b = col_a, col_b
    if col_a in _LABEL_COL_VOCAB:
        df[col_a] = harmonize_series(df[col_a], _LABEL_COL_VOCAB[col_a]).values
        title_a = f"{col_a} (coarse)"
    if col_b in _LABEL_COL_VOCAB:
        df[col_b] = harmonize_series(df[col_b], _LABEL_COL_VOCAB[col_b]).values
        title_b = f"{col_b} (coarse)"

    # Keep only top N categories for readability (coarse space is ~9 classes,
    # so this truncation is effectively a no-op -- which is the desired outcome).
    top_a = df[col_a].value_counts().head(20).index.tolist()
    top_b = df[col_b].value_counts().head(20).index.tolist()
    sub = df[df[col_a].isin(top_a) & df[col_b].isin(top_b)]

    cm = pd.crosstab(sub[col_a], sub[col_b])
    n = len(cm)
    fig_size = max(3.0, n * 0.4)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    confusion_heatmap(cm, ax=ax, title=f"{title_a} vs {title_b}", normalize=True, fmt=".2f")
    plt.tight_layout()
    save_fig(fig, results_dir, name, data=cm)


def fig_cell_type_proportions(adata: ad.AnnData, results_dir: Path) -> None:
    if "consensus_label" not in adata.obs.columns:
        return
    set_journal_style()
    counts = adata.obs["consensus_label"].value_counts()
    pct = 100.0 * counts / counts.sum()
    colors = get_cell_type_colors(list(counts.index))

    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN * 1.5, 2.5))
    bars = ax.barh(range(len(pct)), pct.values, color=colors, edgecolor="none", height=0.7)
    ax.set_yticks(range(len(pct)))
    ax.set_yticklabels(pct.index, fontsize=6)
    ax.set_xlabel("% of total cells")
    ax.set_title("Consensus cell type proportions", fontsize=7)
    ax.invert_yaxis()
    despine(ax)

    for bar, val in zip(bars, pct.values):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=4)

    save_fig(fig, results_dir, "consensus_cell_type_proportions",
             data=pd.DataFrame({"pct": pct, "n_cells": counts}))


def lightweight_obs_adata(adata, obs_cols, rename=None):
    """Build an obs-only AnnData (n_obs x 0, no X/layers/.raw/obsm) carrying
    only the named obs cols, optionally renaming some.

    For figure helpers that read obs (+ obsm['X_umap'] only when separately
    supplied). At cohort scale (1.86M cells) a full ``adata.copy()`` duplicates
    the sparse X + 3 layers + .raw + obsm (~80-150 GB) just to relabel a single
    obs column; this returns a transient view that carries only the requested
    obs columns and nothing else.
    """
    cols = list(obs_cols)
    obs = adata.obs[cols].copy()
    if rename:
        obs = obs.rename(columns=rename)
    view = ad.AnnData(obs=obs)  # X None, no layers, raw None, empty obsm
    return view


def fig_composition_per_sample(adata: ad.AnnData, results_dir: Path) -> None:
    if "sample_id" not in adata.obs.columns or "consensus_label" not in adata.obs.columns:
        return
    set_journal_style()
    comp = (
        adata.obs.groupby(["sample_id", "consensus_label"])
        .size()
        .unstack(fill_value=0)
    )
    comp_pct = comp.div(comp.sum(axis=1), axis=0)
    n = len(comp_pct)
    colors = get_cell_type_colors(list(comp_pct.columns))
    palette = dict(zip(comp_pct.columns, colors))

    fig, ax = plt.subplots(figsize=(max(FIG_FULL_WIDTH_IN, n * 0.12), 2.5))
    bottom = np.zeros(n)
    for ct in comp_pct.columns:
        ax.bar(range(n), comp_pct[ct].fillna(0).values, bottom=bottom,
               color=palette.get(ct, "#7F7F7F"), label=ct, edgecolor="none", width=0.85)
        bottom += comp_pct[ct].fillna(0).values

    ax.set_xticks(range(n))
    ax.set_xticklabels(comp_pct.index, rotation=90, fontsize=4)
    ax.set_ylabel("Proportion")
    ax.set_xlabel("Sample")
    ax.set_title("Consensus cell type composition per sample", fontsize=7)
    ax.legend(frameon=False, fontsize=4, bbox_to_anchor=(1.01, 1), loc="upper left", ncol=1)
    despine(ax)
    plt.tight_layout()
    save_fig(fig, results_dir, "consensus_composition_per_sample", data=comp_pct)


def fig_unresolved_inspection(adata: ad.AnnData, results_dir: Path) -> None:
    """UMAP zoom on unresolved cells."""
    if "X_umap" not in adata.obsm or "confidence" not in adata.obs.columns:
        return
    set_journal_style()
    umap = adata.obsm["X_umap"]
    unresolved = adata.obs["confidence"] == "unresolved"
    n_unresolved = unresolved.sum()

    if n_unresolved == 0:
        LOG.info("  No unresolved cells -- skipping inspection figure")
        return

    fig, axes = plt.subplots(1, 2, figsize=(FIG_FULL_WIDTH_IN, 2.5))

    # Left: full UMAP with unresolved highlighted
    axes[0].scatter(umap[:, 0], umap[:, 1], s=0.3, alpha=0.2, color="#D0D0D0", rasterized=True)
    axes[0].scatter(umap[unresolved, 0], umap[unresolved, 1],
                    s=1.0, alpha=0.8, color="#E15759", rasterized=True)
    axes[0].set_title(f"Unresolved cells (n={n_unresolved:,})", fontsize=7)
    axes[0].set_xlabel("UMAP1"); axes[0].set_ylabel("UMAP2")
    despine(axes[0])

    # Right: unresolved cells distribution by cluster
    if "leiden_selected" in adata.obs.columns:
        unres_by_cluster = (
            adata.obs.loc[unresolved, "leiden_selected"].value_counts()
        )
        top_clusters = unres_by_cluster.head(15)
        colors = EXTENDED_PALETTE[:len(top_clusters)]
        axes[1].bar(range(len(top_clusters)), top_clusters.values, color=colors, edgecolor="none")
        axes[1].set_xticks(range(len(top_clusters)))
        axes[1].set_xticklabels([f"C{c}" for c in top_clusters.index], fontsize=6, rotation=45)
        axes[1].set_ylabel("Unresolved cells")
        axes[1].set_xlabel("Cluster")
        axes[1].set_title("Unresolved cells by cluster", fontsize=7)
        despine(axes[1])

    plt.tight_layout()
    save_fig(fig, results_dir, "consensus_unresolved_inspection")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Consensus cell type label assignment")
    parser.add_argument("--celltypist", required=True)
    parser.add_argument("--popv", required=True)
    parser.add_argument("--marker-score", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--results-dir", default=".")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    ensure_dirs(results_dir / "figures", results_dir / "stats")

    LOG.info("=== Step 09: Consensus annotation ===")

    # ------------------------------------------------------------------
    # 1. Load three annotated h5ads and merge obs
    # ------------------------------------------------------------------
    LOG.info("Loading annotated h5ads...")
    adata_ct = sc.read_h5ad(args.celltypist)
    adata_pv = sc.read_h5ad(args.popv)
    adata_mk = sc.read_h5ad(getattr(args, "marker_score"))

    # Use CellTypist h5ad as the base (it has all geometry already).
    # Rebind, do NOT copy: adata_ct is a fresh per-run load used nowhere else,
    # so mutating it in place is safe and avoids a cohort-scale full-payload
    # deep copy (~80-150 GB at 1.86M cells). The saved h5ad keeps full
    # X/layers/.raw/obsm because this object IS the loaded artifact.
    adata = adata_ct

    # Merge popV and marker columns from their respective h5ads
    for col in ["popv_label", "popv_uncertainty", "popv_coarse"]:
        if col in adata_pv.obs.columns:
            adata.obs[col] = adata_pv.obs.reindex(adata.obs_names)[col].values

    for col in ["marker_label", "marker_score_max", "marker_coarse"]:
        if col in adata_mk.obs.columns:
            adata.obs[col] = adata_mk.obs.reindex(adata.obs_names)[col].values

    # Fill missing labels with Unknown
    for col in ["celltypist_label", "popv_label", "marker_label"]:
        if col not in adata.obs.columns:
            adata.obs[col] = "Unknown"
        # categorical-safe: CellTypist labels are Categorical; plain .fillna raises
        adata.obs[col] = fill_missing_labels(adata.obs[col])

    # Per-method confidence columns (default sentinel if a method omitted them).
    # celltypist_conf is the granularity-matched assigned-class confidence written
    # by stage 08; it is the CORRECT voter weight. celltypist_prob (raw max over
    # fine classes) is retained for figures/back-compat but is NOT the weight --
    # it under-weights confidently-assigned cells whose coarse/consensus label is
    # not the single highest-prob FINE class.
    for col, default in [
        ("celltypist_prob", 0.5),
        ("celltypist_conf", None),   # fall back to celltypist_prob if absent
        ("popv_uncertainty", 1.0),   # unknown -> max uncertainty
        ("marker_score_max", 0.0),
    ]:
        if col not in adata.obs.columns:
            if col == "celltypist_conf":
                # No granularity-matched conf upstream: fall back to prob.
                adata.obs["celltypist_conf"] = adata.obs["celltypist_prob"].values
            else:
                adata.obs[col] = default

    # ------------------------------------------------------------------
    # 2. Assign consensus (drop degenerate methods; coarse-harmonized voting;
    #    confidence-aware tie-break)
    # ------------------------------------------------------------------
    method_fine = {
        "celltypist": adata.obs["celltypist_label"],
        "popv": adata.obs["popv_label"],
        "marker": adata.obs["marker_label"],
    }
    degenerate_methods = detect_degenerate_methods(method_fine)
    with Timer("Consensus assignment", LOG):
        consensus_df = assign_consensus(
            adata.obs["celltypist_label"],
            adata.obs["popv_label"],
            adata.obs["marker_label"],
            celltypist_conf=adata.obs["celltypist_conf"],
            popv_uncertainty=adata.obs["popv_uncertainty"],
            marker_conf=adata.obs["marker_score_max"],
        )

    for col in consensus_df.columns:
        adata.obs[col] = consensus_df[col].values

    # Harmonized coarse columns for APPLES-TO-APPLES cross-method comparison in
    # all side-car figures/metrics. These are derived via
    # the SAME harmonize_series used by the consensus vote, so the figures match
    # the vote. Suffixed _coarse_h to avoid clobbering the upstream stage-08
    # *_coarse columns. (Stage 08 coarsens popV labels via POPV_COARSE_MAP; the coarse label is
    # re-derived here through harmonize_series so every method uses one path.)
    adata.obs["celltypist_coarse_h"] = harmonize_series(
        adata.obs["celltypist_label"], "celltypist"
    ).values
    adata.obs["popv_coarse_h"] = harmonize_series(
        adata.obs["popv_label"], "popv"
    ).values
    adata.obs["marker_coarse_h"] = harmonize_series(
        adata.obs["marker_label"], "marker"
    ).values

    n_high = (adata.obs["confidence"] == "high").sum()
    n_med = (adata.obs["confidence"] == "medium").sum()
    n_single = (adata.obs["confidence"] == "single_method").sum()
    n_low = (adata.obs["confidence"] == "low").sum()
    n_unres = (adata.obs["confidence"] == "unresolved").sum()
    LOG.info(
        f"  Confidence breakdown: high={n_high:,}, medium={n_med:,}, "
        f"single_method={n_single:,}, low={n_low:,}, unresolved={n_unres:,}"
    )

    # ------------------------------------------------------------------
    # 3. Figures
    # ------------------------------------------------------------------
    with Timer("Consensus figures", LOG):
        fig_consensus_umap(adata, results_dir)
        fig_consensus_confidence_umap(adata, results_dir)
        # Sankey + confusion matrices operate in the shared COARSE space so the
        # flows/diagonal reflect biological (dis)agreement, not vocabulary
        # mismatch between the three annotator ontologies.
        fig_sankey(adata.obs[["celltypist_coarse_h", "popv_coarse_h",
                              "marker_coarse_h", "consensus_label"]],
                   results_dir)
        fig_confusion_matrix(adata.obs, "celltypist_coarse_h", "popv_coarse_h",
                             "consensus_confusion_matrix_ct_vs_popv", results_dir)
        fig_confusion_matrix(adata.obs, "celltypist_coarse_h", "marker_coarse_h",
                             "consensus_confusion_matrix_ct_vs_marker", results_dir)
        fig_confusion_matrix(adata.obs, "popv_coarse_h", "marker_coarse_h",
                             "consensus_confusion_matrix_popv_vs_marker", results_dir)
        fig_cell_type_proportions(adata, results_dir)
        fig_composition_per_sample(adata, results_dir)
        fig_unresolved_inspection(adata, results_dir)

    # Patient-level (if patient metadata exists)
    if "patient_id" in adata.obs.columns:
        patient_view = lightweight_obs_adata(
            adata,
            obs_cols=["patient_id", "consensus_label"],
            rename={"patient_id": "sample_id"},
        )
        fig_composition_per_sample(patient_view, results_dir)

    # ------------------------------------------------------------------
    # 4. Statistics
    # ------------------------------------------------------------------
    labels_df = adata.obs[[
        "celltypist_label", "popv_label", "marker_label",
        "consensus_label", "consensus_coarse", "confidence",
        "n_methods_agree", "n_methods_used",
    ]].copy()
    if "leiden_selected" in adata.obs.columns:
        labels_df["leiden_cluster"] = adata.obs["leiden_selected"]
    save_stats(labels_df, results_dir, "consensus_labels")

    summary_rows = []
    for ct, group in adata.obs.groupby("consensus_label"):
        summary_rows.append({
            "cell_type": ct,
            "n_cells": len(group),
            "pct_total": 100.0 * len(group) / adata.n_obs,
            # Self-describing: this is the mean COUNT of agreeing methods (1-3),
            # not a [0,1] confidence.
            "mean_n_methods_agree": group["n_methods_agree"].mean(),
            "n_high": (group["confidence"] == "high").sum(),
            "n_medium": (group["confidence"] == "medium").sum(),
            "n_single_method": (group["confidence"] == "single_method").sum(),
            "n_low": (group["confidence"] == "low").sum(),
            "n_unresolved": (group["confidence"] == "unresolved").sum(),
        })
    save_stats(pd.DataFrame(summary_rows).set_index("cell_type"), results_dir, "consensus_summary")

    # Pairwise agreement stats: agreement and Cohen's kappa are computed
    # on the HARMONIZED COARSE space (so different vocabularies expressing the
    # same biology count as agreement). Pairs involving a degenerate
    # method are dropped. The raw-string agreement is reported alongside.
    method_fine_cols = {
        "celltypist": "celltypist_label",
        "popv": "popv_label",
        "marker": "marker_label",
    }
    coarse_kappas = coarse_kappa_pairwise(method_fine)
    agree_rows = []
    method_pairs = [("celltypist", "marker"), ("celltypist", "popv"), ("popv", "marker")]
    for m_a, m_b in method_pairs:
        col_a, col_b = method_fine_cols[m_a], method_fine_cols[m_b]
        if col_a not in adata.obs or col_b not in adata.obs:
            continue
        excluded = m_a in degenerate_methods or m_b in degenerate_methods
        raw_agree = (adata.obs[col_a].astype(str) == adata.obs[col_b].astype(str)).mean()
        coarse_agree = coarse_agreement_rate(
            adata.obs[col_a], adata.obs[col_b], vocab_a=m_a, vocab_b=m_b
        )
        kappa_key = f"{m_a}__vs__{m_b}"
        agree_rows.append({
            "method_pair": f"{m_a} vs {m_b}",
            "coarse_agreement_rate": round(coarse_agree, 4),
            "coarse_cohen_kappa": (
                round(coarse_kappas[kappa_key], 4) if kappa_key in coarse_kappas else None
            ),
            # Cross-vocabulary raw string equality -- a DIAGNOSTIC only, NOT a
            # quality metric (it conflates vocabulary mismatch with real
            # disagreement). coarse_agreement_rate above is the headline number.
            "raw_string_agreement_rate_DIAGNOSTIC": round(raw_agree, 4),
            "degenerate_excluded": excluded,
        })
    if agree_rows:
        save_stats(
            pd.DataFrame(agree_rows).set_index("method_pair"),
            results_dir, "consensus_agreement_stats",
        )
        for r in agree_rows:
            LOG.info(
                f"  {r['method_pair']}: coarse_agree={r['coarse_agreement_rate']} "
                f"(raw_string_diag={r['raw_string_agreement_rate_DIAGNOSTIC']}), "
                f"coarse_kappa={r['coarse_cohen_kappa']}"
                + (" [DEGENERATE-EXCLUDED]" if r["degenerate_excluded"] else "")
            )

    # Composition per sample
    if "sample_id" in adata.obs.columns:
        comp = (
            adata.obs.groupby(["sample_id", "consensus_label"])
            .size()
            .unstack(fill_value=0)
        )
        save_stats(comp, results_dir, "consensus_composition_per_sample")

    # Unresolved cell details
    unresolved_mask = adata.obs["confidence"] == "unresolved"
    if unresolved_mask.sum() > 0:
        unres_df = adata.obs.loc[unresolved_mask, [
            "celltypist_label", "popv_label", "marker_label",
            "consensus_label", "leiden_selected",
        ] if "leiden_selected" in adata.obs.columns else [
            "celltypist_label", "popv_label", "marker_label", "consensus_label",
        ]].copy()
        save_stats(unres_df, results_dir, "consensus_unresolved_details")

    # Final h5ad
    save_json({
        "n_cells": adata.n_obs,
        "n_cell_types": adata.obs["consensus_label"].nunique(),
        "degenerate_methods_excluded": sorted(degenerate_methods),
        "confidence_breakdown": {
            "high": int(n_high),
            "medium": int(n_med),
            "single_method": int(n_single),
            "low": int(n_low),
            "unresolved": int(n_unres),
        },
        "coarse_cohen_kappa": {k: round(v, 4) for k, v in coarse_kappas.items()},
        "software": get_software_versions(),
    }, results_dir, "consensus_run_info")

    save_h5ad(adata, args.output, LOG)
    LOG.info("=== Step 09 complete ===")


if __name__ == "__main__":
    main()
