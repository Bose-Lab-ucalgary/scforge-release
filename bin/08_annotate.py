"""
Step 08: Cell type annotation using one of three methods.

This script is called three times in parallel (one per method):
  --method celltypist   : logistic regression classifiers (reference-based)
  --method popv         : ensemble of 8+ methods (reference-based)
  --method marker_score : canonical HNSCC marker gene scoring (knowledge-based)

Outputs (per method, in respective subdirectory)
-------
  data/    <method>_annotated.h5ad
  figures/ annotation_umap_<method>.pdf/png
           annotation_dotplot_markers.pdf/png       (marker_score only)
           annotation_heatmap_top_markers.pdf/png   (marker_score only)
           annotation_marker_feature_plots.pdf/png  (all methods)
           annotation_<method>_confidence.pdf/png
           annotation_popv_method_agreement.pdf/png (popv only)
           annotation_cell_type_proportions_per_sample.pdf/png
  stats/   annotation_<method>_predictions.csv
           annotation_de_markers_per_cluster.csv    (marker_score only)
           annotation_method_summary.csv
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
from scipy.sparse import issparse

from scforge.config import (
    BATCH_KEY,
    CELLTYPIST_COARSE_MAP,
    POPV_COARSE_MAP,
    CELLTYPIST_MODELS,
    CELLTYPIST_PROB_THRESHOLD,
    CELL_TYPE_ORDER,
    COARSE_CELL_TYPES,
    COARSE_UNKNOWN,
    HNSCC_MARKERS,
    IMMUNE_COARSE_TYPES,
    RANDOM_SEED,
    S_PHASE_GENES,
    G2M_PHASE_GENES,
    STATE_SIGNATURES,
    FIG_FULL_WIDTH_IN,
    FIG_1P5_COL_IN,
    FIG_SINGLE_COL_IN,
)
from scforge.figure_utils import (
    COARSE_PALETTE,
    EXTENDED_PALETTE,
    HNSCC_PALETTE,
    despine,
    get_cell_type_colors,
    save_fig,
    save_json,
    save_stats,
    set_journal_style,
    stacked_bar,
)
from scforge.utils import Timer, ensure_dirs, get_logger, get_software_versions, save_h5ad

LOG = get_logger("08_annotate")


# ============================================================================
# COHORT-SCALE MEMORY HELPER
# ============================================================================

def _build_counts_adata(
    adata: ad.AnnData,
    lognorm: bool = False,
    var_mask: "np.ndarray | None" = None,
    obs_cols: "list[str] | None" = None,
) -> ad.AnnData:
    """Build a LIGHTWEIGHT AnnData carrying ONLY the counts a stage needs.

    At cohort scale (1.86M cells) a full ``adata.copy()`` duplicates X +
    layers['counts'] + .raw + .obsm (tens-to-hundreds of GB) and OOM-kills the
    host (exit 137). Every annotation stage (CellTypist, popV, marker scoring)
    only needs the raw counts (and the obs it reads), so we build a fresh
    AnnData from the counts source alone — never carrying X (when a counts layer
    exists), the extra layers, .raw, .obsm or .obsp.

    Parameters
    ----------
    adata
        The full cohort object (read-only here).
    lognorm
        If True, return log1p(CP10k)-normalized expression in X (marker scoring).
        If False (default), return RAW INTEGER counts in X AND in
        ``layers['counts']`` (CellTypist / popV need raw counts; popV reads the
        ``counts`` layer explicitly).
    var_mask
        Optional boolean mask over ``adata.var_names`` to subset genes (e.g. just
        the marker genes) — keeps the light object even smaller.
    obs_cols
        Obs columns to carry. ``None`` carries the full obs (it is small relative
        to X; cheap to reference). An explicit (possibly empty) list carries only
        those columns.

    The returned object preserves ``obs_names`` and ``var_names`` so downstream
    joins by cell name / gene name are exact.
    """
    import scipy.sparse as _sp

    counts_layer = "counts" if "counts" in adata.layers else None
    src = adata.layers[counts_layer] if counts_layer else adata.X

    if var_mask is not None:
        src = src[:, var_mask]
        var_names = adata.var_names[var_mask]
    else:
        var_names = adata.var_names

    # Materialize a standalone matrix (a slice/view would still pin the parent's
    # buffers; .copy() here copies ONLY the counts, not X+layers+raw+obsm).
    X = src.copy() if _sp.issparse(src) else np.asarray(src).copy()

    if obs_cols is None:
        obs = adata.obs.copy()
    else:
        present = [c for c in obs_cols if c in adata.obs.columns]
        obs = adata.obs[present].copy()

    light = ad.AnnData(
        X=X,
        obs=obs,
        var=pd.DataFrame(index=pd.Index(var_names, name=adata.var_names.name)),
    )
    light.obs_names = adata.obs_names
    light.var_names = var_names

    if lognorm:
        sc.pp.normalize_total(light, target_sum=1e4)
        sc.pp.log1p(light)
    else:
        # Raw integer counts: expose them in the `counts` layer too (popV reads it).
        light.layers["counts"] = light.X.copy() if _sp.issparse(light.X) else light.X.copy()

    return light


# ============================================================================
# HARDENING HELPERS (probability gating, majority voting, compartment
# restriction, empirical marker cutoff). Pure functions kept small and
# side-effect-free so they can be unit-tested without running the models.
# ============================================================================

def build_celltypist_call_kwargs(majority_voting: bool = True) -> dict:
    """Keyword args for every ``celltypist.annotate`` call.

    ``majority_voting=True`` is CellTypist's recommended high-accuracy mode: it
    over-clusters the query and refines per-cell calls within each local
    subcluster. BUT at cohort scale (1.6M cells) MV triggers a fresh internal
    Leiden(res=30) that costs hours — so the LITE 2nd-voter path passes
    ``majority_voting=False`` for cheap per-cell LR inference (minutes). With MV
    off there is no majority_voting column; select_primary_label_column falls
    back to predicted_labels.
    """
    return {"majority_voting": majority_voting}


def select_primary_label_column(pred_df: pd.DataFrame) -> str:
    """Pick the CellTypist column to use as the primary label.

    Prefer the ``majority_voting`` column (refined labels); fall back to the
    raw ``predicted_labels`` column, then the first column.
    """
    cols = list(pred_df.columns)
    for c in cols:
        if "majority_voting" in c.lower():
            return c
    for c in cols:
        if "predicted_labels" in c.lower() or "predicted" in c.lower():
            return c
    return cols[0]


def gate_low_confidence_labels(
    labels: pd.Series,
    probs: pd.Series,
    threshold: float = CELLTYPIST_PROB_THRESHOLD,
    unknown: str = COARSE_UNKNOWN,
) -> pd.Series:
    """Relabel cells whose probability is below ``threshold`` as ``unknown``.

    The numeric probability is NEVER modified here (it is retained verbatim in
    obs); only the categorical label is gated. Returns a new Series.
    """
    labels = pd.Series(labels).copy()
    probs = pd.to_numeric(pd.Series(probs), errors="coerce")
    low = probs.to_numpy() < float(threshold)
    labels = labels.astype(object)
    labels.iloc[low] = unknown
    return labels


def celltypist_coarse_labels(labels: pd.Series) -> pd.Series:
    """Map CellTypist fine labels to the shared coarse space.

    Two label vocabularies can arrive here:
      * built-in immune-ontology fine labels (e.g. "Regulatory T cells",
        "Epithelial cells") -> mapped via ``CELLTYPIST_COARSE_MAP`` (the
        immune-ontology-keyed map, matching 09_consensus). Using the ScForge-keyed
        ``COARSE_CELL_TYPES`` here would give all-Unknown (its keys never match).
      * the custom whole-object HNSCC model emits the ScForge COARSE classes
        DIRECTLY (e.g. "Epithelial", "T_cell", "Pericyte"); those are already in
        the target space and must PASS THROUGH unchanged rather than fall to
        Unknown (the immune-ontology map has no key for them).
    """
    s = pd.Series(labels)
    coarse_space = set(COARSE_CELL_TYPES.values()) | {COARSE_UNKNOWN}
    mapped = s.map(CELLTYPIST_COARSE_MAP)
    # passthrough: any input already in the coarse space keeps its own value.
    already_coarse = s.isin(coarse_space)
    mapped = mapped.where(~already_coarse, s)
    return mapped.fillna(COARSE_UNKNOWN)


def popv_coarse_labels(labels: pd.Series) -> pd.Series:
    """Map popV labels to the shared coarse space via ``POPV_COARSE_MAP``.

    popV runs with ref_labels_key='harmonized_coarse', so popv_label ALREADY
    holds COARSE tokens (Epithelial, T_cell, NK, ...). The ScForge-keyed
    ``COARSE_CELL_TYPES`` does not apply to them (its keys never match coarse
    tokens). POPV_COARSE_MAP carries setdefault(coarse_token, coarse_token) so
    coarse inputs pass through; anything already in the coarse space also passes through.
    """
    s = pd.Series(labels)
    coarse_space = set(COARSE_CELL_TYPES.values()) | {COARSE_UNKNOWN}
    mapped = s.map(POPV_COARSE_MAP)
    already_coarse = s.isin(coarse_space)
    mapped = mapped.where(~already_coarse, s)
    return mapped.fillna(COARSE_UNKNOWN)


def assigned_class_confidence(assigned: pd.Series, prob_df) -> pd.Series:
    """Per-cell probability of the ASSIGNED class — the granularity-matched
    confidence for gating.

    Gating the (coarse, majority-voting) assigned label by the per-cell MAX over
    FINE classes would label confidently-assigned cells Unknown. The assigned class's own
    probability is the gate signal. When
    the assigned label is not a probability column (e.g. 'Unknown' or a coarse
    token absent from prob_df), fall back to the row max rather than NaN-gate.
    """
    assigned = pd.Series(assigned).reset_index(drop=True)
    if prob_df is None:
        return pd.Series(0.5, index=assigned.index)
    prob_df = prob_df.reset_index(drop=True)
    row_max = prob_df.max(axis=1)
    out = row_max.copy()
    for cls in assigned.unique():
        if cls in prob_df.columns:
            m = assigned == cls
            out.loc[m] = prob_df.loc[m, cls].values
        # else: keep row_max fallback for that class's cells
    return out


def is_immune_compartment(coarse: pd.Series) -> pd.Series:
    """Boolean Series: is each coarse class an immune-compartment class?"""
    s = pd.Series(coarse)
    return s.isin(IMMUNE_COARSE_TYPES)


def restrict_immune_model_labels(
    fine_labels: pd.Series,
    compartment: pd.Series,
) -> pd.Series:
    """Apply immune-model fine labels ONLY to immune-compartment cells.

    The Immune_All_* models are immune-only classifiers; for cells whose
    compartment call is non-immune we discard the (necessarily wrong) immune
    fine label and substitute the coarse compartment label. Immune-compartment
    cells keep their fine label.

    ``compartment`` is a per-cell coarse class label (e.g. from ``marker_coarse``
    or the marker-score fallback). ``COARSE_UNKNOWN`` is treated as non-immune.
    """
    fine = pd.Series(fine_labels).astype(object).copy()
    comp = pd.Series(compartment).reset_index(drop=True)
    fine = fine.reset_index(drop=True)
    non_immune = ~is_immune_compartment(comp).to_numpy()
    fine.iloc[non_immune] = comp.iloc[non_immune].values
    return fine


def derive_compartment(
    obs: pd.DataFrame,
    adata: "ad.AnnData | None" = None,
) -> pd.Series:
    """Determine each cell's coarse compartment.

    Preference order:
      1. an existing coarse compartment call already in obs (``marker_coarse``,
         else ``*_coarse``);
      2. a marker-score fallback computed from canonical lineage markers
         (requires ``adata``; documented but only used when no coarse call
         exists in obs).
    """
    for col in ("marker_coarse", "coarse", "compartment"):
        if col in obs.columns:
            return pd.Series(obs[col].values, index=obs.index)
    # Fallback: marker-score-based coarse call.
    if adata is not None:
        marker_df = run_marker_scoring(adata)
        coarse = (
            pd.Series(marker_df["marker_label"].values, index=adata.obs_names)
            .map(COARSE_CELL_TYPES)
            .fillna(COARSE_UNKNOWN)
        )
        return coarse
    # No signal available: everything Unknown (treated as non-immune downstream).
    return pd.Series(COARSE_UNKNOWN, index=obs.index)


def empirical_score_cutoff(
    scores,
    fallback: float = 0.0,
) -> float:
    """Dataset-adaptive cutoff for a marker module score.

    The raw ``sc.tl.score_genes`` output is unscaled, so a hard 0.1 is
    arbitrary. We fit a 2-component Gaussian mixture and place the cutoff at the
    decision boundary (the valley) between the low (background) and high
    (positive) components. If the data is effectively unimodal (components
    overlap heavily / one component is tiny), we fall back to a conservative
    low percentile so we don't carve away a single broad population.
    """
    x = np.asarray(scores, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 10:
        return float(fallback)

    try:
        from sklearn.mixture import GaussianMixture

        gm = GaussianMixture(n_components=2, random_state=RANDOM_SEED, n_init=2)
        gm.fit(x.reshape(-1, 1))
        means = gm.means_.ravel()
        weights = gm.weights_.ravel()
        order = np.argsort(means)
        lo_mu, hi_mu = means[order]
        lo_w, hi_w = weights[order]

        # Degenerate / unimodal: means nearly coincident, or one component is a
        # negligible sliver -> not a real bimodal split.
        spread = np.std(x)
        if (hi_mu - lo_mu) < 0.5 * spread or min(lo_w, hi_w) < 0.05:
            return float(np.quantile(x, 0.10))

        # Decision boundary (valley) between the two components: scan the gap
        # between the means and take the point of minimal responsibility margin.
        grid = np.linspace(lo_mu, hi_mu, 256).reshape(-1, 1)
        resp = gm.predict_proba(grid)
        lo_comp, hi_comp = order[0], order[1]
        margin = np.abs(resp[:, hi_comp] - resp[:, lo_comp])
        valley = float(grid[np.argmin(margin), 0])
        return valley
    except Exception:
        # sklearn unavailable or fit failed: conservative percentile.
        return float(np.quantile(x, 0.10))


# ============================================================================
# CELLTYPIST
# ============================================================================

def is_immune_only_model(model_name) -> bool:
    """True for the built-in immune-ontology CellTypist models (which need
    compartment restriction so non-immune cells don't get immune fine-labels).

    Normalises the ``.pkl`` suffix on BOTH sides: ``CELLTYPIST_MODELS`` carries
    ``Immune_All_Low.pkl`` while the stored ``primary_model`` may omit the
    suffix, so a bare ``in`` check would miss it.
    """
    key = str(model_name).replace(".pkl", "")
    return key in {m.replace(".pkl", "") for m in CELLTYPIST_MODELS}


def run_celltypist(
    adata: ad.AnnData,
    hnscc_reference: str | None = None,
    prob_threshold: float = CELLTYPIST_PROB_THRESHOLD,
    majority_voting: bool = True,
) -> pd.DataFrame:
    """
    Run CellTypist with built-in immune models and optionally a custom HNSCC model.

    Hardening applied (see test_celltypist_hardening.py):
      * majority_voting=True on every call (build_celltypist_call_kwargs).
      * the majority-voting column is consumed as the primary label.
      * probability gating: cells below ``prob_threshold`` -> "Unknown" (numeric
        celltypist_prob always retained).
      * compartment restriction: the immune-only models' fine labels are kept
        ONLY for immune-compartment cells; non-immune cells get their coarse
        compartment label (never an immune subtype).

    Custom HNSCC model: a tissue-matched ``.pkl`` passed via ``hnscc_reference`` is
    loaded and used as the PRIMARY whole-object classifier (its prediction is
    prepended to the model list). Because it is tumor-aware (not in
    ``immune_only_models``), the compartment restriction is SKIPPED for it while
    majority-voting + probability gating still apply. (Model card:
    docs/celltypist_model.md.)

    Returns a DataFrame with columns: celltypist_label, celltypist_prob.
    """
    try:
        import celltypist
        from celltypist import models
    except ImportError:
        LOG.error("celltypist not installed. Run: pip install celltypist")
        raise

    # CellTypist requires log-normalized (log1p CPM10k) expression in X. Build a
    # LIGHTWEIGHT log-normed counts object (no full adata.copy(): that OOM-kills
    # the host at 1.86M cells). The builder normalizes from the raw counts source.
    ct_adata = _build_counts_adata(adata, lognorm=True)

    call_kwargs = build_celltypist_call_kwargs(majority_voting=majority_voting)
    all_predictions = []
    for model_name in CELLTYPIST_MODELS:
        LOG.info(f"  CellTypist: downloading/loading model {model_name}")
        try:
            model = models.Model.load(model=model_name)
            pred = celltypist.annotate(ct_adata, model=model, **call_kwargs)
            pred_df = pred.predicted_labels.copy()
            pred_df.columns = [
                f"celltypist_{model_name.replace('.pkl', '')}_{c}" for c in pred_df.columns
            ]
            prob_df = pred.probability_matrix
            all_predictions.append((pred_df, prob_df, model_name.replace(".pkl", "")))
        except Exception as exc:
            LOG.warning(f"  Model {model_name} failed: {exc}")

    # Custom HNSCC model (tissue-matched WHOLE-OBJECT, tumor-aware classifier).
    # When provided it becomes the PRIMARY model: it is prepended so it is
    # all_predictions[0] and therefore the source of celltypist_label. Because
    # "HNSCC" is NOT in immune_only_models, the compartment restriction below is
    # SKIPPED for it (the model already calls Epithelial/Fibroblast/Endothelial/
    # Pericyte directly, so its labels are trusted whole-object). Probability
    # gating + majority_voting still apply (call_kwargs / the gate below).
    if hnscc_reference:
        LOG.info(f"  Loading custom HNSCC CellTypist model (PRIMARY): {hnscc_reference}")
        try:
            model = models.Model.load(model=hnscc_reference)
            pred = celltypist.annotate(ct_adata, model=model, **call_kwargs)
            pred_df = pred.predicted_labels.copy()
            pred_df.columns = [f"celltypist_HNSCC_{c}" for c in pred_df.columns]
            # prepend -> primary; immune models remain attached for auditing.
            all_predictions.insert(0, (pred_df, pred.probability_matrix, "HNSCC"))
        except Exception as exc:
            LOG.warning(f"  Custom HNSCC model failed: {exc}")

    if not all_predictions:
        LOG.warning("  All CellTypist models failed; returning Unknown labels")
        return pd.DataFrame({
            "celltypist_label": COARSE_UNKNOWN,
            "celltypist_prob": 0.0,
        }, index=adata.obs_names)

    # Use the first successful model as primary label
    pred_df, prob_df, primary_model = all_predictions[0]
    primary_label_col = select_primary_label_column(pred_df)

    result = pd.DataFrame(index=adata.obs_names)
    raw_label = pd.Series(pred_df[primary_label_col].values, index=adata.obs_names)
    # Max probability across cell types
    prob = (
        pd.Series(prob_df.max(axis=1).values, index=adata.obs_names)
        if prob_df is not None
        else pd.Series(0.5, index=adata.obs_names)
    )
    result["celltypist_prob"] = prob.values  # ALWAYS retain numeric probability
    result["celltypist_model"] = primary_model

    # --- compartment restriction (immune-only model) -------------------------
    if is_immune_only_model(primary_model):
        compartment = derive_compartment(adata.obs, adata=adata)
        restricted = restrict_immune_model_labels(raw_label, compartment)
        restricted.index = adata.obs_names
    else:
        # Whole-object (e.g. custom HNSCC) model: trust its labels as-is.
        restricted = raw_label

    # --- probability gating (granularity-matched) -----------------------------
    # Gate on the ASSIGNED class's confidence, NOT the per-cell max over fine
    # classes: the assigned coarse/consensus label rarely equals the single
    # highest-prob fine class. celltypist_prob
    # (raw max) is retained for figures/back-compat; gating + the consensus voter
    # weight use celltypist_conf.
    conf = assigned_class_confidence(restricted, prob_df)
    conf.index = adata.obs_names
    result["celltypist_conf"] = conf.values
    gated = gate_low_confidence_labels(restricted, conf, threshold=prob_threshold)
    result["celltypist_label"] = gated.values

    # Attach all raw model predictions (untouched, for auditing/consensus)
    for pd_df_i, _, model_i in all_predictions:
        for col in pd_df_i.columns:
            result[col] = pd_df_i[col].values

    LOG.info(
        f"  CellTypist primary: {result['celltypist_label'].value_counts().head(5).to_dict()}"
    )
    n_unknown = int((result["celltypist_label"] == COARSE_UNKNOWN).sum())
    LOG.info(
        f"  Gated/restricted -> {n_unknown:,} cells Unknown "
        f"(prob<{prob_threshold} or non-immune compartment)"
    )
    return result


# ============================================================================
# POPV
# ============================================================================

def _raw_counts_cell_mask(adata: ad.AnnData, layer: str | None = None) -> np.ndarray:
    """Per-cell boolean mask: True where the cell's counts are RAW INTEGER (>=0).

    popV/scVI/scANVI fit a negative-binomial likelihood and require raw integer
    counts; log-normalized rows make popV abort ("Make sure input reference adata
    contains raw_counts"). A harmonized reference can MIX sources — e.g. the HNSCC
    reference mixes 10x raw counts and Smart-seq2 log-TPM — so we mask per cell and subset, rather than reject wholesale
    on a (study-ordered) head sample.
    """
    X = adata.layers[layer] if layer else adata.X
    if issparse(X):
        X = X.tocsr()
        d = np.asarray(X.data, dtype="float64")
        bad = (d < 0) | ~np.isclose(d, np.round(d))  # per stored nonzero
        good = np.ones(X.shape[0], dtype=bool)
        nnz_per_row = np.diff(X.indptr)
        rows_with_nnz = np.nonzero(nnz_per_row > 0)[0]
        if rows_with_nnz.size:
            starts = X.indptr[:-1][nnz_per_row > 0]  # strictly increasing
            bad_per_row = np.add.reduceat(bad.astype(np.int64), starts)
            good[rows_with_nnz] = bad_per_row == 0
        return good  # all-zero rows count as integer (no fractional values)
    arr = np.asarray(X, dtype="float64")
    return (np.all(arr >= 0, axis=1) & np.all(np.isclose(arr, np.round(arr)), axis=1))


def run_popv(
    adata: ad.AnnData,
    hnscc_reference: str | None = None,
) -> pd.DataFrame:
    """
    Run popV ensemble annotation.
    Requires a reference AnnData with cell type labels AND raw integer counts.
    """
    try:
        import popv
    except ImportError:
        LOG.warning("popV not installed; returning Unknown labels")
        return pd.DataFrame({
            "popv_label": "Unknown",
            "popv_uncertainty": 1.0,
        }, index=adata.obs_names)

    if not hnscc_reference or not Path(hnscc_reference).exists():
        LOG.warning(
            "  No HNSCC reference provided for popV; using marker-based fallback"
        )
        return pd.DataFrame({
            "popv_label": "Unknown",
            "popv_uncertainty": 1.0,
        }, index=adata.obs_names)

    LOG.info(f"  Loading reference: {hnscc_reference}")
    ref_adata = sc.read_h5ad(hnscc_reference)

    # popV needs RAW INTEGER counts. The HNSCC reference mixes 10x raw counts and
    # Smart-seq2 log-TPM (no raw counts). Subset to the raw-integer-counts cells
    # rather than failing wholesale.
    ref_layer = "counts" if "counts" in ref_adata.layers else None
    ref_mask = _raw_counts_cell_mask(ref_adata, ref_layer)
    n_ok = int(ref_mask.sum())
    if n_ok == 0:
        LOG.warning(
            f"  popV reference has NO raw-integer-counts cells (layer="
            f"{ref_layer or 'X'}); scVI/scANVI require raw counts. Re-curate the "
            "HNSCC reference with raw counts. Skipping popV (Unknown)."
        )
        return pd.DataFrame(
            {"popv_label": "Unknown", "popv_uncertainty": 1.0}, index=adata.obs_names
        )
    if n_ok < ref_adata.n_obs:
        LOG.warning(
            f"  popV: {ref_adata.n_obs - n_ok}/{ref_adata.n_obs} reference cells "
            "lack raw integer counts (e.g. Smart-seq2 log-TPM); using the "
            f"{n_ok} raw-counts cells."
        )
        ref_adata = ref_adata[ref_mask].copy()

    LOG.info("  Running popV ensemble annotation...")
    try:
        # Bind submodules so they exist as attributes on `popv` and remain
        # patchable by reference (tests monkeypatch these).
        import popv.preprocessing  # noqa: F401
        import popv.annotation  # noqa: F401

        # LIGHTWEIGHT raw-counts query (no full adata.copy(): OOM at 1.86M cells).
        # The builder puts RAW INTEGER counts in BOTH X and layers['counts'] and
        # carries obs (for the batch keys below).
        query_adata = _build_counts_adata(adata, lognorm=False)
        # Point popV at the raw-counts layers explicitly (else it reads .X, which
        # is log-normalized for both query and reference -> raw_counts failure).
        query_layer = "counts" if "counts" in query_adata.layers else None

        # Reference batch key: prefer batch_study, fall back to study.
        if "batch_study" in ref_adata.obs:
            ref_batch_key = "batch_study"
        elif "study" in ref_adata.obs:
            ref_batch_key = "study"
        else:
            ref_batch_key = None

        # Query batch key: pick an existing obs col, else synthesize a constant.
        query_batch_key = None
        for cand in ("sample", "sample_id", "batch", "library_id", "orig.ident"):
            if cand in query_adata.obs:
                query_batch_key = cand
                break
        if query_batch_key is None:
            query_adata.obs["_popv_batch"] = "query"
            query_batch_key = "_popv_batch"

        pq = popv.preprocessing.Process_Query(
            query_adata=query_adata,
            ref_adata=ref_adata,
            ref_labels_key="harmonized_coarse",
            ref_batch_key=ref_batch_key,
            query_layer_key=query_layer,
            ref_layer_key=ref_layer,
            cl_obo_folder=False,
            query_batch_key=query_batch_key,
            prediction_mode="retrain",
            save_path_trained_models="./popv_temp",
            unknown_celltype_label="Unknown",
        )
        combined = pq.adata

        popv.annotation.annotate_data(
            combined,
            methods=[
                "CELLTYPIST",
                "KNN_BBKNN",
                "KNN_SCVI",
                "SCANVI_POPV",
                "Support_Vector",
                "XGboost",
            ],
            save_path="./popv_temp",
        )

        # Subset to query cells and align to the original query order.
        q = combined[combined.obs["_dataset"] == "query"].obs
        q = q.reindex(adata.obs_names)

        result = pd.DataFrame(index=adata.obs_names)
        # fillna BEFORE astype(str): astype(str) turns NaN into the literal 'nan'
        # string, which fillna cannot catch afterwards.
        # Also map residual 'nan'/'None'/'' tokens defensively.
        _popv = q["popv_prediction"].fillna("Unknown").astype(str)
        _popv = _popv.replace({"nan": "Unknown", "None": "Unknown", "": "Unknown"})
        result["popv_label"] = _popv.values

        # Uncertainty = ENSEMBLE DISAGREEMENT (fraction of the per-method predictors
        # that dissent from the consensus label), not popV's own `popv_prediction_score`.
        method_cols = [
            c for c in q.columns
            if c.endswith("_prediction")
            and c not in ("popv_prediction", "popv_majority_vote_prediction")
        ]
        if method_cols:
            lab = result["popv_label"].to_numpy()
            eq = np.column_stack([
                q[c].astype(str).fillna("Unknown").to_numpy() == lab for c in method_cols
            ])
            result["popv_uncertainty"] = (1.0 - eq.mean(axis=1)).clip(0.0, 1.0)
        else:
            # Fallback when per-method columns are unavailable.
            score = pd.to_numeric(q.get("popv_prediction_score"), errors="coerce").fillna(0.0)
            result["popv_uncertainty"] = (1.0 - score).clip(0.0, 1.0).values

        # Carry per-method predictions (cols ending in _prediction, not consensus).
        for col in q.columns:
            if col.endswith("_prediction") and col not in ("popv_prediction",):
                result[col] = q[col].values

        LOG.info(f"  popV done: {result['popv_label'].value_counts().head(5).to_dict()}")
        return result
    except Exception as exc:
        LOG.warning(f"  popV failed ({exc}); returning Unknown")
        return pd.DataFrame({
            "popv_label": "Unknown",
            "popv_uncertainty": 1.0,
        }, index=adata.obs_names)


# ============================================================================
# MARKER GENE SCORING
# ============================================================================

MARKER_UNKNOWN_GATES = ("floor", "margin")


def run_marker_scoring(adata: ad.AnnData, unknown_gate: str = "floor") -> pd.DataFrame:
    """
    Score cells against HNSCC marker gene sets using sc.tl.score_genes.
    Assigns cell type based on maximum module score.

    ``unknown_gate`` decides which cells are labelled Unknown:
      * ``floor`` (default): the cell's winning module score is below that module's own empirical
        cutoff (the valley of the module's bimodal score distribution, ``empirical_score_cutoff``).
      * ``margin``: additionally Unknown when the winning score is not positive or when the gap to
        the runner-up is within the lowest ``MARGIN_QUANTILE`` of the global top-2 margin distribution.
    """
    if unknown_gate not in MARKER_UNKNOWN_GATES:
        raise ValueError(f"unknown_gate must be one of {MARKER_UNKNOWN_GATES}, got {unknown_gate!r}")
    LOG.info("  Running canonical HNSCC marker gene scoring...")
    # LIGHTWEIGHT log-normed counts object (no full adata.copy(): OOM at 1.86M
    # cells). score_genes needs log1p(CP10k) expression + a control gene pool, so
    # we keep ALL genes (no var_mask) and let the builder normalize from counts.
    score_adata = _build_counts_adata(adata, lognorm=True)

    score_cols = []
    for cell_type, markers in HNSCC_MARKERS.items():
        markers_present = [g for g in markers if g in score_adata.var_names]
        if len(markers_present) < 3:
            LOG.debug(f"  {cell_type}: only {len(markers_present)} markers found; skipping")
            score_adata.obs[f"score_{cell_type}"] = 0.0
        else:
            sc.tl.score_genes(
                score_adata,
                gene_list=markers_present,
                score_name=f"score_{cell_type}",
                random_state=RANDOM_SEED,
            )
        score_cols.append(f"score_{cell_type}")

    # Assign cell type = argmax module; track the runner-up for a margin gate.
    score_matrix = score_adata.obs[score_cols]
    sm = score_matrix.to_numpy()
    best_idx = np.argmax(sm, axis=1)
    best_score = sm[np.arange(sm.shape[0]), best_idx]
    sm_masked = sm.copy()
    sm_masked[np.arange(sm.shape[0]), best_idx] = -np.inf
    second_score = (np.max(sm_masked, axis=1) if sm.shape[1] > 1
                    else np.full_like(best_score, -np.inf))
    best_col = pd.Series([score_cols[i] for i in best_idx], index=adata.obs_names)

    result = pd.DataFrame(index=adata.obs_names)
    result["marker_label"] = best_col.str.replace("score_", "", regex=False).to_numpy()
    # CONTRACT: marker_score_max stays the RAW unscaled score_genes value (can be
    # <0); 09_consensus._conf_scale squashes it. Do NOT normalise it here.
    result["marker_score_max"] = best_score

    # "Unknown" gate: the per-module empirical floor, optionally with the positivity and top-2 margin gates (unknown_gate="margin").
    # score_genes is control-pool-centred, so a score <= 0 is no better than background; the margin gate demotes ambiguous
    # calls (winner ~= runner-up) at any absolute level.
    MARGIN_QUANTILE = 0.15
    margins = np.where(np.isfinite(second_score), best_score - second_score, np.inf)
    module_cutoffs = {
        col: empirical_score_cutoff(score_adata.obs[col].to_numpy())
        for col in score_cols
    }
    winning_cutoff = best_col.map(module_cutoffs).to_numpy()
    fail_floor = best_score < winning_cutoff
    if unknown_gate == "margin":
        _fin = margins[np.isfinite(margins)]
        delta = max(float(np.quantile(_fin, MARGIN_QUANTILE)), 0.0) if _fin.size >= 10 else 0.0
        fail_pos = best_score <= 0.0
        fail_margin = margins <= delta
    else:
        delta = float("nan")
        fail_pos = np.zeros(len(best_score), dtype=bool)
        fail_margin = np.zeros(len(best_score), dtype=bool)
    is_unknown = fail_pos | fail_margin | fail_floor
    result["marker_top2_margin"] = margins                    # additive diagnostic
    result.loc[is_unknown, "marker_label"] = "Unknown"

    _n = max(len(is_unknown), 1)
    LOG.info(f"  Empirical marker cutoffs: "
             f"{ {k.replace('score_',''): round(v, 3) for k, v in module_cutoffs.items()} }")
    LOG.info(
        f"  Unknown gate '{unknown_gate}': delta(q{int(MARGIN_QUANTILE*100)} top-2 margin)={delta:.4f}; "
        f"pos-fail={100*fail_pos.mean():.1f}% margin-fail={100*fail_margin.mean():.1f}% "
        f"floor-fail={100*fail_floor.mean():.1f}% -> Unknown={100*is_unknown.mean():.1f}%"
    )
    _pre = best_col.str.replace("score_", "", regex=False).to_numpy()
    LOG.info(f"  Unknown by winning module: "
             f"{pd.Series(_pre[is_unknown]).value_counts().to_dict()}")

    # Attach all scores
    for col in score_cols:
        result[col] = score_adata.obs[col].values

    LOG.info(
        f"  Marker scoring: {result['marker_label'].value_counts().head(5).to_dict()}"
    )
    return result


# ============================================================================
# MARKER-BASED DE (for annotated clusters)
# ============================================================================

def compute_de_markers(adata: ad.AnnData, cluster_key: str = "leiden_selected",
                       cap: int = 5000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Per-cluster one-vs-rest marker DE via WILCOXON.

    Wilcoxon is the field-standard test for cluster markers (Seurat/scanpy
    default). To make full-gene wilcoxon tractable on ~1.8M cells:

      * STRATIFIED PER-CLUSTER CAP: keep ALL cells of clusters <= `cap`, and
        downsample only larger clusters to `cap` with a pinned seed. This keeps
        the rare clusters WHOLE (a global subsample would decimate them) while
        bounding runtime to minutes. Deterministic given (seed, numpy version).
      * FULL gene space, MINUS HPV/viral contigs. No HVG restriction: it would
        drop low-variance lineage TFs (FOXP3, TP63, SOX2, PROX1).
      * Run on adata.X = log1p(CP10k) with use_raw=False (pinned; `.raw` is not
        guaranteed in lite, and auto-branching on it makes the input
        non-deterministic and can mismatch the heatmap scale).
      * Report logFC + pct.1/pct.2 + adj-p + score, ordered by logFC (gated
        pct_in_cluster >= 0.25), with cell-cycle / alarmin / ribo-mito flags so
        a reader can spot proliferation/stress/housekeeping artifacts.

    Not pseudobulk: that is the method for cross-CONDITION DE (e.g. HPV+/-), not
    one-vs-rest cluster markers. Rankings are carried back onto the full
    object so the heatmap renders on all cells.
    """
    if cluster_key not in adata.obs.columns:
        return pd.DataFrame()
    labels = adata.obs[cluster_key].to_numpy()
    # 1. stratified per-cluster cap (rare clusters kept whole)
    rng = np.random.default_rng(seed)
    idx = np.arange(adata.n_obs)
    keep = []
    for c in pd.unique(labels):
        ci = idx[labels == c]
        keep.append(ci if len(ci) <= cap else rng.choice(ci, cap, replace=False))
    sub = np.sort(np.concatenate(keep))
    # 2. full gene space minus HPV/viral contigs
    viral = adata.var_names.str.contains("HPV", case=False, regex=False)
    work = adata[sub][:, ~viral].copy() if viral.any() else adata[sub].copy()
    LOG.info(f"  Per-cluster WILCOXON markers ({cluster_key}): {work.n_obs:,} cells "
             f"(cap={cap}, seed={seed}) x {work.n_vars:,} genes "
             f"(viral excluded={int(viral.sum())})")
    try:
        sc.tl.rank_genes_groups(
            work, groupby=cluster_key, method="wilcoxon",
            tie_correct=True, pts=True, use_raw=False, key_added="rank_genes_groups",
        )
        # carry rankings back so fig_heatmap_top_markers renders on the full object
        adata.uns["rank_genes_groups"] = work.uns["rank_genes_groups"]
        cc = {g.upper() for g in (S_PHASE_GENES + G2M_PHASE_GENES)}
        alarmin = {g.upper() for v in STATE_SIGNATURES.values() for g in v}
        de_results = []
        for group in pd.unique(labels):
            g = sc.get.rank_genes_groups_df(work, group=str(group))
            if g is None or g.empty:
                continue
            g["cluster"] = group
            de_results.append(g)
        if not de_results:
            return pd.DataFrame()
        df = pd.concat(de_results, ignore_index=True)
        up = df["names"].astype(str).str.upper()
        df["is_cell_cycle"] = up.isin(cc)
        df["is_alarmin"] = up.isin(alarmin)
        df["is_ribo_mito"] = up.str.startswith(("RPS", "RPL", "MT-"))
        # gate on in-cluster detection, then keep top 25 per cluster by logFC
        pcol = "pct_nz_group" if "pct_nz_group" in df.columns else None
        if pcol:
            df = df[df[pcol].fillna(0) >= 0.25]
        df = (df.sort_values(["cluster", "logfoldchanges"], ascending=[True, False])
                .groupby("cluster", group_keys=False).head(25).reset_index(drop=True))
        return df
    except Exception as exc:
        LOG.warning(f"  Wilcoxon DE failed: {exc}")
    return pd.DataFrame()


# ============================================================================
# FIGURES
# ============================================================================

def fig_umap_annotation(
    adata: ad.AnnData, label_col: str, method: str, results_dir: Path
) -> None:
    if "X_umap" not in adata.obsm or label_col not in adata.obs.columns:
        return
    set_journal_style()
    umap = adata.obsm["X_umap"]
    cats = adata.obs[label_col].astype("category")
    unique_cats = list(cats.cat.categories)
    colors = get_cell_type_colors(unique_cats)
    palette = dict(zip(unique_cats, colors))
    c = cats.map(palette).values

    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN * 1.5, FIG_1P5_COL_IN * 1.5))
    ax.scatter(umap[:, 0], umap[:, 1], c=c, s=0.5, alpha=0.5, rasterized=True)

    from matplotlib.patches import Patch
    patches = [Patch(color=palette[ct], label=ct) for ct in unique_cats[:30]]
    ax.legend(handles=patches, fontsize=4, frameon=False,
              bbox_to_anchor=(1.01, 1), loc="upper left", ncol=1)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
    ax.set_title(f"{method} annotation", fontsize=8)
    despine(ax)
    plt.tight_layout()
    save_fig(fig, results_dir, f"annotation_umap_{method}")


def fig_dotplot_markers(adata: ad.AnnData, cluster_key: str, results_dir: Path) -> None:
    """Dot plot of canonical markers per cluster."""
    set_journal_style()
    # Select representative markers per cell type
    plot_markers = []
    for ct in CELL_TYPE_ORDER:
        if ct in HNSCC_MARKERS:
            plot_markers.extend(HNSCC_MARKERS[ct][:3])
    plot_markers_present = [g for g in plot_markers if g in adata.var_names]

    if not plot_markers_present or cluster_key not in adata.obs.columns:
        return

    try:
        ax = sc.pl.dotplot(
            adata, var_names=plot_markers_present, groupby=cluster_key,
            use_raw=bool(adata.raw), show=False, return_fig=False,
        )
        # sc.pl.dotplot returns axes dict
        fig = plt.gcf()
        save_fig(fig, results_dir, "annotation_dotplot_markers")
    except Exception as exc:
        LOG.warning(f"  Dotplot failed: {exc}")


def fig_heatmap_top_markers(
    adata: ad.AnnData, cluster_key: str, results_dir: Path
) -> None:
    set_journal_style()
    if "rank_genes_groups" not in adata.uns or cluster_key not in adata.obs.columns:
        return
    try:
        ax = sc.pl.rank_genes_groups_heatmap(
            adata, n_genes=5, groupby=cluster_key, show=False, return_fig=False,
            use_raw=False,   # DE ran on X (log1p CP10k); keep heatmap on the same scale
        )
        fig = plt.gcf()
        save_fig(fig, results_dir, "annotation_heatmap_top_markers")
    except Exception as exc:
        LOG.warning(f"  Top markers heatmap failed: {exc}")


def fig_feature_plots(adata: ad.AnnData, results_dir: Path) -> None:
    """Grid of UMAPs, one per key HNSCC marker gene."""
    if "X_umap" not in adata.obsm:
        return
    set_journal_style()
    key_genes = [
        "EPCAM", "CD3D", "CD8A", "CD4", "CD14", "CD79A",
        "PECAM1", "COL1A1", "KIT", "NKG7", "FOXP3", "IL1B",
        "POSTN", "CXCL13",
    ]
    present = [g for g in key_genes if g in adata.var_names]
    if not present:
        return

    umap = adata.obsm["X_umap"]
    n = len(present)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * FIG_SINGLE_COL_IN, nrows * 2.0))
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, gene in zip(axes_flat, present):
        gene_idx = list(adata.var_names).index(gene)
        if adata.raw:
            X_gene = adata.raw[:, gene].X
        else:
            X_gene = adata.X[:, gene_idx]
        if issparse(X_gene):
            expr = np.asarray(X_gene.todense()).flatten()
        else:
            expr = X_gene.flatten()
        expr_log = expr          # adata.raw and X both hold log1p(CP10k): the colour scale is that value
        sc_plot = ax.scatter(umap[:, 0], umap[:, 1], c=expr_log, cmap="magma",
                             s=0.3, alpha=0.5, rasterized=True,
                             vmin=0, vmax=np.percentile(expr_log, 99))
        plt.colorbar(sc_plot, ax=ax, shrink=0.6)
        ax.set_title(gene, fontsize=6, fontstyle="italic")
        ax.set_xticks([]); ax.set_yticks([])
        despine(ax)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle("Key HNSCC marker gene expression", fontsize=8)
    plt.tight_layout()
    save_fig(fig, results_dir, "annotation_marker_feature_plots")


def fig_confidence(adata: ad.AnnData, conf_col: str, method: str, results_dir: Path) -> None:
    """UMAP colored by annotation confidence.

    celltypist/popv carry a true [0,1] probability-like value and keep the 0-1
    scale. marker_score_max is an UNSCALED sc.tl.score_genes value (arbitrary
    units, may be <0); plotting it on a 0-1 probability scale misrepresents it,
    so for marker_score we relabel the bar "marker module score (a.u.)" and
    autoscale to the data's own robust range instead of clamping to [0,1].
    """
    if "X_umap" not in adata.obsm or conf_col not in adata.obs.columns:
        return
    set_journal_style()
    umap = adata.obsm["X_umap"]
    conf = pd.to_numeric(adata.obs[conf_col], errors="coerce").fillna(0).values

    if method == "marker_score":
        cbar_label = "marker module score (a.u.)"
        title = f"{method} annotation marker score"
        lo, hi = float(np.quantile(conf, 0.02)), float(np.quantile(conf, 0.98))
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
            lo, hi = float(np.min(conf)), float(np.max(conf))
        vmin, vmax = lo, hi
    else:
        cbar_label = "Confidence / probability"
        title = f"{method} annotation confidence"
        vmin, vmax = 0, 1

    fig, ax = plt.subplots(figsize=(FIG_1P5_COL_IN, FIG_1P5_COL_IN))
    sc_plot = ax.scatter(umap[:, 0], umap[:, 1], c=conf, cmap="RdYlGn",
                         vmin=vmin, vmax=vmax, s=0.5, alpha=0.5, rasterized=True)
    plt.colorbar(sc_plot, ax=ax, shrink=0.6, label=cbar_label)
    ax.set_title(title, fontsize=7)
    ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
    despine(ax)
    save_fig(fig, results_dir, f"annotation_{method}_confidence")


def fig_cell_type_proportions_per_sample(
    adata: ad.AnnData, label_col: str, method: str, results_dir: Path
) -> None:
    if "sample_id" not in adata.obs.columns or label_col not in adata.obs.columns:
        return
    set_journal_style()
    comp = (
        adata.obs.groupby(["sample_id", label_col])
        .size()
        .unstack(fill_value=0)
    )
    comp_pct = comp.div(comp.sum(axis=1), axis=0)
    n = len(comp_pct)
    colors = get_cell_type_colors(list(comp_pct.columns))
    palette = dict(zip(comp_pct.columns, colors))

    fig, ax = plt.subplots(figsize=(max(FIG_FULL_WIDTH_IN, n * 0.12), 2.5))
    bottom = np.zeros(n)
    for ct, color in palette.items():
        if ct in comp_pct.columns:
            ax.bar(range(n), comp_pct[ct].fillna(0).values, bottom=bottom,
                   color=color, label=ct, edgecolor="none", width=0.85)
            bottom += comp_pct[ct].fillna(0).values
    ax.set_xticks(range(n))
    ax.set_xticklabels(comp_pct.index, rotation=90, fontsize=4)
    ax.set_ylabel("Proportion")
    ax.set_xlabel("Sample")
    ax.set_title(f"Cell type composition per sample ({method})", fontsize=7)
    ax.legend(frameon=False, fontsize=4, bbox_to_anchor=(1.01, 1), loc="upper left", ncol=1)
    despine(ax)
    save_fig(fig, results_dir, f"annotation_cell_type_proportions_per_sample_{method}",
             data=comp_pct)


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Cell type annotation")
    parser.add_argument("--method", required=True, choices=["celltypist", "popv", "marker_score"])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--marker-unknown-gate", default="floor", choices=MARKER_UNKNOWN_GATES,
                        help="marker_score: which cells are Unknown: 'floor' = below the winning module's own empirical cutoff "
                             "(default); 'margin' = also not positive or within the lowest 15%% of the top-2 margin")
    parser.add_argument("--hnscc-reference", default="",
                        help="Path to reference h5ad with cell_type labels")
    parser.add_argument("--no-majority-voting", action="store_true",
                        help="celltypist: skip majority voting (cheap per-cell LR; "
                             "avoids the cohort-scale internal re-clustering)")
    parser.add_argument("--results-dir", default=".")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    ensure_dirs(results_dir / "figures", results_dir / "stats")

    LOG.info(f"=== Step 08: Annotation ({args.method}) ===")
    adata = sc.read_h5ad(args.input)
    LOG.info(f"  Input: {adata.n_obs:,} cells, {adata.obs.get('leiden_selected', pd.Series()).nunique()} clusters")

    hnscc_ref = args.hnscc_reference if args.hnscc_reference else None

    # ------------------------------------------------------------------
    # Run annotation method
    # ------------------------------------------------------------------
    if args.method == "celltypist":
        with Timer("CellTypist", LOG):
            pred_df = run_celltypist(adata, hnscc_ref,
                                     majority_voting=not args.no_majority_voting)
        label_col = "celltypist_label"
        # granularity-matched confidence (assigned-class), not the fine-class max
        conf_col = "celltypist_conf"
        for col in pred_df.columns:
            adata.obs[col] = pred_df[col].values

        # Coarse label (CellTypist immune ontology -> shared coarse space).
        # Must use CELLTYPIST_COARSE_MAP, NOT the ScForge-keyed COARSE_CELL_TYPES
        # (whose keys never match the immune ontology).
        adata.obs["celltypist_coarse"] = celltypist_coarse_labels(
            adata.obs["celltypist_label"]
        ).values

        fig_umap_annotation(adata, label_col, "celltypist", results_dir)
        fig_confidence(adata, conf_col, "celltypist", results_dir)
        fig_cell_type_proportions_per_sample(adata, label_col, "celltypist", results_dir)
        fig_feature_plots(adata, results_dir)

        method_summary = pred_df["celltypist_label"].value_counts().reset_index()
        method_summary.columns = ["cell_type", "n_cells"]
        method_summary["pct_of_total"] = 100.0 * method_summary["n_cells"] / adata.n_obs
        save_stats(method_summary.set_index("cell_type"), results_dir,
                   "annotation_celltypist_predictions")

    elif args.method == "popv":
        with Timer("popV", LOG):
            pred_df = run_popv(adata, hnscc_ref)
        label_col = "popv_label"
        conf_col = "popv_uncertainty"
        for col in pred_df.columns:
            adata.obs[col] = pred_df[col].values

        adata.obs["popv_coarse"] = popv_coarse_labels(adata.obs["popv_label"]).values

        fig_umap_annotation(adata, label_col, "popv", results_dir)
        fig_confidence(adata, conf_col, "popv", results_dir)
        fig_cell_type_proportions_per_sample(adata, label_col, "popv", results_dir)
        fig_feature_plots(adata, results_dir)

        method_summary = pred_df["popv_label"].value_counts().reset_index()
        method_summary.columns = ["cell_type", "n_cells"]
        method_summary["pct_of_total"] = 100.0 * method_summary["n_cells"] / adata.n_obs
        save_stats(method_summary.set_index("cell_type"), results_dir,
                   "annotation_popv_predictions")

    elif args.method == "marker_score":
        with Timer("Marker scoring", LOG):
            pred_df = run_marker_scoring(adata, unknown_gate=args.marker_unknown_gate)
        label_col = "marker_label"
        conf_col = "marker_score_max"
        for col in pred_df.columns:
            adata.obs[col] = pred_df[col].values

        adata.obs["marker_coarse"] = (
            adata.obs["marker_label"].map(COARSE_CELL_TYPES).fillna("Unknown")
        )

        # DE markers
        cluster_key = "leiden_selected"
        de_df = compute_de_markers(adata, cluster_key)

        fig_umap_annotation(adata, label_col, "marker_score", results_dir)
        fig_confidence(adata, conf_col, "marker_score", results_dir)
        fig_cell_type_proportions_per_sample(adata, label_col, "marker_score", results_dir)
        fig_feature_plots(adata, results_dir)
        fig_dotplot_markers(adata, cluster_key, results_dir)
        if not de_df.empty:
            fig_heatmap_top_markers(adata, cluster_key, results_dir)

        score_cols = [c for c in pred_df.columns if c.startswith("score_")]
        save_stats(pred_df, results_dir, "annotation_marker_scores")
        if not de_df.empty:
            save_stats(de_df.set_index("names") if "names" in de_df.columns else de_df,
                       results_dir, "annotation_de_markers_per_cluster")

    # Method summary
    method_summary_out = (
        adata.obs[label_col].value_counts().reset_index()
        if label_col in adata.obs.columns
        else pd.DataFrame()
    )
    if not method_summary_out.empty:
        method_summary_out.columns = ["cell_type", "n_cells"]
        method_summary_out["pct_of_total"] = 100.0 * method_summary_out["n_cells"] / adata.n_obs
        save_stats(method_summary_out.set_index("cell_type"), results_dir,
                   f"annotation_method_summary_{args.method}")

    save_json({
        "method": args.method,
        "n_cells": adata.n_obs,
        "hnscc_reference": hnscc_ref,
        "label_col": label_col,
        "software": get_software_versions(),
    }, results_dir, f"annotation_{args.method}_run_info")

    save_h5ad(adata, args.output, LOG)
    LOG.info(f"=== Step 08 ({args.method}) complete ===")


if __name__ == "__main__":
    main()
