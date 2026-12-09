"""
Step 10: Compile HTML report aggregating all pipeline outputs.

Produces a navigable HTML report with:
  - Dashboard header (total cells, samples, cell types, agreement rate)
  - Cell attrition waterfall chart (cross-step summary)
  - Per-step sections with figures and stats tables
  - Reproducibility block (software versions, parameters, git commit)

Also generates:
  - cell_attrition_summary.csv
  - full_obs_metadata.csv.gz  (complete per-cell table)
  - software_versions.json
  - run_parameters.json
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

from scforge.figure_utils import (
    despine,
    save_fig,
    save_json,
    save_stats,
    set_journal_style,
    FIG_FULL_WIDTH_IN,
    FIG_1P5_COL_IN,
)
from scforge.utils import (
    get_logger,
    get_software_versions,
    ensure_dirs,
)

LOG = get_logger("10_compile_report")


# ============================================================================
# STEP DEFINITIONS
# ============================================================================

PIPELINE_STEPS = [
    {
        "step": "01_qc",
        "label": "Quality Control",
        "description": "Load Cell Ranger outputs; adaptive MAD-based per-sample QC filtering.",
        "key_stats_file": "qc_aggregate_summary_cohort.csv",
        "key_figures": ["qc_cells_filtered_barplot", "qc_violin_per_sample",
                        "qc_scatter_counts_vs_mito", "qc_filtering_reason_pie"],
    },
    {
        "step": "02_ambient",
        "label": "Ambient RNA Removal",
        "description": "DecontX per-sample ambient RNA decontamination.",
        "key_stats_file": "ambient_per_sample_summary_cohort.csv",
        "key_figures": ["ambient_contamination_fraction_per_sample",
                        "ambient_marker_before_after", "ambient_top_contaminant_genes"],
    },
    {
        "step": "03_doublets",
        "label": "Doublet Detection",
        "description": "Scrublet per-sample doublet detection (SOLO off by default; "
                       "opt-in diagnostic only).",
        "key_stats_file": "doublet_aggregate_summary_cohort.csv",
        "key_figures": ["doublet_rate_per_sample_barplot", "doublet_scrublet_vs_solo_scatter",
                        "doublet_umap_overlay"],
    },
    {
        "step": "04_normalize",
        "label": "Normalization & HVG",
        "description": "Merge, normalize (log1p CPM10k), batch-aware HVG (3000), PCA, cell cycle.",
        "key_stats_file": "normalization_summary.csv",
        "key_figures": ["hvg_mean_vs_dispersion", "pca_variance_explained",
                        "cell_cycle_phase_barplot", "pca_correlation_with_covariates"],
    },
    {
        "step": "05_integrate",
        "label": "Integration",
        "description": "Harmony, scVI, and scANVI integration; UMAP per method.",
        "key_stats_file": "integration_embedding_summary.csv",
        "key_figures": ["integration_umap_grid", "integration_training_curves"],
    },
    {
        "step": "06_integration_eval",
        "label": "Integration Evaluation",
        "description": "scIB metrics; best method selected as X_integrated.",
        "key_stats_file": "scib_overall_score.csv",
        "key_figures": ["scib_radar_chart", "scib_bar_chart", "scib_summary_table"],
    },
    {
        "step": "06b_integration_benchmark",
        "label": "Integration Benchmark (post-consensus scIB)",
        "description": "Report-only full Theis scIB panel vs consensus_coarse; flags whether 06's label-free selection agrees.",
        "key_stats_file": "scib_benchmark_overall_score.csv",
        "key_figures": ["scib_benchmark_radar", "scib_benchmark_bar"],
    },
    {
        "step": "07_cluster",
        "label": "Clustering",
        "description": "Leiden clustering at multiple resolutions; resolution selection.",
        "key_stats_file": "cluster_summary_per_resolution.csv",
        "key_figures": ["cluster_umap_multi_resolution", "clustree",
                        "cluster_silhouette_per_resolution", "cluster_qc_violin"],
    },
    {
        "step": "08_annotate",
        "label": "Annotation",
        "description": "CellTypist, popV, and marker-score annotation (three methods).",
        "key_stats_file": None,
        "key_figures": ["annotation_umap_celltypist", "annotation_umap_popv",
                        "annotation_umap_marker_score", "annotation_dotplot_markers",
                        "annotation_marker_feature_plots"],
    },
    {
        "step": "09_consensus",
        "label": "Consensus Annotation",
        "description": "Reconcile three methods; assign confidence labels.",
        "key_stats_file": "consensus_summary.csv",
        "key_figures": ["consensus_umap_final", "consensus_umap_with_confidence",
                        "consensus_cell_type_proportions", "consensus_composition_per_sample"],
    },
]


# ============================================================================
# AUTHORITATIVE STAGE TAXONOMY (single source of truth for the completeness gate)
# ============================================================================
#
# The manifest writer builds its stages map from this list: PIPELINE_STEPS has NO
# ``10_report`` entry (the report stage that builds the manifest records itself)
# and INCLUDES the OPTIONAL ``06b_integration_benchmark``, which the ``complete``
# roll-up must not require.
#
# ONE mandatory-stage list lives HERE. A run is ``complete`` iff every
# MANDATORY stage is present; OPTIONAL stages never affect completeness.
MANDATORY_STAGES: tuple[str, ...] = (
    "01_qc",
    "02_ambient",
    "03_doublets",
    "04_normalize",
    "05_integrate",
    "06_integration_eval",
    "07_cluster",
    "08_annotate",
    "09_consensus",
    "10_report",
)

# Stages that may or may not run; their absence must NOT mark a run incomplete.
# 06b is a report-only post-consensus scIB benchmark; 11_cnv is opt-in CNV calling.
OPTIONAL_STAGES: tuple[str, ...] = (
    "06b_integration_benchmark",
    "11_cnv",
)


# ============================================================================
# CELL ATTRITION
# ============================================================================

# Ordered (label, per_sample-dict-key) pairs for the waterfall stages whose
# cohort total is the SUM across per-sample counts. "merged" is a cohort scalar.
_ATTRITION_STAGES = [
    ("Raw (Cell Ranger)", "raw"),
    ("After QC", "qc"),
    ("After Ambient RNA", "ambient"),
    ("After Doublet Removal", "doublet"),
]


def dropped_samples_record(dropped: dict) -> pd.DataFrame:
    """Build the fully-dropped-sample accounting table.

    PURE function (no I/O) so it is unit-testable. ``dropped`` maps each
    fully-dropped ``sample_id`` to its raw (Cell Ranger) input cell count. A
    dropped sample survived 0 cells post-QC and is excluded from the cohort.
    Returns columns ``[sample_id, raw_cells, reason]`` sorted by ``sample_id``.
    """
    rows = [
        {"sample_id": sid, "raw_cells": int(raw), "reason": "0 cells survived QC"}
        for sid, raw in sorted(dropped.items())
    ]
    return pd.DataFrame(rows, columns=["sample_id", "raw_cells", "reason"])


def build_qc_drop_manifest(results_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Build the cohort-level QC drop manifest from per-sample run-info JSON.

    Stage 01 writes one ``qc_run_info__<sid>.json`` per sample; a sample that
    lost ALL cells to QC carries ``dropped == true`` (with ``drop_reason`` and
    ``n_cells_raw``). This recursively globs ``01_qc/**/qc_run_info*.json``,
    keeps only the ``dropped == true`` records, and writes
    ``stats/qc_dropped_samples.csv`` with columns
    ``[sample_id, n_cells_raw, reason]`` (sorted by sample_id). A surviving
    sample is NOT included. Always writes the CSV (header-only when none dropped)
    so a consumer can distinguish "no drops" from "stage 10 never ran". Returns
    the manifest DataFrame.
    """
    results_dir = Path(results_dir)
    rows: list[dict] = []
    qc_root = results_dir / "01_qc"
    if qc_root.is_dir():
        for jf in sorted(qc_root.glob("**/qc_run_info*.json")):
            try:
                rec = json.loads(jf.read_text())
            except Exception as exc:  # pragma: no cover - corrupt/partial JSON
                LOG.warning("drop-manifest: could not read %s (%s)", jf, exc)
                continue
            if not rec.get("dropped"):
                continue
            sid = rec.get("sample_id") or jf.stem.replace("qc_run_info__", "")
            raw = rec.get("n_cells_raw")
            try:
                raw = int(raw) if raw is not None else None
            except (TypeError, ValueError):  # pragma: no cover
                raw = None
            rows.append({
                "sample_id": sid,
                "n_cells_raw": raw,
                "reason": rec.get("drop_reason") or "0 cells survived QC",
            })
    rows.sort(key=lambda r: r["sample_id"])
    df = pd.DataFrame(rows, columns=["sample_id", "n_cells_raw", "reason"])
    save_stats(df.set_index("sample_id") if not df.empty else
               pd.DataFrame(columns=["n_cells_raw", "reason"]).rename_axis("sample_id"),
               out_dir, "qc_dropped_samples")
    return df


def cohort_attrition_table(per_sample: dict, dropped: dict | None = None) -> pd.DataFrame:
    """Build the cohort cell-attrition waterfall from per-sample per-stage counts.

    PURE function (no I/O) so it is unit-testable.

    ``per_sample`` maps each stage key to a ``{sample_id: n_cells}`` dict for the
    per-sample stages (``raw``, ``qc``, ``ambient``, ``doublet``) and an integer
    cohort total for ``merged``. Each emitted row is a TRUE COHORT total (sum
    across all samples that ran that stage); rows are guaranteed monotonically
    non-increasing and ``pct_removed`` is clamped to ``[0, 100]``. A stage whose
    cohort total cannot be derived (empty/missing) is OMITTED rather than emitting
    a wrong value.
    """
    # Resolve each stage to a single cohort total, or None if not derivable.
    stage_totals: list[tuple[str, int | None]] = []
    for label, key in _ATTRITION_STAGES:
        counts = per_sample.get(key)
        if counts:  # non-empty dict
            stage_totals.append((label, int(sum(counts.values()))))
        else:
            stage_totals.append((label, None))
    merged = per_sample.get("merged")
    stage_totals.append(("Merged (final)", int(merged) if merged is not None else None))

    records = []
    prev = None
    for label, val in stage_totals:
        if val is None:
            continue
        removed = (prev - val) if prev is not None else 0
        # Guard against a non-monotonic stage (should not happen with correct
        # cohort totals): never report negative removal or >100%.
        if removed < 0:
            removed = 0
        pct = 100.0 * removed / prev if prev and prev > 0 else 0.0
        pct = max(0.0, min(100.0, pct))
        records.append({
            "step": label,
            "cells": val,
            "cells_removed": removed,
            "pct_removed": round(pct, 1),
        })
        prev = val

    df = pd.DataFrame(records) if records else pd.DataFrame()
    # Dropped-sample attestation (defaults to none).
    dropped = dropped or {}
    df.attrs["dropped_samples"] = sorted(dropped)
    df.attrs["n_dropped_samples"] = len(dropped)
    return df


def _collect_per_sample_counts(results_dir: Path) -> dict:
    """Collect cohort-scale per-sample cell counts at each pipeline stage.

    The per-stage *aggregate* stats CSVs are written under a shared, fixed
    filename in each stage's published ``stats/`` dir, so all samples collide and
    only the last sample's file survives -- they are NOT cohort-scoped and must
    NOT be summed for the waterfall. Instead we read the non-colliding per-sample
    h5ads each stage publishes under ``<stage>/<sample_id>/``: ``n_obs`` is the
    per-sample cell count, and the QC h5ad carries the Cell Ranger raw cell count
    in ``uns['cellranger_metrics']['Estimated Number of Cells']``.
    """
    stage_dirs = {
        "qc": ("01_qc", "_qc"),
        "ambient": ("02_ambient", "_ambient"),
        "doublet": ("03_doublets", "_doublets"),
    }
    out: dict = {"raw": {}, "qc": {}, "ambient": {}, "doublet": {},
                 "merged": None, "dropped": {}}

    for key, (subdir, suffix) in stage_dirs.items():
        stage_root = results_dir / subdir
        if not stage_root.is_dir():
            continue
        for h5 in sorted(stage_root.glob(f"*/*{suffix}.h5ad")):
            # Skip before-checkpoints (e.g. *_qc.pre_qc.h5ad, *_ambient.pre_ambient.h5ad)
            # which also match the suffix glob and carry the PRE-filter (all-cell) count
            # -> would mis-attribute QC removal to a later stage. Count only the
            # canonical per-stage output.
            if ".pre_" in h5.name:
                continue
            sample_id = h5.parent.name
            try:
                adata = ad.read_h5ad(h5, backed="r")
            except Exception as exc:  # pragma: no cover - corrupt/partial file
                LOG.warning("attrition: could not read %s (%s)", h5, exc)
                continue
            out[key][sample_id] = int(adata.n_obs)
            if key == "qc":
                raw = _parse_cellranger_raw_cells(adata)
                if raw is not None:
                    out["raw"][sample_id] = raw

    # ------------------------------------------------------------------
    # Fully-dropped samples: a sample that lost ALL cells to QC is written only
    # as a pre_qc checkpoint (`<sid>_qc.pre_qc.h5ad`) with NO canonical post-QC
    # output (`<sid>_qc.h5ad`). Such a sample contributes 0 to every downstream
    # stage and would otherwise be absent from the cohort denominator. It is
    # recorded explicitly (raw input count from the checkpoint's Cell Ranger
    # metrics) AND its raw count is folded into out["raw"] so the Raw total
    # reflects the true number of inputs.
    qc_root = results_dir / "01_qc"
    if qc_root.is_dir():
        for sample_dir in sorted(p for p in qc_root.iterdir() if p.is_dir()):
            sid = sample_dir.name
            pre_ckpt = sample_dir / f"{sid}_qc.pre_qc.h5ad"
            post_qc = sample_dir / f"{sid}_qc.h5ad"
            if pre_ckpt.exists() and not post_qc.exists():
                try:
                    pre_adata = ad.read_h5ad(pre_ckpt, backed="r")
                except Exception as exc:  # pragma: no cover - corrupt/partial file
                    LOG.warning("attrition: could not read dropped-sample checkpoint %s (%s)",
                                pre_ckpt, exc)
                    continue
                raw = _parse_cellranger_raw_cells(pre_adata)
                if raw is None:
                    raw = int(pre_adata.n_obs)
                out["dropped"][sid] = raw
                # Count the dropped input in the Raw cohort total; it survives
                # 0 cells, so it contributes nothing to qc/ambient/doublet.
                out["raw"][sid] = raw

    # Merged (final) cohort total: prefer the cohort-level normalization summary.
    norm_csv = results_dir / "04_normalize/stats/normalization_summary.csv"
    if norm_csv.exists():
        try:
            ndf = pd.read_csv(norm_csv, index_col=0)
            if "n_cells_total" in ndf.index:
                out["merged"] = int(float(ndf.loc["n_cells_total", "value"]))
        except Exception:  # pragma: no cover
            pass
    # Fallback: merged equals the post-doublet cohort sum.
    if out["merged"] is None and out["doublet"]:
        out["merged"] = int(sum(out["doublet"].values()))

    return out


def _parse_cellranger_raw_cells(adata) -> int | None:
    """Extract the Cell Ranger 'Estimated Number of Cells' (raw) from a QC h5ad."""
    metrics = adata.uns.get("cellranger_metrics") if hasattr(adata, "uns") else None
    if not isinstance(metrics, dict):
        return None
    raw = metrics.get("Estimated Number of Cells")
    if raw is None:
        return None
    try:
        return int(str(raw).replace(",", "").strip())
    except (ValueError, TypeError):  # pragma: no cover
        return None


def build_attrition_table(results_dir: Path) -> pd.DataFrame:
    """Collect cohort cell counts from each stage's per-sample h5ads (not the
    colliding shared aggregate CSVs) and build the cohort attrition waterfall."""
    per_sample = _collect_per_sample_counts(results_dir)
    return cohort_attrition_table(per_sample, dropped=per_sample.get("dropped"))


# The per-sample stats basenames that stages 01/02/03 write NAMESPACED as
# `<basename>__<sample_id>.csv` (one file per sample). The report's
# PIPELINE_STEPS key_stats_file entries point at the corresponding
# `<basename>_cohort.csv` that consolidate_namespaced_stats() builds here.
_COHORT_STATS_BASENAMES = {
    "01_qc": ["qc_aggregate_summary", "qc_per_sample_summary",
              "qc_sample_quality_ranking"],
    "02_ambient": ["ambient_per_sample_summary"],
    "03_doublets": ["doublet_aggregate_summary", "doublet_per_sample_summary"],
}


def consolidate_namespaced_stats(results_dir: Path) -> list[Path]:
    """Concat the per-sample namespaced stats CSVs into cohort-level CSVs.

    For each stage in ``_COHORT_STATS_BASENAMES``, glob
    ``stats/<basename>__*.csv`` (the per-sample files) and write a combined
    ``stats/<basename>_cohort.csv``. Returns the list of cohort files written.
    The report's key_stats_file entries point at these cohort files.
    """
    written: list[Path] = []
    for subdir, basenames in _COHORT_STATS_BASENAMES.items():
        stats_dir = results_dir / subdir / "stats"
        if not stats_dir.is_dir():
            continue
        for base in basenames:
            parts = []
            for csv in sorted(stats_dir.glob(f"{base}__*.csv")):
                try:
                    parts.append(pd.read_csv(csv))
                except Exception as exc:  # pragma: no cover - corrupt/partial
                    LOG.warning("cohort concat: could not read %s (%s)", csv, exc)
            if not parts:
                continue
            cohort = pd.concat(parts, ignore_index=True)
            out = stats_dir / f"{base}_cohort.csv"
            cohort.to_csv(out, index=False)
            written.append(out)
    return written


def fig_attrition_waterfall(attrition_df: pd.DataFrame, results_dir: Path) -> None:
    if attrition_df.empty:
        return
    set_journal_style()
    n = len(attrition_df)
    fig, ax = plt.subplots(figsize=(FIG_FULL_WIDTH_IN, 2.5))
    x = range(n)
    colors = ["#4E79A7"] + ["#E15759" if r > 0 else "#59A14F"
                            for r in attrition_df["cells_removed"].iloc[1:]]
    bars = ax.bar(x, attrition_df["cells"].values, color=colors[:n], edgecolor="none", width=0.7)

    for bar, row in zip(bars, attrition_df.itertuples()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + attrition_df["cells"].max() * 0.01,
                f"{row.cells:,}\n(-{row.pct_removed:.0f}%)" if row.pct_removed > 0 else f"{row.cells:,}",
                ha="center", va="bottom", fontsize=5)

    ax.set_xticks(list(x))
    ax.set_xticklabels(attrition_df["step"].values, rotation=30, ha="right", fontsize=6)
    ax.set_ylabel("Number of cells")
    ax.set_title("Cell attrition through pipeline", fontsize=7)
    despine(ax)
    plt.tight_layout()
    save_fig(fig, results_dir, "cell_attrition_waterfall", data=attrition_df)


# ============================================================================
# HTML REPORT
# ============================================================================

def image_to_data_uri(path: Path) -> str:
    """Embed a PNG as base64 data URI."""
    if not path.exists():
        return ""
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def get_git_commit() -> str:
    """Short SHA of HEAD for the repo that owns THIS script.

    Anchored to the script's directory (``cwd`` may be an NF task sandbox that is
    not inside the repo), so the manifest's ``git_sha`` is the genuine code SHA a
    validation gate can compare against.
    """
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return commit or "unknown"
    except Exception:
        return "unknown"


# Known method-metadata provenance files that do NOT carry a ``_run_info`` suffix
# (so a ``*run_info*`` glob alone would miss them) but are still authoritative
# provenance. Keyed by stage subdir name.
_EXTRA_PROVENANCE_FILES = {
    "05_integrate": ["integration_method_metadata.json"],
}


def collect_run_provenance(results_dir: Path) -> dict:
    """Recursively collect every stage's provenance JSON into a per-stage list.

    PURE-ish (read-only) so it is unit-testable. For each top-level stage dir we
    recursively glob ``**/stats/*run_info*.json`` (matches the flat
    ``<x>_run_info.json``, the double-underscore per-sample
    ``ambient_run_info__<sid>.json``, and the nested per-method
    ``<method>/stats/annotation_<method>_run_info.json``) PLUS the known
    method-metadata files in ``_EXTRA_PROVENANCE_FILES``. Records are aggregated
    into a list per stage so multiple per-sample / per-method JSONs are all kept
    rather than the last one overwriting the others.

    Returns ``{stage_name: {"provenance_files": [rel,...], "records": [obj,...]}}``.
    """
    results_dir = Path(results_dir)
    out: dict = {}
    if not results_dir.is_dir():
        return out
    for step_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        if step_dir.name == "work" or step_dir.name.startswith("."):    # scratch directories of the workflow engine
            continue
        files: list[Path] = sorted(step_dir.glob("**/stats/*run_info*.json"))
        for extra in _EXTRA_PROVENANCE_FILES.get(step_dir.name, []):
            files += sorted(step_dir.glob(f"**/stats/{extra}"))
        if not files:
            continue
        # De-dup while preserving order.
        seen: set[str] = set()
        records: list = []
        rel_files: list[str] = []
        for jf in files:
            key = str(jf)
            if key in seen:
                continue
            seen.add(key)
            try:
                records.append(json.loads(jf.read_text()))
                rel_files.append(str(jf.relative_to(results_dir)))
            except Exception as exc:  # pragma: no cover - corrupt/partial JSON
                LOG.warning("run_parameters: could not read %s (%s)", jf, exc)
        if records:
            out[step_dir.name] = {"provenance_files": rel_files, "records": records}
    return out


def _stage_io_counts(stage_root: Path) -> tuple[int, int]:
    """Best-effort (n_in, n_out) for a stage = #per-sample input subdirs and
    #non-checkpoint per-sample h5ad outputs. Used only for the manifest's
    completeness hints; never raises."""
    n_in = n_out = 0
    try:
        sample_dirs = [p for p in stage_root.iterdir() if p.is_dir() and p.name != "stats"
                       and p.name != "figures"]
        n_in = len(sample_dirs)
        for h5 in stage_root.glob("*/*.h5ad"):
            if ".pre_" not in h5.name:
                n_out += 1
    except Exception:  # pragma: no cover
        pass
    return n_in, n_out


def write_run_manifest(results_dir: Path, out_dir: Path, adata=None,
                       dropped: dict | None = None) -> dict:
    """Write ``stats/run_manifest.json`` — the run-completeness gate.

    Records, for every MANDATORY and OPTIONAL pipeline stage, whether its results
    dir is PRESENT plus best-effort per-stage (n_in, n_out) counts; the short git
    SHA of HEAD so a gate can assert the report was built by the expected code; and
    a top-level ``complete`` boolean.

    The stages map is keyed off the AUTHORITATIVE
    ``MANDATORY_STAGES`` + ``OPTIONAL_STAGES`` taxonomy (NOT PIPELINE_STEPS, which
    omits ``10_report`` and lists the optional 06b). ``complete`` is True iff every
    MANDATORY stage is present — OPTIONAL stages (06b benchmark, 11 CNV) never
    affect completeness. The ``10_report`` stage IS the stage running this writer:
    it publishes into ``out_dir`` (``…/10_report``), so when the manifest is being
    written that stage is, by construction, present; we record it as such rather
    than probing for a not-yet-published dir. Returns the manifest dict (also
    written to disk).
    """
    results_dir = Path(results_dir)
    out_dir = Path(out_dir)
    stages: dict = {}
    for sid in MANDATORY_STAGES + OPTIONAL_STAGES:
        if sid == "10_report":
            # This writer runs inside the report stage; its outputs live in
            # out_dir. present must be EVIDENCE-BASED, not assumed: the manifest
            # is written LAST (after render_html_report), so a rendered *.html in
            # out_dir is the proof the report stage actually finished. A
            # manifest with complete=True must not land on disk before or independent of a
            # successful render.
            stage_root = out_dir
            present = bool(list(out_dir.glob("*.html")))
        else:
            stage_root = results_dir / sid
            present = stage_root.is_dir()
        n_in, n_out = _stage_io_counts(stage_root) if present else (0, 0)
        stages[sid] = {"present": present, "n_in": n_in, "n_out": n_out}
    manifest = {
        "generated": datetime.now().isoformat(),
        "git_sha": get_git_commit(),
        "results_dir": str(results_dir),
        "complete": all(stages[sid]["present"] for sid in MANDATORY_STAGES),
        "n_cells_final": int(adata.n_obs) if adata is not None else None,
        "n_samples_analyzed": (
            int(adata.obs["sample_id"].nunique())
            if adata is not None and "sample_id" in adata.obs.columns else None
        ),
        "n_samples_dropped": len(dropped or {}),
        "stages": stages,
    }
    save_json(manifest, out_dir, "run_manifest")
    return manifest


def resolve_actual_methods(results_dir, step: str) -> str | None:
    """Evidence-derived prose for the method-bearing stages, read from each
    stage's provenance JSON so the report describes what ACTUALLY ran. Returns None for stages
    without a method to resolve (caller falls back to the static description).
    """
    import json
    results_dir = Path(results_dir)
    try:
        if step == "02_ambient":
            files = sorted((results_dir / "02_ambient" / "stats").glob("ambient_run_info__*.json"))
            if not files:
                return None
            rec = json.loads(files[0].read_text())
            method, applied = rec.get("method", "unknown"), bool(rec.get("applied", False))
            return (f"Ambient RNA correction: {method} (applied)."
                    if applied else f"No ambient RNA correction applied (method={method}).")
        if step == "05_integrate":
            f = results_dir / "05_integrate" / "stats" / "integration_method_metadata.json"
            if not f.exists():
                return None
            rec = json.loads(f.read_text())
            methods = rec.get("methods_run", []) or []
            emb = [e for e in rec.get("embeddings_stored", []) if e.startswith("X_") and "umap" not in e.lower()]
            return (f"Integration methods run: {', '.join(methods) if methods else 'none'}"
                    + (f"; embeddings: {', '.join(emb)}." if emb else "."))
        if step == "08_annotate":
            ran = [m for m in ("celltypist", "popv", "marker_score")
                   if list((results_dir / "08_annotate" / m / "stats").glob("annotation_*_run_info.json"))]
            return f"Annotation methods run: {', '.join(ran)}." if ran else None
    except Exception:
        return None
    return None


def render_html_report(
    output_path: Path,
    results_dir: Path,
    adata: ad.AnnData | None,
    attrition_df: pd.DataFrame,
    software_versions: dict,
    dropped: dict | None = None,
) -> None:
    """Render an HTML report from all pipeline outputs."""

    # Dashboard stats
    n_cells_disp = f"{adata.n_obs:,}" if adata is not None else "N/A"
    n_samples = (
        adata.obs.get("sample_id", pd.Series(["?"])).nunique()
        if adata is not None else "N/A"
    )
    # Reconcile the Samples top-line: the surviving samples in the consensus h5ad
    # alone undercount the cohort INPUTS (a sample fully dropped at QC has 0
    # surviving cells and never appears in adata.obs). The dropped inputs are folded
    # back in so the headline reconciles with the Raw attrition total, which spans
    # all inputs.
    _dropped_for_card = dropped or {}
    if not _dropped_for_card and not attrition_df.empty:
        _dropped_for_card = {sid: None for sid in attrition_df.attrs.get("dropped_samples", [])}
    n_dropped = len(_dropped_for_card)
    if adata is not None:
        n_inputs = int(n_samples) + n_dropped
        if n_dropped:
            samples_sub = f"{n_samples} analyzed, {n_dropped} dropped at QC ({n_inputs} inputs)"
        else:
            samples_sub = f"{n_samples} analyzed ({n_inputs} inputs)"
    else:
        samples_sub = "consensus unavailable"
    n_cell_types = (
        adata.obs.get("consensus_label", pd.Series(["?"])).nunique()
        if adata is not None else "N/A"
    )
    agreement_rate = "N/A"
    if adata is not None and "confidence" in adata.obs.columns:
        high_med = adata.obs["confidence"].isin(["high", "medium"]).mean() * 100
        agreement_rate = f"{high_med:.1f}%"

    git_commit = get_git_commit()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # When the consensus h5ad was absent/unloadable AND the operator opted into
    # --allow-missing-consensus, the dashboard degrades to N/A. Surface that
    # loudly with a banner so a reader is never misled by a plausible-looking but
    # consensus-free report.
    consensus_banner = ""
    if adata is None:
        consensus_banner = (
            '<div class="attrition-banner" '
            'style="background:#FBEEE6;border-left:4px solid #E15759;'
            'padding:8px 12px;margin:8px 40px;font-size:0.9em;">'
            '<strong>Consensus annotation unavailable.</strong> The consensus '
            'h5ad could not be loaded, so all dashboard metrics below are N/A and '
            'no cell-type results are shown. This report was generated with '
            '<code>--allow-missing-consensus</code>; it is incomplete.'
            '</div>'
        )

    # Build HTML sections per step
    step_sections = []
    for step_info in PIPELINE_STEPS:
        step_dir = results_dir / step_info["step"]
        stats_html = ""
        if step_info["key_stats_file"]:
            stats_path = step_dir / "stats" / step_info["key_stats_file"]
            if stats_path.exists():
                try:
                    df = pd.read_csv(stats_path, index_col=0)
                    stats_html = df.head(20).to_html(
                        classes="stats-table", border=0, float_format="{:.3f}".format
                    )
                except Exception:
                    pass

        figures_html = ""
        for fig_name in step_info["key_figures"]:
            # Try different subdirs (celltypist, popv, marker_score for step 08)
            for subdir in ["", "celltypist/", "popv/", "marker_score/"]:
                png_path = step_dir / f"{subdir}figures/{fig_name}.png"
                if png_path.exists():
                    data_uri = image_to_data_uri(png_path)
                    figures_html += (
                        f'<div class="figure-item">'
                        f'<img src="{data_uri}" alt="{fig_name}" />'
                        f'<p class="fig-caption">{fig_name.replace("_", " ")}</p>'
                        f'</div>'
                    )
                    break

        # Evidence-derived prose where available; else the static description.
        _actual = resolve_actual_methods(results_dir, step_info["step"])
        _desc = _actual if _actual else step_info["description"]
        step_sections.append(
            f"""
            <section class="step-section" id="step-{step_info['step']}">
              <h2>{step_info['label']}</h2>
              <p class="step-desc">{_desc}</p>
              <div class="figure-gallery">{figures_html}</div>
              {f'<h3>Summary Statistics</h3>{stats_html}' if stats_html else ''}
            </section>
            """
        )

    # Attrition figure — read from WHERE save_fig wrote it (output_path.parent/
    # figures, the task cwd at render time). results_dir/10_report/figures is only
    # populated later by publishDir, and is the fallback for post-hoc rendering.
    atten_png = output_path.parent / "figures" / "cell_attrition_waterfall.png"
    if not atten_png.exists():
        atten_png = results_dir / "10_report" / "figures" / "cell_attrition_waterfall.png"
    atten_html = ""
    if atten_png.exists():
        data_uri = image_to_data_uri(atten_png)
        atten_html = f'<img src="{data_uri}" alt="Cell attrition" class="full-width-fig" />'

    # Dropped-sample attestation banner: a sample fully removed at QC (0 cells
    # post-QC; only a *_qc.pre_qc.h5ad checkpoint survives) is invisible to every
    # downstream stage. State it explicitly so the cohort denominator is auditable.
    dropped = dropped or {}
    if not dropped and not attrition_df.empty:
        dropped = {sid: None for sid in attrition_df.attrs.get("dropped_samples", [])}
    dropped_banner = ""
    if dropped:
        ids = ", ".join(sorted(dropped))
        dropped_banner = (
            f'<div class="attrition-banner" '
            f'style="background:#FBEEE6;border-left:4px solid #E15759;'
            f'padding:8px 12px;margin:8px 0;font-size:0.9em;">'
            f'<strong>{len(dropped)} input sample(s) fully removed at QC '
            f'(0 cells survived):</strong> {ids}. '
            f'Their raw Cell Ranger counts are included in the Raw total; they '
            f'contribute 0 cells to all later stages. See '
            f'<code>dropped_samples.csv</code>.'
            f'</div>'
        )

    # Software version table
    sw_rows = "\n".join(
        f"<tr><td>{pkg}</td><td>{ver}</td></tr>"
        for pkg, ver in sorted(software_versions.items())
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ScForge Downstream Analysis Report</title>
<style>
  :root {{
    --primary: #2C3E50; --accent: #4E79A7; --bg: #f8f9fa; --card: #ffffff;
    --text: #2d2d2d; --border: #dee2e6;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: Arial, Helvetica, sans-serif; font-size: 13px;
          color: var(--text); background: var(--bg); }}
  header {{ background: var(--primary); color: white; padding: 24px 40px; }}
  header h1 {{ font-size: 22px; margin-bottom: 4px; }}
  header p {{ opacity: 0.75; font-size: 12px; }}
  .dashboard {{ display: flex; gap: 16px; padding: 20px 40px;
                flex-wrap: wrap; }}
  .metric-card {{ background: var(--card); border: 1px solid var(--border);
                  border-radius: 6px; padding: 16px 20px; flex: 1; min-width: 140px;
                  text-align: center; }}
  .metric-card .val {{ font-size: 28px; font-weight: bold; color: var(--accent); }}
  .metric-card .lbl {{ font-size: 11px; color: #666; margin-top: 4px; }}
  nav {{ background: var(--card); border-bottom: 1px solid var(--border);
         padding: 10px 40px; position: sticky; top: 0; z-index: 100; }}
  nav a {{ color: var(--accent); text-decoration: none; margin-right: 16px;
           font-size: 12px; }}
  nav a:hover {{ text-decoration: underline; }}
  main {{ padding: 24px 40px; max-width: 1400px; }}
  .step-section {{ margin-bottom: 40px; padding: 20px; background: var(--card);
                   border: 1px solid var(--border); border-radius: 8px; }}
  .step-section h2 {{ font-size: 16px; color: var(--primary); margin-bottom: 4px; }}
  .step-desc {{ font-size: 12px; color: #666; margin-bottom: 12px; }}
  .figure-gallery {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 16px; }}
  .figure-item {{ text-align: center; }}
  .figure-item img {{ max-width: 380px; max-height: 300px; border: 1px solid var(--border);
                      border-radius: 4px; }}
  .fig-caption {{ font-size: 10px; color: #888; margin-top: 4px; }}
  .full-width-fig {{ max-width: 100%; border: 1px solid var(--border); border-radius: 4px; }}
  h3 {{ font-size: 13px; margin: 12px 0 6px; color: var(--primary); }}
  .stats-table {{ border-collapse: collapse; font-size: 11px; width: 100%; }}
  .stats-table th, .stats-table td {{ border: 1px solid var(--border);
                                       padding: 4px 8px; text-align: right; }}
  .stats-table th {{ background: var(--bg); font-weight: bold; text-align: left; }}
  .repro-section {{ background: #f1f3f4; border-radius: 6px; padding: 16px;
                    font-family: monospace; font-size: 11px; }}
  table.sw-table {{ border-collapse: collapse; font-size: 11px; }}
  table.sw-table td {{ padding: 2px 12px; border-bottom: 1px solid var(--border); }}
  footer {{ text-align: center; padding: 20px; color: #999; font-size: 11px;
            border-top: 1px solid var(--border); margin-top: 40px; }}
</style>
</head>
<body>

<header>
  <h1>ScForge HNSCC Downstream Analysis Report</h1>
  <p>Generated: {timestamp} | Git: {git_commit} | Platform: {platform.platform()}</p>
</header>
{consensus_banner}
<div class="dashboard">
  <div class="metric-card">
    <div class="val">{n_cells_disp}</div>
    <div class="lbl">Total cells (final)</div>
  </div>
  <div class="metric-card">
    <div class="val">{n_samples}</div>
    <div class="lbl">Samples<br><span style="font-size:10px;color:#888;">{samples_sub}</span></div>
  </div>
  <div class="metric-card">
    <div class="val">{n_cell_types}</div>
    <div class="lbl">Cell types identified</div>
  </div>
  <div class="metric-card">
    <div class="val">{agreement_rate}</div>
    <div class="lbl">High/medium confidence annotations</div>
  </div>
</div>

<nav>
  <a href="#attrition">Cell Attrition</a>
  {''.join(f'<a href="#step-{s["step"]}">{s["label"]}</a>' for s in PIPELINE_STEPS)}
  <a href="#reproducibility">Reproducibility</a>
</nav>

<main>

<section class="step-section" id="attrition">
  <h2>Cell Attrition Summary</h2>
  <p class="step-desc">Number of cells at each pipeline step.</p>
  {dropped_banner}
  {atten_html}
  {attrition_df.to_html(classes="stats-table", border=0) if not attrition_df.empty else ""}
</section>

{''.join(step_sections)}

<section class="step-section" id="reproducibility">
  <h2>Reproducibility</h2>
  <h3>Software Versions</h3>
  <table class="sw-table">
    <tr><th>Package</th><th>Version</th></tr>
    {sw_rows}
  </table>
  <h3 style="margin-top:12px">Run Info</h3>
  <div class="repro-section">
    Timestamp: {timestamp}<br>
    Git commit: {git_commit}<br>
    Python: {platform.python_version()}<br>
    Platform: {platform.platform()}
  </div>
</section>

</main>

<footer>
  ScForge | HNSCC Single-Cell Analysis Pipeline | {datetime.now().year}
</footer>

</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    LOG.info(f"  HTML report written: {output_path}")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Compile pipeline HTML report")
    parser.add_argument("--consensus", required=True, help="Consensus h5ad from step 09")
    parser.add_argument("--results-dir", required=True, help="Top-level results directory")
    parser.add_argument("--output", default="downstream_report.html")
    parser.add_argument(
        "--allow-missing-consensus", action="store_true",
        help="Do NOT fail when the consensus h5ad is missing/unloadable; emit a "
             "report with a visible 'consensus unavailable' banner instead. By "
             "default a missing consensus is FATAL (a report with no consensus is "
             "scientifically useless and should fail the NF/SLURM task loudly).",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_path = Path(args.output)
    ensure_dirs(output_path.parent / "figures", output_path.parent / "stats")

    LOG.info("=== Step 10: Compile report ===")

    # Load consensus h5ad. A downstream report with NO consensus is
    # scientifically useless (the dashboard degrades to all-N/A), so treat a
    # missing/unloadable consensus as FATAL by default. The --allow-missing-
    # consensus escape hatch turns it into a visible warning banner for
    # diagnostic/partial renders instead of silently exiting 0.
    try:
        adata = sc.read_h5ad(args.consensus)
        LOG.info(f"  Loaded consensus: {adata.n_obs:,} cells")
    except Exception as exc:
        if not args.allow_missing_consensus:
            LOG.error(
                "  Consensus h5ad could not be loaded (%s). Refusing to emit a "
                "blank report. Pass --allow-missing-consensus to override.", exc
            )
            sys.exit(2)
        LOG.warning(
            "  Could not load consensus h5ad (%s); --allow-missing-consensus set, "
            "emitting report with a 'consensus unavailable' banner.", exc
        )
        adata = None

    # Consolidate the now per-sample NAMESPACED stats (`<base>__<sid>.csv`) into
    # cohort CSVs (`<base>_cohort.csv`) so the report's key_stats_file (and the
    # dashboard) read a real cohort view instead of a stale fixed filename.
    cohort_files = consolidate_namespaced_stats(results_dir)
    if cohort_files:
        LOG.info("  Consolidated %d cohort stats file(s) from namespaced per-sample CSVs",
                 len(cohort_files))

    # Build attrition table (also surfaces fully-dropped samples)
    per_sample_counts = _collect_per_sample_counts(results_dir)
    dropped = per_sample_counts.get("dropped", {})
    attrition_df = cohort_attrition_table(per_sample_counts, dropped=dropped)
    fig_attrition_waterfall(attrition_df, output_path.parent)

    # Dropped-sample accounting: explicit record of inputs fully removed at QC.
    drop_record = dropped_samples_record(dropped)
    save_stats(drop_record.set_index("sample_id") if not drop_record.empty else pd.DataFrame(),
               output_path.parent, "dropped_samples")

    # Cohort-level QC drop manifest built directly from the per-sample
    # qc_run_info__<sid>.json records stage 01 writes (dropped==true). This is
    # the authoritative provenance for 0-cell-post-QC drops and is emitted as
    # stats/qc_dropped_samples.csv alongside the report.
    qc_drop_df = build_qc_drop_manifest(results_dir, output_path.parent)
    if not qc_drop_df.empty:
        LOG.info("  QC drop manifest: %d sample(s) dropped (0 cells post-QC): %s",
                 len(qc_drop_df), ", ".join(qc_drop_df["sample_id"].tolist()))
    if dropped:
        LOG.warning("  %d input sample(s) fully removed at QC (0 cells): %s",
                    len(dropped), ", ".join(sorted(dropped)))

    # Full per-cell metadata export
    if adata is not None:
        LOG.info("  Exporting full per-cell metadata...")
        save_stats(adata.obs, output_path.parent, "full_obs_metadata", compressed=True)
        save_stats(attrition_df.set_index("step") if not attrition_df.empty else pd.DataFrame(),
                   output_path.parent, "cell_attrition_summary")

    # Software versions
    sw_versions = get_software_versions()
    save_json(sw_versions, output_path.parent, "software_versions")

    # Run parameters (collect from run_info JSONs).
    #
    # Provenance is read recursively (``**/stats/*run_info*.json``) plus the known
    # method-metadata file, because the method-bearing stages write it in
    # different shapes:
    #   * 02_ambient writes ``stats/ambient_run_info__<sid>.json`` (per-sample);
    #   * 05_integrate writes ``stats/integration_method_metadata.json``;
    #   * 08_annotate writes ``<method>/stats/annotation_<method>_run_info.json``
    #     one dir deeper.
    # The records are aggregated into a list per stage so the per-sample (02) and
    # per-method (08) records are all retained.
    run_params: dict = {
        "timestamp": datetime.now().isoformat(),
        "results_dir": str(results_dir),
    }
    run_params.update(collect_run_provenance(results_dir))
    save_json(run_params, output_path.parent, "run_parameters")

    # Render HTML report FIRST. The run manifest is the run's completeness
    # CERTIFICATE, so it must be the LAST thing written — only after the report
    # actually renders. If rendering dies, no manifest is emitted and the gate
    # correctly reports the run INCOMPLETE.
    LOG.info("  Rendering HTML report...")
    render_html_report(output_path, results_dir, adata, attrition_df, sw_versions,
                       dropped=dropped)

    # Run-completeness gate: emit a machine-checkable run manifest so a downstream
    # validation gate can assert (a) every expected stage is present and (b) the
    # code SHA that produced the report matches the SHA the gate expects. Written
    # LAST so its mere existence proves the report stage finished; 10_report
    # present is then evidence-based (the *.html now exists in out_dir).
    write_run_manifest(results_dir, output_path.parent, adata=adata, dropped=dropped)

    LOG.info("=== Step 10 complete ===")
    LOG.info(f"  Report: {output_path.absolute()}")


if __name__ == "__main__":
    main()
