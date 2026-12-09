"""
Shared I/O, logging, and statistics utilities for the ScForge downstream pipeline.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

# ============================================================================
# LOGGING
# ============================================================================

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger with timestamped console output."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ============================================================================
# I/O
# ============================================================================

def load_h5ad(path: str | Path, logger: logging.Logger | None = None) -> ad.AnnData:
    """Load an h5ad file with logging."""
    path = Path(path)
    if logger:
        logger.info(f"Loading h5ad: {path}")
    adata = sc.read_h5ad(path)
    if logger:
        logger.info(f"  {adata.n_obs:,} cells x {adata.n_vars:,} genes")
    return adata


def save_h5ad(adata: ad.AnnData, path: str | Path, logger: logging.Logger | None = None) -> None:
    """Save an h5ad file with logging."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if logger:
        logger.info(f"Saving h5ad: {path} ({adata.n_obs:,} cells x {adata.n_vars:,} genes)")
    adata.write_h5ad(path, compression="gzip")


def load_cellranger_matrix(
    cellranger_dir: str | Path,
    use_filtered: bool = True,
    logger: logging.Logger | None = None,
) -> ad.AnnData:
    """
    Load a Cell Ranger output directory into AnnData.

    Parameters
    ----------
    cellranger_dir:  Root of a Cell Ranger sample output (contains outs/).
    use_filtered:    If True, loads filtered_feature_bc_matrix; else raw.
    """
    cellranger_dir = Path(cellranger_dir)
    matrix_type = "filtered_feature_bc_matrix" if use_filtered else "raw_feature_bc_matrix"

    # Support both direct matrix dir and outs/ subdir layouts
    candidate_paths = [
        cellranger_dir / "outs" / matrix_type,
        cellranger_dir / matrix_type,
    ]
    matrix_path = None
    for p in candidate_paths:
        if p.exists():
            matrix_path = p
            break

    if matrix_path is None:
        raise FileNotFoundError(
            f"Could not find {matrix_type} under {cellranger_dir}. "
            f"Searched: {candidate_paths}"
        )

    if logger:
        logger.info(f"Loading Cell Ranger matrix from {matrix_path}")
    adata = sc.read_10x_mtx(str(matrix_path), var_names="gene_symbols", cache=False)
    # HPV genes share gene_names across all 8 strains (E6/E7/E1/... appear once
    # per type), so plain gene_symbols + var_names_make_unique() would mangle
    # them into E6/E6-1/... by row order, destroying reliable strain identity
    # in the analysis object. Relabel HPV features to their unique, strain-
    # qualified gene_id (HPV16_E6); human genes keep their symbols.
    if "gene_ids" in adata.var.columns:
        gene_ids = adata.var["gene_ids"].astype(str)
        # Anchor HPV detection on the reference id convention `HPV<digits>_<gene>`
        # (e.g. HPV16_E6, HPV16_E1_E4) emitted by the hybrid reference GTF — NOT
        # a bare "HPV" prefix. A human symbol that merely starts with "HPV" must
        # never be mislabeled / clobbered by its gene_id. The strain-number group
        # also preserves HPV16_E6 vs HPV18_E6 as distinct features.
        is_hpv = gene_ids.str.match(r"^HPV\d+_").to_numpy()
        if is_hpv.any():
            new_names = adata.var_names.to_numpy().astype(object).copy()
            new_names[is_hpv] = gene_ids.to_numpy()[is_hpv]
            adata.var_names = new_names
    adata.var_names_make_unique()

    # Load Cell Ranger QC metrics if available
    metrics_path = None
    for p in [
        cellranger_dir / "outs" / "metrics_summary.csv",
        cellranger_dir / "metrics_summary.csv",
    ]:
        if p.exists():
            metrics_path = p
            break

    if metrics_path is not None:
        cr_metrics = pd.read_csv(metrics_path)
        # Store as uns so it travels with the object
        adata.uns["cellranger_metrics"] = cr_metrics.to_dict(orient="records")[0]

    if logger:
        logger.info(f"  Loaded {adata.n_obs:,} cells x {adata.n_vars:,} genes")
    return adata


def ensure_dirs(*paths: str | Path) -> None:
    """Create one or more directories (including parents) if they don't exist."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


# ============================================================================
# SOFTWARE VERSION CAPTURE
# ============================================================================

# import-name -> distribution-name, only where they differ (PyPI dist != module).
_DIST_NAME = {"sklearn": "scikit-learn", "scvi": "scvi-tools"}


def _resolve_version(import_name: str) -> str:
    """Resolve a package version robustly.

    'unknown' would leak for packages that ship no module-level
    ``__version__`` (e.g. scrublet) even though they are installed and their
    distribution metadata knows the version -- making run_info provenance lie.
    Resolution order: (1) importlib.metadata for the distribution (works without
    a module __version__); (2) module ``__version__``; (3) 'unknown' if importable
    but truly version-less; 'not installed' if the import fails.
    """
    import importlib
    from importlib import metadata as _md

    dist = _DIST_NAME.get(import_name, import_name)
    try:
        return _md.version(dist)
    except _md.PackageNotFoundError:
        pass  # no matching distribution; fall back to the module
    except Exception:
        pass  # be defensive: never let provenance collection raise
    try:
        mod = importlib.import_module(import_name.split(".")[0])
    except ImportError:
        return "not installed"
    return getattr(mod, "__version__", None) or "unknown"


def get_software_versions() -> dict[str, str]:
    """Collect versions of key packages used in the pipeline (provenance)."""
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    packages = [
        "anndata", "scanpy", "numpy", "pandas", "scipy",
        "sklearn", "matplotlib", "seaborn",
        "scvi", "celltypist", "harmonypy",
        "scrublet", "celda", "popv", "scib",
    ]
    for pkg in packages:
        versions[pkg] = _resolve_version(pkg)
    return versions


# ============================================================================
# CELL ATTRITION TRACKER
# ============================================================================

class AttritionTracker:
    """Track cell counts through pipeline steps for waterfall reporting."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def record(
        self,
        step: str,
        cells_in: int,
        cells_out: int,
        reason: str = "",
    ) -> None:
        self.records.append(
            {
                "step": step,
                "cells_in": cells_in,
                "cells_out": cells_out,
                "cells_removed": cells_in - cells_out,
                "pct_removed": 100.0 * (cells_in - cells_out) / max(cells_in, 1),
                "reason": reason,
                "timestamp": datetime.now().isoformat(),
            }
        )

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def save(self, path: str | Path) -> None:
        self.to_dataframe().to_csv(path, index=False)


# ============================================================================
# STATISTICS HELPERS
# ============================================================================

def mad(values: np.ndarray | pd.Series) -> float:
    """Compute Median Absolute Deviation (scaled to match SD under normality)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    return float(np.median(np.abs(arr - np.median(arr))) * 1.4826)


def to_h5ad_safe_str(series: pd.Series, fill: str = "") -> pd.Series:
    """Coerce an object/NaN-mixed label column to a uniform str Series h5py can write.

    h5py refuses to serialize object columns mixing `str` + `float('nan')` ("Can't
    implicitly convert non-string objects to strings"). Render missing as ``fill`` and
    cast everything to str. Shared by the var re-attach (04) and the malignant_call
    write (11) so the coercion lives in one place.
    """
    return series.where(series.notna(), fill).astype(str)


def summarize_column(series: pd.Series, prefix: str = "") -> dict[str, float]:
    """Compute descriptive stats for a numeric Series."""
    pref = f"{prefix}_" if prefix else ""
    return {
        f"{pref}n": series.count(),
        f"{pref}mean": series.mean(),
        f"{pref}median": series.median(),
        f"{pref}sd": series.std(),
        f"{pref}mad": mad(series),
        f"{pref}min": series.min(),
        f"{pref}p05": series.quantile(0.05),
        f"{pref}p25": series.quantile(0.25),
        f"{pref}p75": series.quantile(0.75),
        f"{pref}p95": series.quantile(0.95),
        f"{pref}max": series.max(),
    }


def compute_qc_summary_per_sample(
    adata: ad.AnnData, sample_key: str = "sample_id"
) -> pd.DataFrame:
    """Compute per-sample QC metric summaries."""
    metrics = ["n_genes_by_counts", "total_counts", "pct_counts_mt",
               "pct_counts_ribo", "pct_counts_hb"]
    rows = []
    for sample in adata.obs[sample_key].unique():
        sub = adata[adata.obs[sample_key] == sample]
        row: dict[str, Any] = {"sample_id": sample, "n_cells": sub.n_obs}
        for m in metrics:
            if m in sub.obs.columns:
                row.update(summarize_column(sub.obs[m], prefix=m))
        rows.append(row)
    return pd.DataFrame(rows).set_index("sample_id")


def cohen_kappa(y1: pd.Series, y2: pd.Series) -> float:
    """Compute Cohen's kappa between two categorical Series."""
    from sklearn.metrics import cohen_kappa_score
    common = y1.index.intersection(y2.index)
    return cohen_kappa_score(y1.loc[common], y2.loc[common])


# ============================================================================
# TIMING CONTEXT MANAGER
# ============================================================================

class Timer:
    """Simple context manager to time code blocks."""

    def __init__(self, label: str, logger: logging.Logger | None = None) -> None:
        self.label = label
        self.logger = logger
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self.elapsed = time.perf_counter() - self._start
        msg = f"{self.label} completed in {self.elapsed:.1f}s"
        if self.logger:
            self.logger.info(msg)
        else:
            print(msg)


# ============================================================================
# SMALL HELPERS SHARED BY THE METADATA AND RELEASE SCRIPTS
# ============================================================================

def sha256_file(path: Path | str, chunk: int = 1 << 22) -> str:
    """Hex sha256 of a file, read in ``chunk``-byte blocks."""
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def hdf5_str(x: Any) -> str:
    """A string from an HDF5 value: bytes are decoded as UTF-8, anything else goes through ``str``."""
    return x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x)


def load_stage_gsa_study():
    """Import ``bin/stage_gsa_study.py`` (not a package) for its SSL / User-Agent network setup and XLSX downloader."""
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "bin" / "stage_gsa_study.py"
    spec = importlib.util.spec_from_file_location("stage_gsa_study", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
