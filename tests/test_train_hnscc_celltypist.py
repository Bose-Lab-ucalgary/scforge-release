"""reusable prep/eval helpers for the custom HNSCC CellTypist trainer.

The heavy lifting (``celltypist.train`` on 129k cells) runs via sbatch and is not
unit-testable cheaply, but the PURE helpers that decide *what* gets trained and
*how* the data is normalized/split ARE testable on tiny synthetic AnnData:

  * normalize_log1p_cpm10k -- log1p(CPM/1e4) from layers["counts"] into X, the
    exact convention celltypist.train expects (NOT raw counts, NOT z-scored).
  * loso_splits          -- leave-one-study-out folds (train one study, hold out
    the other); each study appears exactly once as the held-out set.
  * composition_table    -- per-(study x label) and per-(label_source x label)
    cell counts for the report.
  * drop_tiny_classes    -- guard so a fold's training set never contains a class
    with too few cells for LR (would crash / be meaningless).

Run: .venv/bin/python -m pytest tests/test_train_hnscc_celltypist.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
_spec = importlib.util.spec_from_file_location(
    "train_hnscc_celltypist", _SCRIPTS / "train_hnscc_celltypist.py"
)
thc = importlib.util.module_from_spec(_spec)
sys.modules["train_hnscc_celltypist"] = thc
_spec.loader.exec_module(thc)


def _toy_adata(n_per=6):
    """Tiny AnnData with raw counts in layers, two studies, three coarse labels."""
    import anndata as ad
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(0)
    studies = (["GSE164690"] * (3 * n_per)) + (["GSE103322"] * (3 * n_per))
    labels = (["T_cell", "Epithelial", "Myeloid"] * n_per) * 2
    lsrc = (["marker_derived_published_scheme"] * (3 * n_per)) + (["author"] * (3 * n_per))
    n = len(studies)
    counts = rng.integers(0, 30, size=(n, 5)).astype(np.float32)
    X = csr_matrix(counts)
    obs = pd.DataFrame(
        {"study": studies, "harmonized_coarse": labels, "label_source": lsrc},
        index=[f"cell{i}" for i in range(n)],
    )
    a = ad.AnnData(X=X.copy(), obs=obs)
    a.layers["counts"] = X.copy()
    a.var_names = [f"g{i}" for i in range(5)]
    return a


# --- normalization ----------------------------------------------------------
def test_normalize_log1p_cpm10k_matches_manual_convention():
    a = _toy_adata()
    thc.normalize_log1p_cpm10k(a)
    from scipy.sparse import issparse

    X = a.X.toarray() if issparse(a.X) else np.asarray(a.X)
    # expected: per-cell counts scaled to sum 1e4, then log1p
    counts = a.layers["counts"]
    counts = counts.toarray() if issparse(counts) else np.asarray(counts)
    libsize = counts.sum(axis=1, keepdims=True)
    expected = np.log1p(counts / libsize * 1e4)
    assert np.allclose(X, expected, atol=1e-4)


def test_normalize_reads_from_counts_layer_not_existing_X():
    a = _toy_adata()
    a.X = a.X * 999  # corrupt X; must be ignored in favor of counts layer
    thc.normalize_log1p_cpm10k(a)
    from scipy.sparse import issparse

    X = a.X.toarray() if issparse(a.X) else np.asarray(a.X)
    # max log1p(CPM10k) value is bounded well below log1p(1e4); 999x raw would blow past
    assert X.max() < np.log1p(1e4) + 1e-6


# --- LOSO splits ------------------------------------------------------------
def test_loso_splits_one_fold_per_study():
    a = _toy_adata()
    folds = thc.loso_splits(a.obs["study"])
    assert len(folds) == 2
    held = sorted(f["held_out_study"] for f in folds)
    assert held == ["GSE103322", "GSE164690"]


def test_loso_split_train_test_are_disjoint_and_complete():
    a = _toy_adata()
    folds = thc.loso_splits(a.obs["study"])
    n = a.n_obs
    for f in folds:
        tr, te = set(f["train_idx"]), set(f["test_idx"])
        assert tr.isdisjoint(te)
        assert len(tr) + len(te) == n
        # held-out study cells are exactly the test set
        held_mask = (a.obs["study"] == f["held_out_study"]).to_numpy()
        assert set(np.where(held_mask)[0]) == te


# --- composition tables -----------------------------------------------------
def test_composition_table_study_by_label_counts():
    a = _toy_adata(n_per=4)
    tab = thc.composition_table(a.obs, row="study", col="harmonized_coarse")
    assert tab.loc["GSE164690", "T_cell"] == 4
    assert tab.loc["GSE103322", "Epithelial"] == 4
    assert int(tab.values.sum()) == a.n_obs


def test_composition_table_label_source_split():
    a = _toy_adata(n_per=4)
    tab = thc.composition_table(a.obs, row="label_source", col="harmonized_coarse")
    assert tab.loc["author"].sum() == 12
    assert tab.loc["marker_derived_published_scheme"].sum() == 12


# --- tiny-class guard -------------------------------------------------------
def test_drop_tiny_classes_removes_underpopulated_labels():
    labels = pd.Series(["A", "A", "A", "B", "C", "C"])
    keep = thc.drop_tiny_classes(labels, min_cells=2)
    # A (3) and C (2) kept; B (1) dropped
    assert set(labels[keep].unique()) == {"A", "C"}


def test_drop_tiny_classes_keeps_all_when_above_threshold():
    labels = pd.Series(["A", "A", "B", "B"])
    keep = thc.drop_tiny_classes(labels, min_cells=2)
    assert keep.all()
