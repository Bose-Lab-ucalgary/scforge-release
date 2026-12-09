"""run_pca scales only the HVG subset, not the full gene matrix.

`sc.pp.scale(adata, zero_center=True)` on the FULL ~20k-gene cohort object would
force a dense matrix (zero-centering kills sparsity). PCA only uses the HVGs, and
per-gene (z-score) scaling is independent across columns, so scaling an HVG-subset
copy yields the same X_pca while leaving the merged `.X` as sparse log-normalized
expression.

No downstream stage consumes the scaled full-gene `.X`:
  05 integrate  -> X_pca (obsm) + layers["counts"]
  06 eval / 07  -> obsm embeddings only
  08 annotate   -> rebuilds from layers["counts"]; plots use .raw (log-norm)
  11 cnv        -> layers["counts"]
so the contract is: X stays log-norm.

Run: .venv/bin/python -m pytest tests/downstream/test_normalize_pca_memory.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
ad = pytest.importorskip("anndata")
sc = pytest.importorskip("scanpy")
sparse = pytest.importorskip("scipy.sparse")

REPO = Path(__file__).resolve().parents[2]
_MOD = REPO / "bin" / "04_normalize_hvg.py"
_spec = importlib.util.spec_from_file_location("normalize_hvg", _MOD)
sys.path.insert(0, str(_MOD.parent))
norm = importlib.util.module_from_spec(_spec)
sys.modules["normalize_hvg"] = norm
_spec.loader.exec_module(norm)


def _toarray(X):
    return X.toarray() if sparse.issparse(X) else np.asarray(X)


def _make_adata(n_cells=40, n_genes=15, n_hvg=6, seed=0):
    """Tiny log-normalized AnnData with a counts layer and an HVG flag."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson(4, size=(n_cells, n_genes)).astype("float32")
    adata = ad.AnnData(X=sparse.csr_matrix(counts))
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.var["highly_variable"] = np.array(
        [True] * n_hvg + [False] * (n_genes - n_hvg)
    )
    return adata


def _reference_pca(adata, n_comps):
    """Reference: scale ALL genes in place, then PCA (which uses HVGs)."""
    ref = adata.copy()
    sc.pp.scale(ref, max_value=10, zero_center=True)
    sc.pp.pca(ref, n_comps=n_comps, svd_solver="arpack", random_state=norm.RANDOM_SEED)
    return ref.obsm["X_pca"]


def test_run_pca_does_not_mutate_X():
    """.X must remain the log-normalized (non-negative) matrix, not z-scored."""
    a = _make_adata()
    x_before = _toarray(a.X).copy()
    out = norm.run_pca(a, n_comps=5)
    x_after = _toarray(out.X)
    assert np.allclose(x_after, x_before), ".X was mutated by run_pca (scaled)"
    assert (x_after >= 0).all(), ".X has negatives -> it was z-scored, not log-norm"


def test_run_pca_preserves_genes_and_counts_layer():
    a = _make_adata()
    out = norm.run_pca(a, n_comps=5)
    assert out.n_vars == 15, "gene set was subset (CNV needs full genes)"
    assert "counts" in out.layers, "counts layer dropped"
    assert _toarray(out.layers["counts"]).shape == (40, 15)


def test_run_pca_matches_full_scale_reference():
    """X_pca equals the full-scale-then-PCA reference up to per-PC sign."""
    a = _make_adata()
    ref_pca = _reference_pca(a, n_comps=5)
    out = norm.run_pca(a, n_comps=5)
    got = out.obsm["X_pca"]
    assert got.shape == ref_pca.shape
    for j in range(got.shape[1]):
        same = np.allclose(got[:, j], ref_pca[:, j], atol=1e-4)
        flipped = np.allclose(got[:, j], -ref_pca[:, j], atol=1e-4)
        assert same or flipped, f"PC{j} differs from full-scale reference"
