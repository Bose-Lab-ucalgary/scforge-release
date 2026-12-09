"""Batched seurat_v3 HVG degrades to pooled on the loess singularity.

select_hvg's sc.pp.highly_variable_genes(flavor="seurat_v3", batch_key="sample_id")
runs a PER-BATCH loess that raises ValueError("There are other near singularities ...")
on degenerate/tiny samples. select_hvg then falls back to POOLED HVG (no batch_key):
one loess over all cells.

Run: .venv/bin/python -m pytest tests/downstream/test_t2_hvg_robust.py -q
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
_DS = REPO / "bin"
sys.path.insert(0, str(_DS))


def _load(mod_name, filename):
    spec = importlib.util.spec_from_file_location(mod_name, _DS / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


norm = _load("normalize_hvg", "04_normalize_hvg.py")


def test_select_hvg_falls_back_to_pooled_on_loess_failure(monkeypatch):
    rng = np.random.default_rng(0)
    X = sparse.csr_matrix(rng.poisson(2.0, size=(120, 40)).astype("float32"))
    a = ad.AnnData(X=X)
    a.obs["sample_id"] = pd.Categorical((["s1", "s2", "s3"] * 120)[:120])

    real_hvg = sc.pp.highly_variable_genes
    seen = []

    def patched(adata, **kw):
        seen.append(kw.get("batch_key"))
        if kw.get("batch_key") is not None:
            raise ValueError(b"There are other near singularities as well. 1.8e-06")
        return real_hvg(adata, **kw)

    monkeypatch.setattr(sc.pp, "highly_variable_genes", patched)

    out = norm.select_hvg(a, n_top_genes=10)
    assert "sample_id" in seen, "should attempt batched HVG first"
    assert None in seen, "must fall back to pooled (batch_key=None) on loess failure"
    assert int(out.var["highly_variable"].sum()) > 0


def _write_sample(tmp_path, sid, n, g=30):
    rng = np.random.default_rng(abs(hash(sid)) % 10_000)
    X = sparse.csr_matrix(rng.poisson(1.0, size=(n, g)).astype("float32"))
    a = ad.AnnData(X=X)
    a.obs["sample_id"] = sid
    a.var_names = [f"g{i}" for i in range(g)]
    p = tmp_path / f"{sid}_qc.h5ad"
    a.write_h5ad(p)
    return str(p)


def test_merge_samples_drops_below_min_cells(tmp_path):
    """Degenerate samples (< MIN_CELLS_PER_SAMPLE post-QC cells) must be dropped
    from the merge (with accounting), not carried into the cohort where their
    per-batch loess/PCA breaks downstream."""
    files = [
        _write_sample(tmp_path, "BIG1", 100),
        _write_sample(tmp_path, "TINY", 5),     # below floor -> dropped
        _write_sample(tmp_path, "BIG2", 80),
    ]
    merged = norm.merge_samples(files, None)
    assert merged.n_obs == 180, "tiny sample's cells must be excluded"
    assert set(merged.obs["sample_id"].unique()) == {"BIG1", "BIG2"}
    assert merged.uns["merge_dropped_samples"].get("TINY") == 5
    assert merged.uns["merge_min_cells"] == norm.MIN_CELLS_PER_SAMPLE
