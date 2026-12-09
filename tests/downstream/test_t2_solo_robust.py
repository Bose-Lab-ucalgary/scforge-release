"""SOLO degrades gracefully and never crashes the per-sample doublet stage.

`sc.pp.highly_variable_genes(flavor="seurat_v3")` inside run_solo can raise loess
`ValueError: There are other near singularities ...` on a degenerate sample; the HVG
call sits INSIDE run_solo's try/except, so the stage does not fail.

Contract:
- run_solo NEVER raises; returns (scores, calls, ok). ok=False on any internal
  failure (HVG loess singularity, scVI/SOLO error, scvi-tools absent).
- On failure the consensus must fall back to SCRUBLET-ONLY (not AND-with-zeros,
  which would silently disable doublet removal for that sample).

Run: .venv/bin/python -m pytest tests/downstream/test_t2_solo_robust.py -q
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sc = pytest.importorskip("scanpy")
ad = pytest.importorskip("anndata")
sparse = pytest.importorskip("scipy.sparse")

REPO = Path(__file__).resolve().parents[2]
_DS = REPO / "bin"
sys.path.insert(0, str(_DS))


def _load(mod_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(mod_name, _DS / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


dd = _load("doublet_detection", "03_doublet_detection.py")


def _tiny_adata(n=50, g=30, seed=0):
    rng = np.random.default_rng(seed)
    X = sparse.csr_matrix(rng.poisson(1.0, size=(n, g)).astype("float32"))
    a = ad.AnnData(X=X)
    a.obs_names = [f"c{i}" for i in range(n)]
    a.var_names = [f"g{i}" for i in range(g)]
    a.obs["sample_id"] = "SAMP"
    return a


def test_run_solo_returns_ok_false_on_hvg_singularity(monkeypatch):
    """The loess singularity (raised by seurat_v3 HVG) is caught -> ok=False,
    no exception."""
    a = _tiny_adata()

    def boom(*args, **kwargs):
        raise ValueError(b"There are other near singularities as well. 0.031008")

    monkeypatch.setattr(sc.pp, "highly_variable_genes", boom)

    out = dd.run_solo(a)
    assert len(out) == 3, "run_solo must return (scores, calls, ok)"
    scores, calls, ok = out
    assert ok is False
    assert scores.shape[0] == a.n_obs
    assert not np.asarray(calls).any()


def test_run_scrublet_degrades_on_tiny_sample(monkeypatch):
    """Tiny samples (e.g. ~28 cells) make Scrublet's internal PCA raise
    `n_components=N must be between 1 and min(...)` after its gene filter shrinks
    the matrix. run_scrublet must NOT crash — return no-doublets (cells kept),
    3-tuple, NaN threshold."""
    import scrublet as scr

    def boom(self, *args, **kwargs):
        raise ValueError("n_components=27 must be between 1 and min(n_samples, n_features)=20")

    monkeypatch.setattr(scr.Scrublet, "scrub_doublets", boom)

    a = _tiny_adata(n=28, g=40)
    out = dd.run_scrublet(a)
    assert len(out) == 3, "run_scrublet must return (scores, calls, threshold)"
    scores, calls, thr = out
    assert scores.shape[0] == a.n_obs
    assert not np.asarray(calls).any()


def test_run_scrublet_handles_none_predicted(monkeypatch):
    """Scrublet returns predicted=None when it can't auto-threshold — must not
    crash on .sum(); degrade to no-doublets."""
    import scrublet as scr

    def returns_none(self, *args, **kwargs):
        self.threshold_ = 0.5
        return np.zeros(self._counts_obs.shape[0] if hasattr(self, "_counts_obs") else 28), None

    monkeypatch.setattr(scr.Scrublet, "scrub_doublets", returns_none)
    a = _tiny_adata(n=28, g=40)
    scores, calls, thr = dd.run_scrublet(a)
    assert not np.asarray(calls).any()


def test_fig_umap_overlay_caps_pca_on_tiny_sample(tmp_path):
    """fig_umap_overlay hardcoded n_comps=30; on a ~28-cell sample sklearn PCA
    raises n_components>n_cells. Must cap n_comps and complete without raising."""
    a = _tiny_adata(n=28, g=40)
    a.obs["scrublet_score"] = np.zeros(a.n_obs)
    a.obs["consensus_doublet"] = False
    (tmp_path / "figures").mkdir(parents=True, exist_ok=True)
    dd.fig_umap_overlay(a, tmp_path)  # must not raise
    assert "X_umap" in a.obsm


def test_run_solo_ok_false_when_scvi_absent(monkeypatch):
    """scvi-tools unavailable -> ok=False, graceful."""
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "scvi" or name.startswith("scvi."):
            raise ImportError("no scvi")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    scores, calls, ok = dd.run_solo(_tiny_adata())
    assert ok is False and not np.asarray(calls).any()
