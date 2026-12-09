"""Cohort-scale UMAP does not duplicate the full AnnData.

fig_cell_cycle_umap (04) and compute_umap (05) run UMAP on a bare AnnData holding
ONLY the embedding (a copy of X + layers['counts'] + .raw would be hundreds of GB at
1.86M cells).

These tests cover the lightweight path: UMAP is produced correctly even when the
AnnData carries heavy layers/raw that must NOT be copied.

Run: .venv/bin/python -m pytest tests/downstream/test_t2_umap_memory.py -q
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


def _load(mod_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(mod_name, _DS / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _heavy_adata(n=200, g=60, seed=0):
    """AnnData with an embedding AND heavy layers/raw that must NOT be copied."""
    rng = np.random.default_rng(seed)
    X = sparse.csr_matrix(rng.poisson(1.0, size=(n, g)).astype("float32"))
    a = ad.AnnData(X=X)
    a.obs_names = [f"c{i}" for i in range(n)]
    a.layers["counts"] = X.copy()
    a.raw = a
    a.obs["phase"] = (["G1", "S", "G2M"] * n)[:n]
    a.obsm["X_pca"] = rng.normal(size=(n, 20)).astype("float32")
    return a


def test_compute_umap_full_size_when_small(tmp_path):
    integ = _load("integ", "05_integrate.py")
    a = _heavy_adata(n=120)
    out = integ.compute_umap(a, "X_pca", "X_umap_test", n_neighbors=15, max_cells=200)
    assert out.obsm["X_umap_test"].shape == (a.n_obs, 2)
    finite = np.isfinite(out.obsm["X_umap_test"]).all(axis=1)
    assert int(finite.sum()) == a.n_obs  # no subsample below the cap


def test_compute_umap_subsamples_above_cap(tmp_path):
    """At scale the full-cohort UMAP segfaults; compute on a subsample and store
    full-size with NaN for the cells not in the subsample."""
    integ = _load("integ", "05_integrate.py")
    a = _heavy_adata(n=200)
    out = integ.compute_umap(a, "X_pca", "X_umap_test", n_neighbors=15, max_cells=50)
    assert out.obsm["X_umap_test"].shape == (200, 2)
    finite = np.isfinite(out.obsm["X_umap_test"]).all(axis=1)
    assert int(finite.sum()) == 50, "exactly the subsample has coords; rest NaN"


def test_fig_cell_cycle_umap_runs_at_scale(tmp_path):
    norm = _load("normalize_hvg", "04_normalize_hvg.py")
    a = _heavy_adata(n=200)
    (tmp_path / "figures").mkdir(parents=True, exist_ok=True)
    norm.fig_cell_cycle_umap(a, tmp_path)  # subsamples internally; must not raise


def test_the_batch_mixing_density_uses_the_finite_umap_points():
    """A cohort UMAP is NaN outside its subsample: the density panel draws the finite points."""
    import importlib.util
    import sys
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import anndata as ad
    import numpy as np
    import pandas as pd
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "bin"))
    spec = importlib.util.spec_from_file_location("integrate_density", repo / "bin" / "05_integrate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(0)
    n = 300
    umap = rng.normal(size=(n, 2))
    umap[150:] = np.nan                                    # cells outside the subsample
    a = ad.AnnData(X=np.zeros((n, 2), dtype="float32"))
    a.obs["sample_id"] = pd.Categorical(np.tile(["S1", "S2", "S3"], n // 3))
    a.obsm["X_umap_harmony"] = umap
    calls = {"contour": 0}
    orig = mod.plt.Axes.contour

    def counting(self, *args, **kwargs):
        calls["contour"] += 1
        return orig(self, *args, **kwargs)
    mod.plt.Axes.contour = counting
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            mod.fig_batch_mixing_density(a, ["harmony"], Path(td))
    finally:
        mod.plt.Axes.contour = orig
    assert calls["contour"] == 3                           # one density contour set per sample
