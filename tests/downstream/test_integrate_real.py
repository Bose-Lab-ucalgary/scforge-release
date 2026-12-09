"""Non-mocked calls of the integration step on a small random AnnData.

Tests that replace harmonypy and scvi with stubs cannot see a harmonypy release that does not accept `device=`. These tests
call the real packages, so a changed dependency API fails here and not in the middle of a cohort run. They are skipped only when the heavy
package is absent (SCFORGE_REQUIRE_HEAVYDEPS=1 makes that a failure).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
ad = pytest.importorskip("anndata")

REPO = Path(__file__).resolve().parents[2]


def _load_integrate():
    sys.path.insert(0, str(REPO / "bin"))
    spec = importlib.util.spec_from_file_location("integrate_real", REPO / "bin" / "05_integrate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["integrate_real"] = mod
    spec.loader.exec_module(mod)
    return mod


def _random_adata(n_cells=300, n_genes=20, seed=0):
    import pandas as pd
    from scipy import sparse

    rng = np.random.default_rng(seed)
    counts = rng.poisson(2.0, size=(n_cells, n_genes)).astype("float32")
    adata = ad.AnnData(X=sparse.csr_matrix(counts))
    adata.var_names = [f"G{i}" for i in range(n_genes)]
    adata.obs_names = [f"c{i}" for i in range(n_cells)]
    adata.obs["sample_id"] = pd.Categorical(np.repeat(["S1", "S2", "S3"], n_cells // 3))
    adata.layers["counts"] = adata.X.copy()
    adata.obsm["X_pca"] = rng.normal(size=(n_cells, 10)).astype("float32")
    return adata


@pytest.mark.heavydep
@pytest.mark.parametrize("dep", ["harmonypy"])
def test_run_harmony_with_the_real_harmonypy(dep):
    pytest.importorskip(dep)
    mod = _load_integrate()
    adata = _random_adata()
    emb = mod.run_harmony(adata, batch_key="sample_id", n_pcs=10)
    assert emb.shape == (adata.n_obs, 10)
    assert np.isfinite(emb).all()


@pytest.mark.heavydep
def test_run_scvi_with_the_real_scvi_tools(tmp_path):
    pytest.importorskip("scvi")
    mod = _load_integrate()
    adata = _random_adata()
    emb, log, _model = mod.run_scvi(adata, batch_key="sample_id", n_latent=5, n_layers=1, n_hidden=16, n_epochs=2)
    assert emb.shape == (adata.n_obs, 5)
    assert np.isfinite(emb).all()


@pytest.mark.heavydep
def test_run_scanvi_with_the_real_scvi_tools_and_the_label_column(tmp_path):
    """scANVI is set up on the lightweight scVI object plus the label column, and its training epochs are logged."""
    pytest.importorskip("scvi")
    import pandas as pd
    mod = _load_integrate()
    adata = _random_adata()
    adata.obs["celltypist_coarse"] = pd.Categorical(np.tile(["T_cell", "Epithelial", "Unknown"], adata.n_obs // 3))
    emb, log, model = mod.run_scvi(adata, batch_key="sample_id", n_latent=5, n_layers=1, n_hidden=16, n_epochs=2)
    semb, slog = mod.run_scanvi(adata, model, n_epochs=2)
    assert semb.shape == (adata.n_obs, 5) and np.isfinite(semb).all()
    assert len(slog) >= 1 and slog[0]["epoch"] == 0
