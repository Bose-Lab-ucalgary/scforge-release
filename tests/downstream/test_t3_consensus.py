"""Cohort-scale memory safety for stage 09 consensus.

Stage 09 is pure obs work: it never reads X/layers/.raw. It rebinds the working
base (no full AnnData copy of X + layers['counts','counts_raw','decontaminated']
+ .raw + obsm/obsp) and builds the per-patient figure input with a lightweight
obs-only helper.

This test asserts that helper exists and carries no heavy payload.

Run: python -m pytest tests/downstream/test_t3_consensus.py -q
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
ad = pytest.importorskip("anndata")
sparse = pytest.importorskip("scipy.sparse")

REPO = Path(__file__).resolve().parents[2]
DS = REPO / "bin"
sys.path.insert(0, str(DS))


def _load_consensus():
    spec = importlib.util.spec_from_file_location("consensus_mod_t3", DS / "09_consensus.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["consensus_mod_t3"] = mod
    spec.loader.exec_module(mod)
    return mod


def _heavy_adata(n=200, g=30):
    """Tiny AnnData mimicking the cohort payload: sparse X, 3 layers, .raw, obsm.
    The per-patient figure must NOT duplicate any of this."""
    rng = np.random.default_rng(0)
    X = sparse.random(n, g, density=0.2, format="csr", random_state=0, dtype="float32")
    a = ad.AnnData(X=X)
    a.layers["counts"] = X.copy()
    a.layers["counts_raw"] = X.copy()
    a.layers["decontaminated"] = X.copy()
    a.raw = a
    a.obsm["X_pca"] = rng.standard_normal((n, 10)).astype("float32")
    a.obsm["X_umap"] = rng.standard_normal((n, 2)).astype("float32")
    a.obs["sample_id"] = pd.Categorical(rng.choice(["s1", "s2", "s3"], size=n))
    a.obs["patient_id"] = pd.Categorical(rng.choice(["p1", "p2"], size=n))
    a.obs["consensus_label"] = pd.Categorical(rng.choice(["Epithelial", "T_cell"], size=n))
    return a


def test_lightweight_obs_view_has_no_X_or_layers():
    """A helper must build the per-patient composition input as an obs-only,
    X-free, layer-free, raw-free, obsm-free AnnData -- never adata.copy()."""
    cons = _load_consensus()
    assert hasattr(cons, "lightweight_obs_adata"), (
        "stage 09 must expose lightweight_obs_adata(adata, obs_cols, rename=None) "
        "instead of adata.copy() for the per-patient figure"
    )
    a = _heavy_adata()
    view = cons.lightweight_obs_adata(
        a, obs_cols=["consensus_label", "patient_id"], rename={"patient_id": "sample_id"}
    )
    # Same cells, relabel applied.
    assert view.n_obs == a.n_obs
    assert "sample_id" in view.obs.columns
    assert (view.obs["sample_id"].astype(str).values
            == a.obs["patient_id"].astype(str).values).all()
    # NO heavy payload duplicated.
    assert view.n_vars == 0 or view.X is None or view.X.nnz == 0, "view must not carry X"
    assert len(view.layers) == 0, "view must not carry layers"
    assert view.raw is None, "view must not carry .raw"
    assert "X_pca" not in view.obsm, "view must not carry obsm"
