"""Stage 06 integration eval is cohort-scale safe.

These tests assert the cohort-safe contract: a stratified lightweight subsample
helper exists, caps cell count, never deep-copies, and selection still works
(sc.pp.neighbors is not run on the FULL adata).

Fast: tiny synthetic data only. No 52GB h5ad, no real scVI/Leiden.
Run: .venv/bin/python -m pytest tests/downstream/test_t3_integration_eval.py -q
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

REPO = Path(__file__).resolve().parents[2]
_DS = REPO / "bin"
sys.path.insert(0, str(_DS))


def _load(mod_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(mod_name, _DS / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


ie = _load("integration_eval", "06_integration_eval.py")


def _big_adata(n=4000, seed=0):
    """Many cells, 6 batches, harmony+scVI embeddings, heavy X+layers+raw
    to make a full .copy() obviously wasteful vs a lightweight subsample."""
    rng = np.random.default_rng(seed)
    X = rng.poisson(1.0, size=(n, 300)).astype("float32")
    adata = ad.AnnData(X)
    adata.layers["counts"] = X.copy()
    adata.raw = adata
    adata.obs["sample_id"] = pd.Categorical(
        rng.integers(0, 6, size=n).astype(str)
    )
    adata.obsm["X_pca"] = rng.normal(size=(n, 50)).astype("float32")
    adata.obsm["X_harmony"] = rng.normal(size=(n, 10)).astype("float32")
    adata.obsm["X_scVI"] = rng.normal(size=(n, 10)).astype("float32")
    return adata


def test_eval_subsample_helper_exists_and_caps_and_is_lightweight():
    """A stratified lightweight-subsample helper must exist, cap n_obs at
    max_cells, hit every batch, carry the embeddings, and NOT carry the
    heavy X/layers/raw (proves it's not adata.copy()+subset)."""
    assert hasattr(ie, "_eval_subsample"), (
        "no lightweight subsample helper; eval still runs on full cohort"
    )
    adata = _big_adata()
    sub = ie._eval_subsample(
        adata,
        embedding_keys=["X_harmony", "X_scVI"],
        batch_key="sample_id",
        label_key=None,
        max_cells=500,
        seed=42,
    )
    # capped
    assert sub.n_obs <= 500, f"subsample not capped: {sub.n_obs} > 500"
    # stratified: every batch represented
    assert set(sub.obs["sample_id"].unique()) == set(adata.obs["sample_id"].unique())
    # carries embeddings used by scib
    assert "X_harmony" in sub.obsm and "X_scVI" in sub.obsm
    assert sub.obsm["X_harmony"].shape[1] == 10
    # lightweight: did NOT drag the heavy modalities along
    assert "counts" not in sub.layers, "subsample copied layers['counts'] (full-copy anti-pattern)"
    assert sub.raw is None, "subsample copied .raw (full-copy anti-pattern)"
    # original untouched (no in-place neighbors pollution)
    assert "neighbors" not in adata.uns
    assert "connectivities" not in adata.obsp


def test_eval_subsample_returns_all_when_small():
    adata = _big_adata(n=120)
    sub = ie._eval_subsample(
        adata, ["X_harmony", "X_scVI"], "sample_id", None, max_cells=100000, seed=0
    )
    assert sub.n_obs == 120


@pytest.mark.heavydep("scib")          # the weighted score needs the scib metrics; without them the ranking has no score
def test_selection_ranking_works_on_subsample_metrics():
    """Metrics computed on the lightweight subsample still yield a weighted
    (not order_fallback) selection — the ranking is what 06 needs."""
    adata = _big_adata(n=2000)
    sub = ie._eval_subsample(
        adata, ["X_harmony", "X_scVI"], "sample_id", None, max_cells=400, seed=1
    )
    df = ie.evaluate_all_methods(
        sub, methods=["harmony", "scVI"], batch_key="sample_id", label_key=None
    )
    assert not df.empty, "no metrics from subsample"
    scores = ie.compute_overall_score(df)
    best = scores["overall_score"].idxmax()
    _text, reason = ie.selection_justification(
        best, scores, ["harmony", "scVI"], 0.6, 0.4
    )
    assert reason == "weighted_score"
    assert best in {"harmony", "scVI"}
