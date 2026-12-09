"""Stage 06 integration selection computes REAL batch metrics.

When Theis `scib` is installed, the selection yields a non-empty metrics_df
(rather than degrading to order_fallback).

Fast: tiny synthetic data, no popV/scib over the 4.58GB reference.
Run: .venv/bin/python -m pytest tests/downstream/test_t2_integration_eval.py -q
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


def _tiny_two_method_adata(seed: int = 0):
    """120 cells, 2 batches, harmony+scVI embeddings, NO cell-type label."""
    rng = np.random.default_rng(seed)
    n = 120
    X = rng.poisson(1.0, size=(n, 50)).astype("float32")
    adata = ad.AnnData(X)
    adata.obs["sample_id"] = pd.Categorical((["a"] * 60) + (["b"] * 60))
    adata.obsm["X_harmony"] = rng.normal(size=(n, 10)).astype("float32")
    adata.obsm["X_scVI"] = rng.normal(size=(n, 10)).astype("float32")
    return adata


def test_evaluate_all_methods_returns_real_batch_metrics():
    """scib (Theis) installed, no label_key => NON-empty metrics_df with >=1
    finite batch-correction metric per method."""
    adata = _tiny_two_method_adata()
    df = ie.evaluate_all_methods(
        adata, methods=["harmony", "scVI"], batch_key="sample_id", label_key=None
    )
    assert not df.empty, "metrics_df is empty: scib calls were all swallowed"
    assert set(df.index) == {"harmony", "scVI"}
    batch_cols = [c for c in ("ASW_label/batch", "ASW_batch", "graph_conn") if c in df.columns]
    assert batch_cols, f"no batch-correction metric column produced; got {list(df.columns)}"
    assert df[batch_cols].notna().any().any(), "all batch metrics are NaN"


def test_selection_reason_is_label_free_enum_not_weighted_score():
    """Stage 06 is PRE-annotation, so selection_reason is
    one of the label-free enum and is NEVER 'weighted_score'/'bio_conservation'
    (those imply a bio/label benchmark that did not run; reserved for 06b).

    The label-free panel is the production selector; the scib batch metrics on
    tiny synthetic data may all be constant -> degenerate, which is a valid
    outcome here."""
    adata = _tiny_two_method_adata()
    metrics = ie.evaluate_label_free(
        adata,
        methods=["harmony", "scVI"],
        embedding_keys={"harmony": "X_harmony", "scVI": "X_scVI"},
        batch_key="sample_id",
    )
    scores = ie.compute_overall_score(metrics)
    best, reason, info = ie.select_best_method(scores, ["harmony", "scVI"])
    assert reason in {
        "batch_plus_structure", "batch_only", "structure_only",
        "near_tie", "degenerate",
    }
    assert reason not in {"weighted_score", "bio_conservation"}
    assert best in {"harmony", "scVI"}
    assert info["label_key_used"] is None
