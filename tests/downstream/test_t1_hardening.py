"""Downstream hardening, isolated as pure functions so they test fast (no heavy
scanpy compute):

A. Stage 06 integration selection provenance. When scIB metrics can't be computed
   (scib absent / all metrics fail), the selection falls back to
   ``available_methods[0]`` (first by LIST ORDER), and the recorded justification
   says it was an order-fallback; it does not claim a score-based choice.

C. Stage 02 ``build_cellbender_command(cuda=True)`` appends ``--cuda`` to the
   cellbender argv and ``--nv`` to the ``apptainer exec`` flags (before the sif),
   so the container sees the GPU; ``--nv`` is present iff cuda is requested.

Run: .venv/bin/python -m pytest tests/downstream/test_t1_hardening.py -q
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("scanpy")
pytest.importorskip("anndata")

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
amb = _load("ambient_rna", "02_ambient_rna.py")


# ---------------------------------------------------------------------------
# A. Stage 06 selection provenance
# ---------------------------------------------------------------------------
def test_justification_order_fallback_states_order():
    """Empty scores (metrics uncomputable) => must NOT claim a weighted score."""
    text, reason = ie.selection_justification(
        best_method="harmony",
        scores_df=pd.DataFrame(),
        available_methods=["harmony", "scvi"],
        bio_weight=0.6,
        batch_weight=0.4,
    )
    assert reason == "order_fallback"
    assert "highest weighted overall score" not in text.lower()
    assert "order" in text.lower()  # must disclose it was list-order, not a metric


def test_justification_score_based_when_metrics_present():
    """Real metrics => score-based justification with the numeric score."""
    scores = pd.DataFrame(
        {"overall_score": [0.71, 0.50]}, index=["scvi", "harmony"]
    )
    text, reason = ie.selection_justification(
        best_method="scvi",
        scores_df=scores,
        available_methods=["harmony", "scvi"],
        bio_weight=0.6,
        batch_weight=0.4,
    )
    assert reason == "weighted_score"
    assert "0.71" in text


# ---------------------------------------------------------------------------
# C. CellBender --nv GPU passthrough
# ---------------------------------------------------------------------------
_SIF = "cellbender_0.3.0.sif"


def test_cellbender_cuda_adds_nv_passthrough(tmp_path):
    raw = tmp_path / "raw.h5"
    raw.write_text("x")
    out = tmp_path / "out.h5"
    cmd = amb.build_cellbender_command(
        _SIF, raw, out, expected_cells=5000, epochs=150, cuda=True
    )
    assert "--cuda" in cmd
    assert "--nv" in cmd, "--cuda without --nv => container sees no GPU device"
    sif_idx = cmd.index(str(Path(_SIF).resolve()))
    assert cmd.index("--nv") < sif_idx, "--nv must be an apptainer exec flag (before the sif)"


def test_cellbender_cpu_has_no_nv(tmp_path):
    cmd = amb.build_cellbender_command(
        _SIF, tmp_path / "r.h5", tmp_path / "o.h5", expected_cells=5000, epochs=150, cuda=False
    )
    assert "--nv" not in cmd
    assert "--cuda" not in cmd
