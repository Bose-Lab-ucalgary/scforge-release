"""CellTypist annotation hardening (08_annotate.py).

The cohort is a MIXED-COMPARTMENT HNSCC tumor (malignant epithelial + CAF +
endothelial + immune) and CellTypist runs an IMMUNE-ONLY model
(Immune_All_Low/High) on ALL cells, so the annotation applies:

  A. Probability gating  -- cells with celltypist_prob < threshold are relabelled
     "Unknown"; the numeric probability is ALWAYS retained.

  B. majority_voting=True -- the CellTypist call must request majority voting and
     the consumed primary label must be the majority-voting column.

  C. Compartment restriction -- the immune model's FINE labels are applied ONLY to
     immune-compartment cells; non-immune cells get their (coarse) compartment
     label, never an immune subtype. The `hnscc_reference` hook takes a
     tissue-matched custom model.

  D. Empirical marker cutoff -- the marker "Unknown" cutoff adapts to the
     score distribution (valley between the two modes of a bimodal distribution)
     instead of a hard 0.1.

Run: .venv/bin/python -m pytest tests/downstream/test_celltypist_hardening.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

REPO = Path(__file__).resolve().parents[2]
DS = REPO / "bin"
sys.path.insert(0, str(DS))


def _load_annotate():
    """Import 08_annotate.py (leading digit -> not importable by name)."""
    spec = importlib.util.spec_from_file_location("annotate_mod", DS / "08_annotate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ann = _load_annotate()


# ===========================================================================
# A. Probability gating
# ===========================================================================

def test_gate_low_confidence_relabels_below_threshold():
    labels = pd.Series(["Epithelial cells", "Regulatory T cells", "B cells"])
    probs = pd.Series([0.95, 0.20, 0.60])
    gated = ann.gate_low_confidence_labels(labels, probs, threshold=0.5)
    assert list(gated) == ["Epithelial cells", "Unknown", "B cells"]


def test_gate_low_confidence_retains_probability():
    # Gating must never touch the numeric probability column.
    labels = pd.Series(["A", "B"])
    probs = pd.Series([0.1, 0.9])
    gated = ann.gate_low_confidence_labels(labels, probs, threshold=0.5)
    # the prob Series we passed in is unchanged
    assert list(probs) == [0.1, 0.9]
    # and the low-prob cell became Unknown (label-only effect)
    assert gated.iloc[0] == "Unknown"
    assert gated.iloc[1] == "B"


def test_gate_threshold_is_configurable():
    labels = pd.Series(["A", "A"])
    probs = pd.Series([0.55, 0.45])
    # threshold 0.6 should gate both
    gated = ann.gate_low_confidence_labels(labels, probs, threshold=0.6)
    assert list(gated) == ["Unknown", "Unknown"]


def test_default_prob_threshold_constant_exists():
    from scforge.config import CELLTYPIST_PROB_THRESHOLD
    assert 0.0 < CELLTYPIST_PROB_THRESHOLD < 1.0


# ===========================================================================
# B. majority_voting=True
# ===========================================================================

def test_build_celltypist_kwargs_sets_majority_voting():
    kwargs = ann.build_celltypist_call_kwargs()
    assert kwargs.get("majority_voting") is True


def test_primary_label_column_is_majority_voting():
    # Given a predicted_labels frame with both an over-clustering column and a
    # majority_voting column, the majority-voting column must be selected.
    pred_df = pd.DataFrame({
        "celltypist_Immune_All_Low_predicted_labels": ["X", "Y"],
        "celltypist_Immune_All_Low_over_clustering": ["0", "1"],
        "celltypist_Immune_All_Low_majority_voting": ["A", "B"],
    })
    col = ann.select_primary_label_column(pred_df)
    assert "majority_voting" in col


def test_primary_label_column_falls_back_to_predicted_labels():
    pred_df = pd.DataFrame({
        "celltypist_Immune_All_Low_predicted_labels": ["X", "Y"],
        "celltypist_Immune_All_Low_over_clustering": ["0", "1"],
    })
    col = ann.select_primary_label_column(pred_df)
    assert "predicted_labels" in col


# ===========================================================================
# C. Compartment restriction (immune model only on immune cells)
# ===========================================================================

def test_celltypist_coarse_uses_immune_ontology_map():
    # "Epithelial cells" is a CellTypist immune-ontology label that maps to the
    # non-immune coarse class Epithelial -- NOT Unknown (the ScForge-keyed
    # COARSE_CELL_TYPES map would give all-Unknown).
    labels = pd.Series(["Epithelial cells", "Regulatory T cells", "Fibroblasts"])
    coarse = ann.celltypist_coarse_labels(labels)
    assert list(coarse) == ["Epithelial", "T_cell", "Fibroblast"]


def test_celltypist_coarse_passes_through_already_coarse_labels():
    # The custom whole-object HNSCC model emits ScForge coarse classes DIRECTLY
    # (e.g. "Epithelial", "T_cell"), not immune-ontology names. Those must pass
    # through unchanged -- NOT be forced to Unknown by the immune-ontology map.
    labels = pd.Series(["Epithelial", "T_cell", "Pericyte", "Fibroblast", "NK"])
    coarse = ann.celltypist_coarse_labels(labels)
    assert list(coarse) == ["Epithelial", "T_cell", "Pericyte", "Fibroblast", "NK"]


def test_immune_compartment_membership():
    # Coarse classes split cleanly into immune vs non-immune.
    coarse = pd.Series(["T_cell", "Epithelial", "Myeloid", "Fibroblast",
                        "B_cell", "Endothelial", "NK", "Pericyte"])
    is_immune = ann.is_immune_compartment(coarse)
    assert list(is_immune) == [True, False, True, False, True, False, True, False]


def test_immune_fine_labels_not_applied_to_non_immune_cells():
    # Fine immune labels from the immune model; coarse compartment per cell.
    fine = pd.Series(["Regulatory T cells", "Tem/Trm cytotoxic T cells",
                      "Macrophages", "B cells"])
    # Compartment call (from marker_coarse or fallback): cells 1 and 3 are NOT
    # immune even though the immune model gave them an immune fine label.
    compartment = pd.Series(["T_cell", "Epithelial", "Myeloid", "Fibroblast"])
    out = ann.restrict_immune_model_labels(fine, compartment)
    # immune-compartment cells keep their fine immune label
    assert out.iloc[0] == "Regulatory T cells"
    assert out.iloc[2] == "Macrophages"
    # non-immune cells are replaced with their coarse compartment label, never
    # an immune subtype
    assert out.iloc[1] == "Epithelial"
    assert out.iloc[3] == "Fibroblast"
    assert "T cells" not in out.iloc[1]
    assert "B cells" not in out.iloc[3]


def test_compartment_prefers_existing_marker_coarse():
    # When obs already carries a compartment call (marker_coarse), use it.
    obs = pd.DataFrame({
        "marker_coarse": ["Epithelial", "T_cell", "Fibroblast"],
    })
    comp = ann.derive_compartment(obs, adata=None)
    assert list(comp) == ["Epithelial", "T_cell", "Fibroblast"]


# ===========================================================================
# D. Empirical marker cutoff
# ===========================================================================

def test_empirical_cutoff_splits_bimodal_at_valley():
    rng = np.random.default_rng(0)
    low = rng.normal(-0.5, 0.1, 500)
    high = rng.normal(0.8, 0.1, 500)
    scores = np.concatenate([low, high])
    cut = ann.empirical_score_cutoff(scores)
    # The valley of this bimodal distribution sits between the two modes,
    # nowhere near the arbitrary hard 0.1.
    assert -0.5 < cut < 0.8
    assert abs(cut - 0.1) > 0.05  # adapts, not pinned at 0.1


def test_empirical_cutoff_unimodal_does_not_overcut():
    # A single broad mode (no clear negative population): cutoff should not
    # carve away most of the distribution.
    rng = np.random.default_rng(1)
    scores = rng.normal(0.3, 0.2, 1000)
    cut = ann.empirical_score_cutoff(scores)
    # fewer than half the cells fall below the cutoff
    assert (scores < cut).mean() < 0.5
