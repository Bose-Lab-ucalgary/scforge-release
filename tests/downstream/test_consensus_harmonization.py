"""Consensus harmonization and degenerate-method exclusion (09_consensus.py).

The three-annotator consensus (CellTypist / popV / marker):

  * a degenerate method (popV run with no reference returns ALL "Unknown",
    uncertainty 1.0) is detected per method (all-Unknown/all-missing, >~95%
    Unknown) and EXCLUDED from voting, the denominator, and dissent.

  * every method's labels are mapped to a shared COARSE ontology BEFORE
    voting/agreement, and the consensus is computed on the harmonized space,
    so biologically-agreeing calls from INCOMPATIBLE vocabularies (CellTypist
    immune ontology vs popV reference ontology vs marker ScForge labels, e.g.
    "Epithelial cells" vs "Epithelial_Tumor") count as agreement.

Also:
  - confidence-aware vote: on coarse disagreement, prefer the higher-confidence
    call (celltypist_prob / 1-popv_uncertainty / marker_score_max), at minimum
    as the tie-breaker.
  - Cohen's kappa reported on the coarse harmonized labels (pairwise, excluding
    degenerate methods).

Run: .venv/bin/python -m pytest tests/downstream/test_consensus_harmonization.py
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


def _load_consensus():
    """Import 09_consensus.py (leading digit -> not importable by name)."""
    spec = importlib.util.spec_from_file_location(
        "consensus_mod", DS / "09_consensus.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cons():
    return _load_consensus()


# ---------------------------------------------------------------------------
# degenerate (all-Unknown) method excluded from denominator
# ---------------------------------------------------------------------------

def test_all_unknown_method_is_detected_as_degenerate(cons):
    n = 100
    good = pd.Series(["Epithelial cells"] * n)
    degenerate = pd.Series(["Unknown"] * n)
    degen = cons.detect_degenerate_methods(
        {"celltypist": good, "popv": degenerate, "marker": good}
    )
    assert "popv" in degen
    assert "celltypist" not in degen
    assert "marker" not in degen


def test_degenerate_method_excluded_from_denominator_does_not_lower_agreement(cons):
    """popV all-Unknown must NOT count against agreement.

    celltypist and marker map to the SAME coarse class on every cell, so with
    popV excluded the consensus is unanimous (n_methods_agree == n_methods_used
    == 2) and confidence is 'high' -- NOT dragged to medium/low by the
    degenerate third method.
    """
    n = 50
    ct = pd.Series(["Epithelial cells"] * n)        # coarse Epithelial
    pv = pd.Series(["Unknown"] * n)                 # degenerate
    mk = pd.Series(["Epithelial_Tumor"] * n)        # coarse Epithelial
    res = cons.assign_consensus(
        celltypist_labels=ct, popv_labels=pv, marker_labels=mk,
        celltypist_conf=pd.Series([0.9] * n),
        popv_uncertainty=pd.Series([1.0] * n),
        marker_conf=pd.Series([2.0] * n),
    )
    # popV is excluded -> 2 usable methods, both agree on coarse Epithelial
    assert (res["n_methods_used"] == 2).all()
    assert (res["n_methods_agree"] == 2).all()
    assert (res["confidence"] == "high").all()
    assert (res["consensus_coarse"] == "Epithelial").all()


# ---------------------------------------------------------------------------
# different fine strings that map to the SAME coarse class = AGREEMENT
# ---------------------------------------------------------------------------

def test_different_fine_strings_same_coarse_class_count_as_agreement(cons):
    """CellTypist 'Tem/Trm cytotoxic T cells' and marker 'CD8_T_cell' are
    DIFFERENT strings but the SAME coarse class (T_cell) -> agreement, not
    disagreement.  Raw string equality would score this 0%.
    """
    n = 30
    ct = pd.Series(["Tem/Trm cytotoxic T cells"] * n)   # coarse T_cell
    mk = pd.Series(["CD8_T_cell"] * n)                  # coarse T_cell
    # raw-string agreement is 0; harmonized coarse agreement must be 1.0
    coarse_agree = cons.coarse_agreement_rate(
        ct, mk, vocab_a="celltypist", vocab_b="marker"
    )
    assert coarse_agree == pytest.approx(1.0)

    raw_agree = (ct.values == mk.values).mean()
    assert raw_agree == 0.0  # raw string equality scores 0


def test_harmonize_maps_each_vocab_to_coarse(cons):
    assert cons.harmonize_label("Epithelial cells", "celltypist") == "Epithelial"
    assert cons.harmonize_label("Regulatory T cells", "celltypist") == "T_cell"
    assert cons.harmonize_label("Epithelial_Tumor", "marker") == "Epithelial"
    assert cons.harmonize_label("CD8_T_cell", "marker") == "T_cell"
    # Unknown / unmapped -> Unknown sentinel
    assert cons.harmonize_label("Unknown", "popv") == "Unknown"


# ---------------------------------------------------------------------------
# Confidence-aware vote / tie-break
# ---------------------------------------------------------------------------

def test_confidence_breaks_coarse_tie(cons):
    """Two usable methods disagree on coarse class (1 vs 1 tie). The consensus
    must pick the higher-confidence method's coarse class.
    """
    # celltypist says Epithelial (low conf 0.3), marker says T_cell (high conf 3.0)
    res = cons.assign_consensus(
        celltypist_labels=pd.Series(["Epithelial cells"]),
        popv_labels=pd.Series(["Unknown"]),          # degenerate -> excluded
        marker_labels=pd.Series(["CD8_T_cell"]),
        celltypist_conf=pd.Series([0.3]),
        popv_uncertainty=pd.Series([1.0]),
        marker_conf=pd.Series([3.0]),
    )
    assert res["consensus_coarse"].iloc[0] == "T_cell"

    # flip the confidences -> celltypist wins
    res2 = cons.assign_consensus(
        celltypist_labels=pd.Series(["Epithelial cells"]),
        popv_labels=pd.Series(["Unknown"]),
        marker_labels=pd.Series(["CD8_T_cell"]),
        celltypist_conf=pd.Series([0.95]),
        popv_uncertainty=pd.Series([1.0]),
        marker_conf=pd.Series([0.05]),
    )
    assert res2["consensus_coarse"].iloc[0] == "Epithelial"


# ---------------------------------------------------------------------------
# Cohen's kappa on coarse space, degenerate excluded
# ---------------------------------------------------------------------------

def test_coarse_kappa_excludes_degenerate_and_uses_coarse_space(cons):
    n = 40
    # ct and mk perfectly concordant on coarse despite different fine strings
    ct = pd.Series(["Epithelial cells"] * (n // 2) + ["Regulatory T cells"] * (n // 2))
    mk = pd.Series(["Epithelial_Tumor"] * (n // 2) + ["CD8_T_cell"] * (n // 2))
    pv = pd.Series(["Unknown"] * n)  # degenerate

    kappas = cons.coarse_kappa_pairwise(
        {"celltypist": ct, "popv": pv, "marker": mk}
    )
    # popV degenerate -> no pair involving it
    assert "celltypist__vs__marker" in kappas
    assert not any("popv" in k for k in kappas)
    # ct vs mk agree perfectly on coarse -> kappa == 1.0
    assert kappas["celltypist__vs__marker"] == pytest.approx(1.0)
