"""consensus confidence tiers must state the effective voter
count. A single usable voter must NOT be reported with the same tier as a
genuine multi-method disagreement; and 3 agreeing methods must be 'high'.

Run: python -m pytest tests/downstream/test_t2_consensus.py -q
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
    spec = importlib.util.spec_from_file_location("consensus_mod_t2", DS / "09_consensus.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["consensus_mod_t2"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cons():
    return _load_consensus()


def test_single_usable_voter_is_not_labelled_low(cons):
    """Only CellTypist is usable (popV + marker all-Unknown -> degenerate).
    The tier must reflect single-voter semantics, NOT 'low' (which means an
    actual multi-method conflict). It must be distinguishable from 'low'."""
    n = 12
    ct = pd.Series(["Epithelial cells"] * n)   # coarse Epithelial
    pv = pd.Series(["Unknown"] * n)            # degenerate
    mk = pd.Series(["Unknown"] * n)            # degenerate
    res = cons.assign_consensus(
        celltypist_labels=ct, popv_labels=pv, marker_labels=mk,
        celltypist_conf=pd.Series([0.9] * n),
        popv_uncertainty=pd.Series([1.0] * n),
        marker_conf=pd.Series([0.0] * n),
    )
    assert (res["n_methods_used"] == 1).all()
    assert (res["consensus_coarse"] == "Epithelial").all()
    # A single voter is its own tier, never "low".
    tiers = set(res["confidence"].unique())
    assert tiers == {"single_method"}, f"single voter mislabelled: {tiers}"
    assert "low" not in tiers
    assert "high" not in tiers
    assert "medium" not in tiers


def test_single_method_distinct_from_genuine_conflict(cons):
    """A genuine 2-voter DISagreement (each calls a different coarse class) is
    'low'; a 1-voter call is 'single_method'. The two must differ so a reader
    can tell 'unopposed lone call' from 'methods fought and no majority'."""
    # 2 usable voters, opposite coarse classes, equal confidence -> no majority
    conflict = cons.assign_consensus(
        celltypist_labels=pd.Series(["Epithelial cells"]),  # coarse Epithelial
        popv_labels=pd.Series(["Unknown"]),                 # degenerate
        marker_labels=pd.Series(["CD8_T_cell"]),            # coarse T_cell
        celltypist_conf=pd.Series([0.5]),
        popv_uncertainty=pd.Series([1.0]),
        marker_conf=pd.Series([0.5]),  # _conf_scale score: 0.5/1.5 ~= 0.333
    )
    assert int(conflict["n_methods_used"].iloc[0]) == 2
    assert int(conflict["n_methods_agree"].iloc[0]) == 1
    assert conflict["confidence"].iloc[0] == "low"

    single = cons.assign_consensus(
        celltypist_labels=pd.Series(["Epithelial cells"]),
        popv_labels=pd.Series(["Unknown"]),
        marker_labels=pd.Series(["Unknown"]),
        celltypist_conf=pd.Series([0.5]),
        popv_uncertainty=pd.Series([1.0]),
        marker_conf=pd.Series([0.0]),
    )
    assert int(single["n_methods_used"].iloc[0]) == 1
    assert single["confidence"].iloc[0] == "single_method"
    assert single["confidence"].iloc[0] != conflict["confidence"].iloc[0]


def test_three_agreeing_methods_are_high(cons):
    """Once a real 3rd voter exists, 3/3 coarse agreement -> 'high'."""
    n = 8
    ct = pd.Series(["Epithelial cells"] * n)   # coarse Epithelial
    pv = pd.Series(["Epithelial"] * n)         # coarse Epithelial (popv vocab)
    mk = pd.Series(["Epithelial_Tumor"] * n)   # coarse Epithelial
    res = cons.assign_consensus(
        celltypist_labels=ct, popv_labels=pv, marker_labels=mk,
        celltypist_conf=pd.Series([0.9] * n),
        popv_uncertainty=pd.Series([0.1] * n),  # low uncertainty -> high conf
        marker_conf=pd.Series([2.0] * n),
    )
    assert (res["n_methods_used"] == 3).all()
    assert (res["n_methods_agree"] == 3).all()
    assert (res["confidence"] == "high").all()


def test_two_of_three_agree_is_medium(cons):
    """2/3 coarse agreement (third dissents) -> 'medium'."""
    res = cons.assign_consensus(
        celltypist_labels=pd.Series(["Epithelial cells"]),  # Epithelial
        popv_labels=pd.Series(["Epithelial"]),              # Epithelial
        marker_labels=pd.Series(["CD8_T_cell"]),            # T_cell (dissent)
        celltypist_conf=pd.Series([0.8]),
        popv_uncertainty=pd.Series([0.2]),
        marker_conf=pd.Series([2.0]),
    )
    assert int(res["n_methods_used"].iloc[0]) == 3
    assert int(res["n_methods_agree"].iloc[0]) == 2
    assert res["confidence"].iloc[0] == "medium"
    assert res["consensus_coarse"].iloc[0] == "Epithelial"
