"""Unit tests for the HNSCC reference preparation helpers (label harmonization + gating)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
_spec = importlib.util.spec_from_file_location(
    "build_hnscc_reference", _SCRIPTS / "build_hnscc_reference.py"
)
bhr = importlib.util.module_from_spec(_spec)
sys.modules["build_hnscc_reference"] = bhr
_spec.loader.exec_module(bhr)


# --- coarse class space must match the pipeline config exactly --------------
def test_coarse_class_space_matches_pipeline_config():
    cfg = importlib.util.spec_from_file_location(
        "dscfg", _SCRIPTS.parent / "scforge" / "config.py"
    )
    m = importlib.util.module_from_spec(cfg)
    cfg.loader.exec_module(m)
    assert bhr.COARSE_CLASSES == set(m.COARSE_CELL_TYPES.values())
    assert bhr.IMMUNE_COARSE == set(m.IMMUNE_COARSE_TYPES)
    assert bhr.COARSE_UNKNOWN == m.COARSE_UNKNOWN


# --- Puram author-label harmonization ---------------------------------------
@pytest.mark.parametrize("is_cancer,nc,exp_fine,exp_coarse", [
    (True, "0", "Malignant", "Epithelial"),
    (True, "Fibroblast", "Malignant", "Epithelial"),   # cancer flag wins
    (False, "Fibroblast", "Fibroblast", "Fibroblast"),
    (False, "-Fibroblast", "Fibroblast", "Fibroblast"),  # author typo
    (False, "T cell", "T_cell", "T_cell"),
    (False, "B cell", "B_cell", "B_cell"),
    (False, "Endothelial", "Endothelial", "Endothelial"),
    (False, "Mast", "Mast_cell", "Mast"),
    (False, "Macrophage", "Macrophage", "Myeloid"),
    (False, "Dendritic", "Dendritic_cell", "Myeloid"),
    (False, "myocyte", "UNMAPPED", "UNMAPPED"),          # no coarse class
    (False, "weird_unknown", "UNMAPPED", "UNMAPPED"),    # unseen -> not forced
])
def test_harmonize_puram_label(is_cancer, nc, exp_fine, exp_coarse):
    assert bhr.harmonize_puram_label(is_cancer, nc) == (exp_fine, exp_coarse)


@pytest.mark.parametrize("name,exp", [
    ("HN28_P15_D06_S330_comb", "HN28"),
    ("HNSCC20_P3_G06_S78_comb", "HNSCC20"),
    ("HNSCC_17_P9_E08_S56_comb", "HNSCC17"),
    ("HNSCC_combo1_HNSCC_ComboP1_F11", "HNSCC_combo_control"),
])
def test_puram_patient(name, exp):
    assert bhr._puram_patient(name) == exp


# --- marker classifier gating + CD45 guardrail ------------------------------
def test_classify_clear_winner_kept():
    scores = {"T_cell": 0.9, "B_cell": 0.1, "Epithelial": 0.0}
    assert bhr.classify_by_markers(scores, "immune") == ("T_cell", "T_cell")


def test_classify_low_score_gated_to_unknown():
    scores = {"T_cell": 0.05, "B_cell": 0.0}
    assert bhr.classify_by_markers(scores, "immune") == ("Unknown", "Unknown")


def test_classify_small_margin_gated_to_unknown():
    scores = {"T_cell": 0.30, "NK": 0.28}  # margin 0.02 < 0.10
    assert bhr.classify_by_markers(scores, "immune") == ("Unknown", "Unknown")


def test_cd45_guardrail_blocks_epithelial_in_immune_compartment():
    # CD45+ cell scoring highest for Epithelial must NOT be called epithelial.
    scores = {"Epithelial": 0.9, "T_cell": 0.1}
    assert bhr.classify_by_markers(scores, "immune") == ("Unknown", "Unknown")


def test_cd45_guardrail_blocks_immune_in_nonimmune_compartment():
    scores = {"T_cell": 0.9, "Epithelial": 0.1}
    assert bhr.classify_by_markers(scores, "nonimmune") == ("Unknown", "Unknown")


def test_cd45n_allows_stromal():
    scores = {"Fibroblast": 0.9, "T_cell": 0.0}
    assert bhr.classify_by_markers(scores, "nonimmune") == ("Fibroblast", "Fibroblast")


def test_empty_scores_unknown():
    assert bhr.classify_by_markers({}, None) == ("Unknown", "Unknown")


# --- filename parsing -------------------------------------------------------
@pytest.mark.parametrize("stem,exp", [
    ("GSM5017021_HN01_PBL", ("HN01", "PBL", "immune")),
    ("GSM5017022_HN01_CD45p", ("HN01", "Tumor", "immune")),
    ("GSM5017023_HN01_CD45n", ("HN01", "Tumor", "nonimmune")),
    ("GSM5017099_HN18_CD45n", ("HN18", "Tumor", "nonimmune")),
])
def test_parse_kurten_filename(stem, exp):
    assert bhr.parse_kurten_filename(stem) == exp


def test_parse_kurten_filename_bad():
    assert bhr.parse_kurten_filename("garbage") is None


# --- patient HPV/site table integrity ---------------------------------------
def test_kurten_patient_table_matches_published_split():
    hpv_pos = [p for p, (h, _) in bhr.KURTEN_PATIENTS.items() if h == "positive"]
    hpv_neg = [p for p, (h, _) in bhr.KURTEN_PATIENTS.items() if h == "negative"]
    assert sorted(hpv_pos) == ["HN12", "HN13", "HN14", "HN16", "HN17", "HN18"]
    assert len(hpv_neg) == 12
    # all HPV+ are oropharynx (per Supp Table 1)
    assert all(bhr.KURTEN_PATIENTS[p][1] == "oropharynx" for p in hpv_pos)


def test_markdown_tables_need_no_optional_package():
    import pandas as pd

    s = pd.Series({"T_cell": 3, "NK": 1}, name="n")
    out = bhr._md_table(s)
    assert out.splitlines()[0].startswith("| ") and "T_cell" in out and "---" in out
    pivot = pd.pivot_table(pd.DataFrame({"a": ["x", "x", "y"], "b": ["p", "q", "p"], "v": [1, 2, 3]}),
                           index="a", columns="b", values="v", aggfunc="count", fill_value=0)
    assert "| a | p | q |" in bhr._md_table(pivot)
