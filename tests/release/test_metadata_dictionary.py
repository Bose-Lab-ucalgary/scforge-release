"""Tests for the atlas field dictionary (release/build_metadata_dictionary.py).

The dictionary describes every obs column of the atlas, including the columns annotate_atlas_obs.py adds, so
(1) every column needs a description and a group, (2) the properties of a column (constant, all missing, explicit Unknown
level, ...) are derived from the data, and (3) the donor count comes from ``donor_id``.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("h5py")
pytest.importorskip("anndata")

REPO = Path(__file__).resolve().parents[2]
MODULE = Path(os.environ.get("DICT_MODULE") or REPO / "release" / "build_metadata_dictionary.py")
sys.path.insert(0, str(Path(__file__).resolve().parent))

NEW_COLUMNS = ["donor_id", "chemistry_source", "chemistry_kit", "library_is_gex", "subsite_laterality", "age_years",
               "age_group", "m_canonical", "tnm_prefix", "release_date_canonical", "tissue_class_canonical",
               "mean_reads_per_cell_canonical", "median_genes_per_cell_canonical", "valid_barcode_pct_canonical",
               "sequencing_saturation"]


@pytest.fixture(scope="module")
def bmd():
    spec = importlib.util.spec_from_file_location("build_metadata_dictionary", MODULE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("col", NEW_COLUMNS)
def test_every_new_obs_column_has_a_description_and_a_group(bmd, col):
    assert bmd.DESCRIPTIONS.get(col), col
    assert bmd.GROUPS[col][0] != "Other", col


@pytest.mark.parametrize("col", ["qc_flags", "hpv_status_flag"])
def test_the_columns_an_atlas_may_carry_are_described(bmd, col):
    assert bmd.DESCRIPTIONS.get(col) and bmd.GROUPS[col][0] != "Other", col


def test_no_description_claims_a_column_is_empty(bmd):
    """Emptiness is a property of the DATA (the derived 'all_missing' property says it), not of a hand-written description."""
    claims = [c for c, d in bmd.DESCRIPTIONS.items() if "never populated" in d or "not collected" in d.lower()]
    assert not claims, claims


def test_an_all_missing_column_is_described_as_such_by_the_data(bmd):
    rec = {"column": "ethnicity", "kind": "numeric", "pct_missing": 100.0}
    assert [p["id"] for p in bmd.derive_properties(rec)] == ["all_missing"]


def test_the_properties_are_derived_from_the_values(bmd):
    ids = lambda rec: [p["id"] for p in bmd.derive_properties(rec)]
    assert ids(_rec("x", ["only"])) == ["constant"]
    assert ids(_rec("x", ["a", "Unknown"])) == ["explicit_unknown"]
    assert ids({"column": "x", "kind": "bool", "n_true": 5, "n_cells": 5, "pct_missing": 0.0}) == ["all_true"]
    assert ids({"column": "x", "kind": "numeric", "min": 2.0, "max": 2.0, "pct_missing": 60.0}) == ["constant", "high_missing"]


def test_the_dictionary_carries_no_defect_flags_or_notes_about_values(bmd):
    """Only neutral properties are derived: no severity, no hand-written warning attached to a column."""
    assert not hasattr(bmd, "CAVEATS") and not hasattr(bmd, "NOTES")
    rec = _rec("t_stage", ["T1N0M0", "T2N1M0", "t2n1m0"])
    assert bmd.derive_properties(rec) == []
    for p in bmd.derive_properties(_rec("smoking_status", ["No", "Yes", "Former"])):
        assert "sev" not in p


def test_descriptions_carry_no_dates(bmd):
    for col, d in bmd.DESCRIPTIONS.items():
        assert "2026-" not in d, col


def test_chemistry_is_described_as_cell_ranger_own_chemistry(bmd):
    d = bmd.DESCRIPTIONS["chemistry"]
    assert "Cell Ranger" in d and "chemistry_kit" in d


def _rec(col, values):
    return {"column": col, "kind": "categorical", "n_used": len(values), "pct_missing": 0.0,
            "values": [[v, 10, 1.0] for v in values]}


def test_donors_are_counted_on_donor_id_when_the_obs_has_it(bmd, tmp_path):
    import test_annotate_atlas_obs as T
    spec = importlib.util.spec_from_file_location("annotate_atlas_obs", REPO / "release" / "annotate_atlas_obs.py")
    pao = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pao
    spec.loader.exec_module(pao)
    src = T.make_atlas(tmp_path / "orig" / "a.h5ad")
    master = T.write_master(T.master_frame(), tmp_path / "m.tsv")
    dst = tmp_path / "annotated.h5ad"
    pao.apply_annotation(src, dst, master)

    before = bmd.build(src)
    assert before["donor_basis"] == "patient_id"

    after = bmd.build(dst)
    master_df = T.master_frame()
    n_donors = master_df[master_df.sample_id.isin(T.SAMPLES)]["donor_id"].nunique()
    assert after["donor_basis"] == "donor_id"
    assert after["n_donors"] == n_donors
    assert after["n_patient_labels"] == master_df[master_df.sample_id.isin(T.SAMPLES)]["patient_id"].nunique()
    cols = {c["column"]: c for c in after["columns"]}
    assert cols["donor_id"]["group"] != "Other" and cols["chemistry_kit"]["description"]
    assert after["n_obs_columns"] == before["n_obs_columns"] + 6          # 7 new columns of the synthetic master, minus qc_flags, which the release leaves out


def test_main_writes_both_dictionary_files(bmd, tmp_path, monkeypatch):
    import json
    import test_annotate_atlas_obs as T
    src = T.make_atlas(tmp_path / "orig" / "a.h5ad")
    out = tmp_path / "run" / "deeper"                                       # created
    monkeypatch.setattr(sys, "argv", ["build_metadata_dictionary.py", "--atlas", str(src), "--outdir", str(out)])
    bmd.main()
    assert sorted(p.name for p in out.iterdir()) == ["atlas_metadata_dictionary.json", "atlas_metadata_dictionary.tsv"]
    a = json.loads((out / "atlas_metadata_dictionary.json").read_text())
    assert "notes" not in a and "n_flagged" not in a and "n_patients" not in a
    assert all("properties" in c and "flags" not in c for c in a["columns"])
    assert a["atlas_path"] == "a.h5ad"                                       # the name only: no site path in the file
    assert (out / "atlas_metadata_dictionary.tsv").read_text().startswith("column\tgroup\t")
