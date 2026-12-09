"""Tests for scforge/release_tables.py.

The scripts that read the per-sample tables (the figures, the validation scripts) find them through one helper, which
checks that the directory holds the tables and the columns the scripts read.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

REAL = Path(os.environ["HNSCOPE_RELEASE_DIR"]) / "metadata" if os.environ.get("HNSCOPE_RELEASE_DIR") else Path("/nonexistent")


@pytest.fixture(scope="module")
def rt():
    from scforge import release_tables
    return release_tables


def _w(path: Path, header, rows=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\t".join(header) + "\n" + "".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")


COMMON = ["sample_id", "donor_id", "chemistry_kit", "library_is_gex", "hpv_status_flag"]


def make_dir(d: Path, drop: str = "", meta=COMMON) -> Path:
    files = {"metadata.tsv": meta, "metadata_master_full.tsv": meta,
             "study_summary.tsv": ["study", "n_cr_success", "hpv_clinical_pos", "hpv_measured_pos", "median_cells", "n_donors"],
             "hpv_expression_concordance.tsv": ["sample_id", "clin_hpv"]}
    for name, header in files.items():
        if name != drop:
            _w(d / name, header)
    return d


def test_default_dir_is_the_metadata_directory_of_the_release(rt, tmp_path):
    assert rt.default_dir({rt.RELEASE_ENV_VAR: str(tmp_path)}) == tmp_path / "metadata"
    assert rt.default_dir({}) is None


def test_precedence_is_argument_then_environment_then_the_release(rt, tmp_path):
    arg, env, rel = tmp_path / "arg", tmp_path / "env", tmp_path / "rel"
    both = {rt.ENV_VAR: str(env), rt.RELEASE_ENV_VAR: str(rel)}
    assert rt.metadata_dir(str(arg), both) == arg
    assert rt.metadata_dir(None, both) == env
    assert rt.metadata_dir(None, {rt.RELEASE_ENV_VAR: str(rel)}) == rel / "metadata"
    assert rt.metadata_dir("", {rt.ENV_VAR: "", rt.RELEASE_ENV_VAR: str(rel)}) == rel / "metadata"      # blank means unset


def test_nothing_set_is_refused_and_says_what_to_set(rt):
    with pytest.raises(rt.MetadataTablesError, match="HNSCOPE_METADATA_DIR"):
        rt.metadata_dir(None, {})


def test_a_complete_directory_is_accepted(rt, tmp_path):
    assert rt.assert_tables(make_dir(tmp_path / "ok")) == tmp_path / "ok"


def test_a_table_without_the_columns_the_scripts_read_is_refused_and_names_them(rt, tmp_path):
    d = make_dir(tmp_path / "old", meta=["sample_id", "patient_id", "chemistry"])
    with pytest.raises(rt.MetadataTablesError) as e:
        rt.assert_tables(d)
    msg = str(e.value)
    assert "chemistry_kit" in msg and rt.ENV_VAR in msg                 # says what it looked for and how to point elsewhere


def test_a_missing_table_is_refused_and_named(rt, tmp_path):
    d = make_dir(tmp_path / "gap", drop="hpv_expression_concordance.tsv")
    with pytest.raises(rt.MetadataTablesError, match="hpv_expression_concordance.tsv"):
        rt.assert_tables(d)


def test_a_study_summary_without_n_donors_is_refused(rt, tmp_path):
    d = make_dir(tmp_path / "s")
    _w(d / "study_summary.tsv", ["study", "n_cr_success", "hpv_clinical_pos", "hpv_measured_pos", "median_cells"])
    with pytest.raises(rt.MetadataTablesError, match="n_donors"):
        rt.assert_tables(d)


def test_a_broken_symlink_counts_as_missing(rt, tmp_path):
    d = make_dir(tmp_path / "link")
    (d / "hpv_expression_concordance.tsv").unlink()
    (d / "hpv_expression_concordance.tsv").symlink_to(tmp_path / "nowhere.tsv")
    with pytest.raises(rt.MetadataTablesError, match="hpv_expression_concordance.tsv"):
        rt.assert_tables(d)


def test_table_paths_lists_the_tables(rt, tmp_path):
    d = make_dir(tmp_path / "ok")
    paths = rt.table_paths(d)
    assert set(paths) == set(rt.TABLES) and len(rt.TABLES) == 4
    assert all(p.parent == d for p in paths.values())


@pytest.mark.skipif(not REAL.is_dir(), reason="HNSCOPE_RELEASE_DIR is not set")
def test_the_release_tables_pass_the_check(rt):
    assert rt.assert_tables(REAL) == REAL
