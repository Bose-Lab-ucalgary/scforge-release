"""scforge.validation_io: where the validation scripts find their inputs and put their outputs.

Pinned: every input comes from a named environment variable (or its command-line twin); a missing one raises with the
variable name and the README section; the atlas and the metadata tables are found under ``HNSCOPE_RELEASE_DIR``, the
release as downloaded, which directly holds ``metadata/`` and ``atlas/`` (a parent of it is refused); a metadata
directory without the tables or columns the scripts read is refused; the shared readers return the values the scripts compute from the file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from release_support import write_release_tables
from scforge import release_tables as rt
from scforge import validation_io as vio


def _env(**kw):
    return {k: str(v) for k, v in kw.items()}


# ------------------------------------------------------------------------------------ environment
def test_missing_variable_names_the_variable_and_the_readme_section():
    with pytest.raises(vio.MissingInput) as e:
        vio.out_dir(environ={})
    msg = str(e.value)
    assert "HNSCOPE_OUT_DIR" in msg and "README.md" in msg and vio.README_SECTION in msg
    with pytest.raises(vio.MissingInput) as e:
        vio.atlas_path(environ={})
    assert "HNSCOPE_RELEASE_DIR" in str(e.value) and "--atlas" in str(e.value)
    with pytest.raises(vio.MissingInput) as e:
        vio.input_file("puram_reference/x.h5ad", environ={})
    assert "HNSCOPE_INPUTS_DIR" in str(e.value) and "README.md" in str(e.value)


def test_blank_variable_counts_as_unset():
    with pytest.raises(vio.MissingInput):
        vio.out_dir(environ={"HNSCOPE_OUT_DIR": "   "})


def test_command_line_value_wins_over_the_environment(tmp_path):
    assert vio.out_dir(str(tmp_path / "a"), environ={"HNSCOPE_OUT_DIR": str(tmp_path / "b")}) == tmp_path / "a"
    assert vio.atlas_path(str(tmp_path / "x.h5ad"), environ={}) == tmp_path / "x.h5ad"


def test_release_dir_is_the_root_that_directly_holds_metadata_and_the_atlas(tmp_path):
    """HNSCOPE_RELEASE_DIR is the release as downloaded; there is no PUBLIC/ level below it."""
    (tmp_path / "atlas").mkdir()
    (tmp_path / "atlas" / "final_atlas.h5ad").write_bytes(b"x")
    env = _env(HNSCOPE_RELEASE_DIR=tmp_path)
    assert vio.atlas_path(environ=env) == tmp_path / "atlas" / "final_atlas.h5ad"
    assert vio.master_dir(environ=env) == tmp_path / "metadata"
    assert vio.master_dir(environ=env) == rt.metadata_dir(None, env)          # one definition, not two


def test_a_parent_of_the_release_root_is_refused_with_the_expected_path(tmp_path):
    (tmp_path / "PUBLIC" / "atlas").mkdir(parents=True)
    (tmp_path / "PUBLIC" / "atlas" / "final_atlas.h5ad").write_bytes(b"x")
    with pytest.raises(vio.MissingInput) as e:
        vio.atlas_path(environ=_env(HNSCOPE_RELEASE_DIR=tmp_path))
    msg = str(e.value)
    assert str(tmp_path / "atlas" / "final_atlas.h5ad") in msg and "directly holds" in msg and "README.md" in msg


def test_metadata_dir_variable_overrides_the_release_dir(tmp_path):
    env = _env(HNSCOPE_RELEASE_DIR=tmp_path / "rel", HNSCOPE_METADATA_DIR=tmp_path / "fixed")
    assert vio.master_dir(environ=env) == tmp_path / "fixed"
    assert vio.master_dir(str(tmp_path / "cli"), environ=env) == tmp_path / "cli"


def test_no_metadata_tables_anywhere_names_the_variables_and_the_release_path():
    with pytest.raises(vio.MissingInput) as e:
        vio.master_dir(environ={})
    msg = str(e.value)
    assert "HNSCOPE_METADATA_DIR" in msg and "HNSCOPE_RELEASE_DIR" in msg and "$HNSCOPE_RELEASE_DIR/metadata" in msg and "README.md" in msg


def test_atlas_not_found_lists_where_it_looked(tmp_path):
    (tmp_path / "rel").mkdir()
    with pytest.raises(vio.MissingInput) as e:
        vio.atlas_path(environ=_env(HNSCOPE_RELEASE_DIR=tmp_path / "rel"))
    assert "final_atlas.h5ad" in str(e.value) and "directly holds" in str(e.value)


def test_input_file_joins_the_inputs_dir_and_checks_existence(tmp_path):
    (tmp_path / "in" / "d").mkdir(parents=True)
    (tmp_path / "in" / "d" / "f.txt").write_text("1")
    env = _env(HNSCOPE_INPUTS_DIR=tmp_path / "in")
    assert vio.input_file("d/f.txt", environ=env) == tmp_path / "in" / "d" / "f.txt"
    with pytest.raises(vio.MissingInput) as e:
        vio.input_file("d/missing.txt", environ=env)
    assert "d/missing.txt" in str(e.value) and "hosted" in str(e.value).lower()


def test_validation_dirs_are_created_under_out_dir(tmp_path):
    stats, figs = vio.validation_dirs(tmp_path / "o")
    assert stats == tmp_path / "o" / "validation" / "stats" and stats.is_dir()
    assert figs == tmp_path / "o" / "validation" / "figures" and figs.is_dir()


# ------------------------------------------------------------------------------------ master
def _rows(**cols):
    return pd.DataFrame({"sample_id": ["S1"], "hpv_status": ["Positive"], **{k: [v] for k, v in cols.items()}})


def test_load_master_returns_the_table_and_its_path(tmp_path):
    write_release_tables(tmp_path / "m", _rows())
    meta, path = vio.load_master(str(tmp_path / "m"))
    assert path == tmp_path / "m" / "metadata_master_full.tsv" and meta.sample_id.tolist() == ["S1"]


@pytest.mark.parametrize("missing", ["hpv_status_flag", "chemistry_kit", "donor_id"])
def test_load_master_refuses_tables_without_a_column_the_scripts_read(tmp_path, missing):
    write_release_tables(tmp_path / "m", _rows(), drop_columns=(missing,))
    with pytest.raises(SystemExit) as e:
        vio.load_master(str(tmp_path / "m"))
    assert missing in str(e.value) and "HNSCOPE_METADATA_DIR" in str(e.value)


def test_load_master_refuses_a_directory_that_lacks_one_of_the_tables(tmp_path):
    write_release_tables(tmp_path / "m", _rows())
    (tmp_path / "m" / "hpv_expression_concordance.tsv").unlink()
    with pytest.raises(SystemExit) as e:
        vio.load_master(str(tmp_path / "m"))
    assert "hpv_expression_concordance.tsv" in str(e.value)


def test_load_master_uses_the_same_check_as_the_rest_of_the_repository(tmp_path, monkeypatch):
    calls = []
    real = rt.assert_tables
    monkeypatch.setattr(rt, "assert_tables", lambda d: calls.append(Path(d)) or real(d))
    write_release_tables(tmp_path / "m", _rows())
    vio.load_master(str(tmp_path / "m"))
    assert calls == [tmp_path / "m"]


# ------------------------------------------------------------------------------------ readers
def _write_obs(path, n=6):
    with h5py.File(path, "w") as f:
        obs = f.create_group("obs")
        obs.attrs["_index"] = "_index"
        obs.create_dataset("_index", data=np.array([f"c{i}" for i in range(n)], dtype="S"))
        g = obs.create_group("lab")
        g.create_dataset("categories", data=np.array([b"T_cell", b"B_cell"]))
        g.create_dataset("codes", data=np.array([0, 1, 1, -1, 0, 0], dtype="int8"))
        obs.create_dataset("txt", data=np.array([b"a", b"b", b"c", b"d", b"e", b"f"]))
        obs.create_dataset("num", data=np.arange(n, dtype="float64"))
        var = f.create_group("var")
        var.attrs["_index"] = "_index"
        var.create_dataset("_index", data=np.array([b"G0", b"G1", b"HPV16_E6"]))
        dense = np.array([[1, 0, 2], [0, 0, 0], [3, 4, 0], [0, 5, 0], [0, 0, 6], [7, 0, 8]], dtype=np.float32)
        csr = sp.csr_matrix(dense)
        x = f.create_group("X")
        x.attrs["shape"] = (6, 3)
        x.create_dataset("data", data=csr.data)
        x.create_dataset("indices", data=csr.indices.astype("int64"))
        x.create_dataset("indptr", data=csr.indptr.astype("int64"))
    return dense


def test_readers_decode_categoricals_text_numbers_and_indexes(tmp_path):
    dense = _write_obs(tmp_path / "a.h5ad")
    with h5py.File(tmp_path / "a.h5ad") as f:
        assert vio.read_obs_col(f, "lab").tolist() == ["T_cell", "B_cell", "B_cell", "NA", "T_cell", "T_cell"]
        assert vio.read_obs_col(f, "txt").tolist() == list("abcdef")
        num = vio.read_obs_col(f, "num")
        assert num.dtype.kind == "f" and num.tolist() == [0, 1, 2, 3, 4, 5]          # numbers stay numbers
        assert vio.obs_index(f).tolist() == [f"c{i}" for i in range(6)]
        assert vio.var_index(f).tolist() == ["G0", "G1", "HPV16_E6"]
        rows = np.array([5, 0, 2])
        sub = vio.load_csr_rows(f, rows, 3)
        assert (sub.toarray() == dense[rows]).all() and sub.shape == (3, 3)
        assert vio.load_csr_rows(f, np.array([], dtype=int), 3).shape == (0, 3)


# ------------------------------------------------------------------------------------ arguments
def test_io_arguments_default_to_none_so_the_environment_decides():
    ap = argparse.ArgumentParser()
    vio.add_io_args(ap, metadata=True)
    ns = ap.parse_args([])
    assert (ns.atlas, ns.out_dir, ns.meta_dir) == (None, None, None)
    ns = ap.parse_args(["--atlas", "a", "--out-dir", "o", "--meta-dir", "m"])
    assert (ns.atlas, ns.out_dir, ns.meta_dir) == ("a", "o", "m")
