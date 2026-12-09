"""Tests for release/write_full_obs_csv.py.

The downstream report's per-cell export ``stats/full_obs_metadata.csv.gz`` is regenerated from the ANNOTATED atlas obs with the
same call that wrote it (``obs[columns].to_csv(..., index=True, compression='gzip')``), in the column convention of the
existing file (its columns in obs order, plus the columns the annotation added), and verified against the annotated obs, the
template and the master.  Synthetic atlases only.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
h5py = pytest.importorskip("h5py")
pytest.importorskip("anndata")
from anndata.io import read_elem  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_annotate_atlas_obs as T  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pao = _load("annotate_atlas_obs", "release/annotate_atlas_obs.py")
wfo = _load("write_full_obs_csv", "release/write_full_obs_csv.py")
if os.environ.get("WFO_MODULE"):   # mutation testing hook
    _spec = importlib.util.spec_from_file_location("write_full_obs_csv", os.environ["WFO_MODULE"])
    wfo = importlib.util.module_from_spec(_spec); sys.modules["write_full_obs_csv"] = wfo; _spec.loader.exec_module(wfo)

# the columns of the report's own export: every obs column except the ones appended later (the convention to keep)
LATER = ["S_score", "leiden_selected", "umap_kept"]


def _stream_sha(path):
    h = hashlib.sha256()
    with gzip.open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("fo")
    atlas = T.make_atlas(d / "orig" / "atlas.h5ad")
    master = T.write_master(T.master_frame(), d / "master.tsv")
    annotated = d / "annotated" / "atlas.h5ad"
    manifest = pao.apply_annotation(atlas, annotated, master)
    with h5py.File(atlas, "r") as f:
        obs0 = read_elem(f["obs"])
    tcols = [c for c in obs0.columns if c not in LATER]
    report_dir = d / "orig" / "10_report"
    (report_dir / "stats").mkdir(parents=True)
    obs0[tcols].to_csv(report_dir / "stats" / "full_obs_metadata.csv.gz", index=True, compression="gzip")
    (report_dir / "downstream_report.html").write_text("<html>report</html>")
    for name in ("run_manifest.json", "cell_attrition_summary.csv"):
        (report_dir / "stats" / name).write_text("{}\n")
    return {"dir": d, "atlas": atlas, "master": master, "annotated": annotated, "manifest": manifest, "obs0": obs0,
            "tcols": tcols, "report": report_dir, "template": report_dir / "stats" / "full_obs_metadata.csv.gz"}


def _out(world, tmp_path, **kw):
    out = tmp_path / "10_report"                              # the csv goes to <out>/stats/, like the report's own copy
    rep = wfo.run(world["annotated"], world["template"], out / "stats" / "full_obs_metadata.csv.gz", src_h5ad=world["atlas"],
                  master=world["master"], **kw)
    return out, rep


def kept_columns(world):
    """The template's columns that the release keeps (not hpv_status_flag, qc_flags)."""
    return [c for c in world["tcols"] if c not in pao.DEFAULT_EXCLUDE]


# ---- the column convention --------------------------------------------------------------------------------------
def test_columns_are_the_templates_plus_the_added_ones_in_obs_order(world):
    obs_cols = list(pao.read_elem(h5py.File(world["annotated"], "r")["obs"]).columns)
    cols = wfo.choose_columns(obs_cols, kept_columns(world), world["manifest"]["new_columns"])
    assert [c for c in cols if c in world["tcols"]] == kept_columns(world)                  # template columns keep their order
    assert set(cols) - set(world["tcols"]) == set(world["manifest"]["new_columns"])
    assert not set(LATER) & set(cols)                                                  # columns appended later stay out
    assert cols == [c for c in obs_cols if c in set(cols)]                             # the annotated obs order
    assert cols.index("donor_id") > cols.index("est_cells")                  # new block follows the mirror block


def test_all_columns_flag_writes_every_obs_column(world):
    obs_cols = list(pao.read_elem(h5py.File(world["annotated"], "r")["obs"]).columns)
    assert wfo.choose_columns(obs_cols, kept_columns(world), world["manifest"]["new_columns"], all_columns=True) == obs_cols


# ---- format ---------------------------------------------------------------------------------------------------
def test_the_writer_reproduces_the_original_export_byte_for_byte_from_the_original_obs(world, tmp_path):
    rep = wfo.check_format_fidelity(world["atlas"], world["template"], tmp_path / "regen.csv.gz")
    assert rep["ok"] is True and rep["sha256_template"] == rep["sha256_regenerated"]


def test_the_fidelity_check_fails_when_the_template_is_not_the_original_obs(world, tmp_path):
    text = gzip.open(world["template"], "rt").read().replace("SC3Pv3", "SC3PvX", 1)
    bad = tmp_path / "bad_template.csv.gz"
    with gzip.open(bad, "wt") as fh:
        fh.write(text)
    rep = wfo.check_format_fidelity(world["atlas"], bad, tmp_path / "regen.csv.gz")
    assert rep["ok"] is False


def test_the_written_file_has_the_index_label_barcodes_and_pandas_formatting(world, tmp_path):
    out, rep = _out(world, tmp_path)
    assert rep["ok"], rep
    with gzip.open(out / "stats" / "full_obs_metadata.csv.gz", "rt") as fh:
        header = fh.readline().rstrip("\n").split(",")
        first = fh.readline().rstrip("\n")
    assert header[0] == "" and header[1] == "sample_id" and "chemistry_kit" in header and not {"qc_flags", "hpv_status_flag"} & set(header)
    assert first.split(",")[0].startswith("CELL")
    obs = pao.read_elem(h5py.File(world["annotated"], "r")["obs"])
    ref = obs[header[1:]].to_csv(index=True)
    assert gzip.open(out / "stats" / "full_obs_metadata.csv.gz", "rt").read() == ref        # exactly obs[cols].to_csv()


# ---- verification --------------------------------------------------------------------------------------------
def test_the_verification_passes_and_records_hashes(world, tmp_path):
    out, rep = _out(world, tmp_path)
    assert rep["ok"], [c for c in rep["checks"] if not c["ok"]]
    names = {c["name"] for c in rep["checks"]}
    assert {"header", "rows_and_index", "unannotated_columns_equal_the_template", "annotated_columns_equal_the_master",
            "format_fidelity"} <= names
    assert rep["sha256"] == hashlib.sha256((out / "stats" / "full_obs_metadata.csv.gz").read_bytes()).hexdigest()
    assert rep["n_rows"] == sum(T.N_PER)


def _tamper(out, fn, tmp_path, world):
    p = out / "stats" / "full_obs_metadata.csv.gz"
    df = pd.read_csv(p, dtype=str, keep_default_na=False, index_col=0)
    fn(df)
    bad = tmp_path / "bad.csv.gz"
    df.to_csv(bad, index=True, compression="gzip")
    return wfo.verify_full_obs_csv(bad, world["template"], world["annotated"], world["atlas"], world["master"])


def test_a_wrong_annotated_value_is_caught(world, tmp_path):
    out, _ = _out(world, tmp_path)
    rep = _tamper(out, lambda df: df.__setitem__("chemistry", df["chemistry"].where(df.index != df.index[0], "SC5P-R2" if df["chemistry"].iloc[0] != "SC5P-R2" else "SC3Pv2")), tmp_path, world)
    assert not rep["ok"] and any(c["name"] == "annotated_columns_equal_the_master" and not c["ok"] for c in rep["checks"])


def test_a_changed_unannotated_value_is_caught(world, tmp_path):
    out, _ = _out(world, tmp_path)
    rep = _tamper(out, lambda df: df.__setitem__("n_genes_by_counts", df["n_genes_by_counts"].where(df.index != df.index[3], "1")), tmp_path, world)
    assert not rep["ok"] and any(c["name"] == "unannotated_columns_equal_the_template" and not c["ok"] for c in rep["checks"])


def test_reordered_rows_are_caught(world, tmp_path):
    out, _ = _out(world, tmp_path)
    p = out / "stats" / "full_obs_metadata.csv.gz"
    df = pd.read_csv(p, dtype=str, keep_default_na=False, index_col=0).iloc[::-1]
    bad = tmp_path / "bad.csv.gz"
    df.to_csv(bad, index=True, compression="gzip")
    rep = wfo.verify_full_obs_csv(bad, world["template"], world["annotated"], world["atlas"], world["master"])
    assert not rep["ok"] and any(c["name"] == "rows_and_index" and not c["ok"] for c in rep["checks"])


def test_two_barcodes_swapped_inside_one_sample_are_caught(world, tmp_path):
    out, _ = _out(world, tmp_path)
    p = out / "stats" / "full_obs_metadata.csv.gz"
    df = pd.read_csv(p, dtype=str, keep_default_na=False, index_col=0)
    same = df.index[df["sample_id"] == df["sample_id"].iloc[0]][:2]          # two cells of one sample: sample_id cannot tell
    idx = list(df.index)
    i, j = idx.index(same[0]), idx.index(same[1])
    idx[i], idx[j] = idx[j], idx[i]
    df.index = idx
    bad = tmp_path / "bad.csv.gz"
    df.to_csv(bad, index=True, compression="gzip")
    rep = wfo.verify_full_obs_csv(bad, world["template"], world["annotated"], world["atlas"], world["master"])
    assert not rep["ok"] and any(c["name"] == "rows_and_index" and not c["ok"] for c in rep["checks"])


def test_a_dropped_column_is_caught(world, tmp_path):
    out, _ = _out(world, tmp_path)
    rep = _tamper(out, lambda df: df.drop(columns=["donor_id"], inplace=True), tmp_path, world)
    assert not rep["ok"] and any(c["name"] == "header" and not c["ok"] for c in rep["checks"])


def test_an_annotated_column_that_varies_within_a_sample_is_caught(world, tmp_path):
    out, _ = _out(world, tmp_path)
    def vary(df):
        s = df[df["sample_id"] == "SRX1"].index[0]
        df.loc[s, "patient_id"] = "P_other"
    rep = _tamper(out, vary, tmp_path, world)
    assert not rep["ok"]


# ---- output ----------------------------------------------------------------------------------------------------
def test_the_new_file_is_a_real_file_that_differs_from_the_template(world, tmp_path):
    out, rep = _out(world, tmp_path)
    new_csv = out / "stats" / "full_obs_metadata.csv.gz"
    assert new_csv.is_file() and not new_csv.is_symlink()
    assert new_csv.read_bytes() != world["template"].read_bytes() and _stream_sha(new_csv) != _stream_sha(world["template"])
    assert sorted(os.listdir(out / "stats")) == ["full_obs_metadata.csv.gz"]          # no fidelity scratch file is left


def test_the_template_is_only_read(world, tmp_path):
    before = {p.name: p.read_bytes() for p in (world["report"] / "stats").iterdir()}
    _out(world, tmp_path)
    assert before == {p.name: p.read_bytes() for p in (world["report"] / "stats").iterdir()}


def test_it_refuses_to_overwrite_an_existing_output(world, tmp_path):
    out, _ = _out(world, tmp_path)
    with pytest.raises(SystemExit):
        wfo.run(world["annotated"], world["template"], out / "stats" / "full_obs_metadata.csv.gz", src_h5ad=world["atlas"],
                master=world["master"])


def test_cli_writes_the_csv_and_prints_the_checks(world, tmp_path, capsys):
    out = tmp_path / "new" / "full_obs_metadata.csv.gz"
    out.parent.mkdir()
    rc = wfo.main(["--h5ad", str(world["annotated"]), "--src", str(world["atlas"]), "--master", str(world["master"]),
                   "--template", str(world["template"]), "--out", str(out)])
    assert rc == 0 and out.is_file()
    assert "PASS rows_and_index" in capsys.readouterr().out
    assert sorted(p.name for p in out.parent.iterdir()) == ["full_obs_metadata.csv.gz"]
