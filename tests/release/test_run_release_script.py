"""release/run_release.sh: argument handling and the refusals that happen before any step runs."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "release" / "run_release.sh"


def _run(*args, env=None):
    e = {k: v for k, v in os.environ.items() if k not in ("SCFORGE_SEURAT_SIF", "SCFORGE_CONTAINERS_DIR")}
    e.update(env or {})
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=e)


@pytest.fixture
def inputs(tmp_path):
    atlas = tmp_path / "final_atlas.h5ad"
    atlas.write_bytes(b"not an atlas")
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "metadata_master_full.tsv").write_text("sample_id\n")
    return atlas, meta


def test_the_script_parses_as_bash():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def test_help_describes_the_interface():
    done = _run("--help")
    assert done.returncode == 0
    for needle in ("ATLAS.h5ad", "METADATA_DIR", "OUTDIR", "--skip-rds", "--report-dir", "--skip-report-csv", "SCFORGE_SEURAT_SIF"):
        assert needle in done.stdout, needle


def test_the_wrong_number_of_arguments_is_a_usage_error():
    done = _run("only-one")
    assert done.returncode == 3 and "usage" in done.stderr


def test_an_unknown_option_is_refused():
    done = _run("--no-such-option", "a", "b", "c")
    assert done.returncode == 3 and "unknown option" in done.stderr


def test_a_missing_atlas_or_metadata_directory_is_named(tmp_path, inputs):
    atlas, meta = inputs
    assert "atlas not found" in _run("--skip-rds", "--skip-report-csv", str(tmp_path / "nope.h5ad"), str(meta), str(tmp_path / "o")).stderr
    assert "metadata directory not found" in _run("--skip-rds", "--skip-report-csv", str(atlas), str(tmp_path / "nope"), str(tmp_path / "o")).stderr


def test_an_existing_output_directory_is_never_overwritten(tmp_path, inputs):
    atlas, meta = inputs
    out = tmp_path / "out"
    out.mkdir()
    done = _run("--skip-rds", "--skip-report-csv", str(atlas), str(meta), str(out))
    assert done.returncode == 2 and "exists" in done.stderr and list(out.iterdir()) == []


def test_the_output_may_not_be_inside_the_metadata_directory(tmp_path, inputs):
    atlas, meta = inputs
    done = _run("--skip-rds", "--skip-report-csv", str(atlas), str(meta), str(meta / "out"))
    assert done.returncode == 2 and "inside METADATA_DIR" in done.stderr


def test_the_seurat_image_is_looked_for_in_the_containers_directory(tmp_path, inputs):
    atlas, meta = inputs
    done = _run("--skip-report-csv", str(atlas), str(meta), str(tmp_path / "o"), env={"SCFORGE_CONTAINERS_DIR": str(tmp_path / "img")})
    assert done.returncode == 2 and str(tmp_path / "img" / "seurat.sif") in done.stderr


def test_the_seurat_export_needs_its_container_unless_skipped(tmp_path, inputs):
    atlas, meta = inputs
    done = _run("--skip-report-csv", str(atlas), str(meta), str(tmp_path / "o"))
    assert done.returncode == 2 and "SCFORGE_SEURAT_SIF" in done.stderr and not (tmp_path / "o").exists()


def test_a_failing_first_step_stops_the_run_before_the_atlas_is_touched(tmp_path, inputs):
    atlas, meta = inputs                       # the atlas is not an HDF5 file: step 1 refuses it
    out = tmp_path / "o"
    done = _run("--skip-rds", "--skip-report-csv", str(atlas), str(meta), str(out), env={"PYTHON": os.environ.get("PYTHON", "python3")})
    assert done.returncode != 0
    assert not (out / "atlas" / "final_atlas.h5ad").exists() and not (out / "metadata" / "atlas_metadata_dictionary.tsv").exists()


def test_reuse_bpcells_without_a_seurat_export_is_an_error(tmp_path, inputs):
    atlas, meta = inputs
    done = _run("--skip-rds", "--skip-report-csv", "--reuse-bpcells", str(tmp_path), str(atlas), str(meta), str(tmp_path / "o"))
    assert done.returncode == 3 and "--reuse-bpcells" in done.stderr


def test_report_dir_and_skip_report_csv_exclude_each_other(tmp_path, inputs):
    atlas, meta = inputs
    done = _run("--skip-rds", "--skip-report-csv", "--report-dir", str(tmp_path), str(atlas), str(meta), str(tmp_path / "o"))
    assert done.returncode == 3 and "--report-dir" in done.stderr


def test_the_per_cell_csv_needs_the_report_template_unless_skipped(tmp_path, inputs):
    atlas, meta = inputs                                   # no 10_report next to the atlas
    done = _run("--skip-rds", str(atlas), str(meta), str(tmp_path / "o"))
    assert done.returncode == 2 and "full_obs_metadata.csv.gz" in done.stderr and not (tmp_path / "o").exists()
    rep = tmp_path / "rep"
    (rep / "stats").mkdir(parents=True)
    done = _run("--skip-rds", "--report-dir", str(rep), str(atlas), str(meta), str(tmp_path / "o"))
    assert "full_obs_metadata.csv.gz" in done.stderr and not (tmp_path / "o").exists()          # a directory without the file is named too


def test_the_master_table_must_be_in_the_metadata_directory(tmp_path, inputs):
    atlas, meta = inputs
    (meta / "metadata_master_full.tsv").unlink()
    done = _run("--skip-rds", "--skip-report-csv", str(atlas), str(meta), str(tmp_path / "o"))
    assert done.returncode == 2 and "metadata_master_full.tsv" in done.stderr
