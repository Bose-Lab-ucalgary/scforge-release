"""Run workflows/downstream.nf in stub mode on a fake Cell Ranger tree, under both Nextflow parsers.

Only the wiring is tested here (discovery and filtering of samples, publishing layout, parameter checks,
the completion handler of nextflow.config); the analysis scripts have their own unit tests under
tests/downstream/ and the real end-to-end check is documented in docs/downstream.md.

Run under Java 17+ (e.g. `module load java/openjdk-23.0.1`).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("nextflow") is None, reason="nextflow not on PATH")

PARSERS = [None, "v2"]
PARSER_IDS = ["default-parser", "v2-parser"]
SAMPLES = ["SRX0000001", "SRX0000002", "SRX0000003"]


def _cellranger_tree(root: Path, sids=SAMPLES, layout: str = "upstream") -> Path:
    """`<root>/cellranger/<sid>/outs/filtered_feature_bc_matrix` (the upstream layout) or `<root>/<sid>/outs/...`."""
    for sid in sids:
        base = root / "cellranger" / sid if layout == "upstream" else root / sid
        (base / "outs" / "filtered_feature_bc_matrix").mkdir(parents=True)
        (base / "outs" / "raw_feature_bc_matrix.h5").write_bytes(b"")
    return root


def _run(tmp: Path, *extra: str, parser: str | None = None, outdir: Path | None = None):
    env = os.environ.copy()
    env.pop("NXF_SYNTAX_PARSER", None)
    if parser:
        env["NXF_SYNTAX_PARSER"] = parser
    out = outdir or tmp / "out"
    cmd = ["nextflow", "-log", str(tmp / "nf.log"), "run", "workflows/downstream.nf", "-profile", "test",
           "-w", str(tmp / "work"), "--outdir", str(out), *extra]
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, env=env)


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_stub_run_publishes_the_documented_layout(tmp_path, parser):
    crdir = _cellranger_tree(tmp_path / "cr")
    proc = _run(tmp_path, "-stub", "--downstream_cellranger_dir", str(crdir), parser=parser)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = tmp_path / "out"
    assert (out / "final_atlas.h5ad").exists()
    assert (out / "final_atlas.rds").exists()
    assert (out / "final_atlas_bpcells").is_dir()
    assert (out / "load_atlas_seurat.R").exists()
    assert (out / "10_report" / "downstream_report.html").exists()
    for sid in SAMPLES:
        assert (out / "01_qc" / sid / f"{sid}_qc.h5ad").exists()
        assert (out / "02_ambient" / sid / f"{sid}_ambient.h5ad").exists()
        assert (out / "03_doublets" / sid / f"{sid}_doublets.h5ad").exists()
    for stage in ("04_normalize/merged_normalized.h5ad", "05_integrate/integrated.h5ad",
                  "06_integration_eval/best_integration.h5ad", "07_cluster/clustered.h5ad",
                  "08_annotate/celltypist/celltypist_annotated.h5ad", "08_annotate/popv/popv_annotated.h5ad",
                  "08_annotate/marker_score/marker_annotated.h5ad"):
        assert (out / stage).exists(), stage
    # the atlas is published once, under its final name
    assert not (out / "09_consensus" / "consensus.h5ad").exists()


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_stub_run_does_nothing_for_the_upstream_completion_handler(tmp_path, parser):
    """nextflow.config folds <outdir>/status_events.tsv of upstream runs; a downstream run has none."""
    crdir = _cellranger_tree(tmp_path / "cr")
    proc = _run(tmp_path, "-stub", "--downstream_cellranger_dir", str(crdir), parser=parser)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not (tmp_path / "out" / "sample_status.tsv").exists()
    assert "could not write sample_status.tsv" not in proc.stdout + proc.stderr


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_samples_filter_by_list_and_by_file(tmp_path, parser):
    crdir = _cellranger_tree(tmp_path / "cr", layout="flat")
    proc = _run(tmp_path, "-stub", "--downstream_cellranger_dir", str(crdir),
                "--downstream_samples", "SRX0000001, SRX0000003", parser=parser)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert sorted(p.name for p in (tmp_path / "out" / "01_qc").iterdir() if p.is_dir()) == ["SRX0000001", "SRX0000003"]

    listing = tmp_path / "samples.tsv"
    listing.write_text("sample_id\tstudy\nSRX0000002\tSRP1\n")
    out2 = tmp_path / "out2"
    proc = _run(tmp_path, "-stub", "--downstream_cellranger_dir", str(crdir), "--downstream_samples", str(listing),
                parser=parser, outdir=out2)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert sorted(p.name for p in (out2 / "01_qc").iterdir() if p.is_dir()) == ["SRX0000002"]


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_a_plain_list_of_ids_selects_the_samples(tmp_path, parser):
    """assets/atlas_samples.txt is one sample id per line; --downstream_samples takes it as it is."""
    crdir = _cellranger_tree(tmp_path / "cr", layout="flat")
    listing = tmp_path / "atlas_samples.txt"
    listing.write_text("SRX0000001\nSRX0000003\n")
    proc = _run(tmp_path, "-stub", "--downstream_cellranger_dir", str(crdir), "--downstream_samples", str(listing), parser=parser)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert sorted(p.name for p in (tmp_path / "out" / "01_qc").iterdir() if p.is_dir()) == ["SRX0000001", "SRX0000003"]


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_unknown_sample_is_an_error_not_a_smaller_cohort(tmp_path, parser):
    crdir = _cellranger_tree(tmp_path / "cr")
    proc = _run(tmp_path, "-stub", "--downstream_cellranger_dir", str(crdir),
                "--downstream_samples", "SRX0000001,SRX9999999", parser=parser)
    assert proc.returncode != 0
    assert "SRX9999999" in proc.stdout + proc.stderr
    assert not (tmp_path / "out" / "final_atlas.h5ad").exists()


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_unset_or_empty_input_dir_is_reported(tmp_path, parser):
    proc = _run(tmp_path, "-stub", parser=parser)
    assert proc.returncode != 0
    assert "--downstream_cellranger_dir" in proc.stdout + proc.stderr

    empty = tmp_path / "empty"
    empty.mkdir()
    proc = _run(tmp_path, "-stub", "--downstream_cellranger_dir", str(empty), parser=parser, outdir=tmp_path / "out2")
    assert proc.returncode != 0
    assert "filtered_feature_bc_matrix" in proc.stdout + proc.stderr


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_seurat_export_can_be_switched_off(tmp_path, parser):
    crdir = _cellranger_tree(tmp_path / "cr")
    proc = _run(tmp_path, "-stub", "--downstream_cellranger_dir", str(crdir), "--downstream_export_seurat", "false",
                parser=parser)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (tmp_path / "out" / "final_atlas.h5ad").exists()
    assert not (tmp_path / "out" / "final_atlas.rds").exists()


def test_real_run_checks_the_container_images_before_any_task(tmp_path):
    crdir = _cellranger_tree(tmp_path / "cr")
    proc = _run(tmp_path, "--downstream_cellranger_dir", str(crdir))
    assert proc.returncode != 0
    assert "--downstream_cellbender_sif" in proc.stdout + proc.stderr
    assert not (tmp_path / "work").exists() or not any((tmp_path / "work").iterdir())


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_images_default_into_the_containers_directory(tmp_path, parser):
    """Without any *_sif parameter the images are looked for as <containers_dir>/<name>.sif (default: <repository>/containers)."""
    crdir = _cellranger_tree(tmp_path / "cr")
    proc = _run(tmp_path, "--downstream_cellranger_dir", str(crdir), parser=parser)
    assert proc.returncode != 0
    assert str(REPO_ROOT / "containers" / "cellbender_0.3.0.sif") in (proc.stdout + proc.stderr).replace("\n", "")
    proc = _run(tmp_path, "--downstream_cellranger_dir", str(crdir), "--containers_dir", str(tmp_path / "img"), parser=parser)
    assert proc.returncode != 0
    assert str(tmp_path / "img" / "cellbender_0.3.0.sif") in (proc.stdout + proc.stderr).replace("\n", "")


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_a_single_image_parameter_beats_the_containers_directory(tmp_path, parser):
    crdir = _cellranger_tree(tmp_path / "cr")
    cb = tmp_path / "img" / "cellbender_0.3.0.sif"
    cb.parent.mkdir()
    cb.write_bytes(b"")
    proc = _run(tmp_path, "--downstream_cellranger_dir", str(crdir), "--containers_dir", str(tmp_path / "none"),
                "--downstream_cellbender_sif", str(cb), parser=parser)
    text = (proc.stdout + proc.stderr).replace("\n", "")
    assert proc.returncode != 0
    # CellBender is found; the run stops at the Seurat image, which is looked for in --containers_dir
    assert "needs --downstream_cellbender_sif" not in text
    assert str(tmp_path / "none" / "seurat.sif") in text


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_samples_file_that_does_not_exist_is_reported(tmp_path, parser):
    crdir = _cellranger_tree(tmp_path / "cr")
    proc = _run(tmp_path, "-stub", "--downstream_cellranger_dir", str(crdir),
                "--downstream_samples", str(tmp_path / "typo.tsv"), parser=parser)
    assert proc.returncode != 0
    assert "--downstream_samples file not found" in proc.stdout + proc.stderr


def test_run_outside_the_repository_root_says_the_config_is_missing(tmp_path):
    crdir = _cellranger_tree(tmp_path / "cr")
    env = os.environ.copy()
    env.pop("NXF_SYNTAX_PARSER", None)
    proc = subprocess.run(
        ["nextflow", "-log", str(tmp_path / "nf.log"), "run", str(REPO_ROOT / "workflows" / "downstream.nf"), "-stub",
         "-w", str(tmp_path / "work"), "--outdir", str(tmp_path / "out"), "--downstream_cellranger_dir", str(crdir)],
        cwd=tmp_path, capture_output=True, text=True, env=env,
    )
    assert proc.returncode != 0
    assert "nextflow.config" in proc.stdout + proc.stderr


# ---------------------------------------------------------------------------
# Empty runs are loud
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_cellbender_without_raw_matrix_is_reported_before_any_task(tmp_path, parser):
    crdir = _cellranger_tree(tmp_path / "cr")
    (crdir / "cellranger" / "SRX0000002" / "outs" / "raw_feature_bc_matrix.h5").unlink()
    proc = _run(tmp_path, "-stub", "--downstream_cellranger_dir", str(crdir), parser=parser)
    assert proc.returncode != 0
    text = proc.stdout + proc.stderr
    assert "raw_feature_bc_matrix.h5" in text and "SRX0000002" in text
    assert "SRX0000001" not in text.split("missing for")[-1]
    assert not (tmp_path / "work").exists() or not any((tmp_path / "work").iterdir())
    # the same tree is fine when the ambient step is switched off
    proc = _run(tmp_path, "-stub", "--downstream_cellranger_dir", str(crdir), "--downstream_ambient_method", "none",
                parser=parser, outdir=tmp_path / "out2")
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_python_bin_that_cannot_run_python_fails_before_any_job(tmp_path, parser):
    crdir = _cellranger_tree(tmp_path / "cr")
    proc = _run(tmp_path, "--downstream_cellranger_dir", str(crdir), "--downstream_ambient_method", "none",
                "--downstream_export_seurat", "false", "--python_bin", "/bin/false", parser=parser)
    text = proc.stdout + proc.stderr
    assert proc.returncode != 0, text
    assert "--python_bin='/bin/false' cannot be run as a Python interpreter" in text and "docs/downstream.md" in text
    assert not (tmp_path / "work").exists() or not list((tmp_path / "work").glob("*/*/.command.sh"))


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_run_in_which_every_sample_is_dropped_fails_loudly(tmp_path, parser):
    """A real run whose QC step fails for every sample (the interpreter is /bin/false) must not exit 0 without an atlas."""
    crdir = _cellranger_tree(tmp_path / "cr")
    # answers the pre-flight questions (-c ...) and fails every script, as a broken environment would
    broken = tmp_path / "broken_python"
    broken.write_text('#!/bin/sh\nif [ "$1" = "-c" ]; then\n  case "$2" in *version_info\\[:3\\]*) echo 3.12.0;; esac\n  exit 0\nfi\nexit 1\n')
    broken.chmod(0o755)
    proc = _run(tmp_path, "--downstream_cellranger_dir", str(crdir), "--downstream_ambient_method", "none",
                "--downstream_export_seurat", "false", "--python_bin", str(broken), parser=parser)
    assert proc.returncode != 0, proc.stdout + proc.stderr
    assert "every sample was dropped" in proc.stdout + proc.stderr
    assert not (tmp_path / "out" / "final_atlas.h5ad").exists()


# ---------------------------------------------------------------------------
# CellBender step routing
# ---------------------------------------------------------------------------
def _queues(tmp_path: Path, parser, *extra: str) -> dict[str, str]:
    """name -> queue of every task of a stub run under a config that sends the gpu label to its own queue."""
    cfg = tmp_path / "site.config"
    trace = tmp_path / "trace.txt"
    # The gpu label gets its own queue. The settings sit in the `test` profile, after its includeConfig: a
    # withLabel block replaces an earlier one of the same label, and `-profile test` is applied after `-c`.
    # (Under the v2 parser a profile of nextflow.config is not visible next to `-c`, hence the profile here.)
    cfg.write_text(f"trace {{ enabled = true\n file = '{trace}'\n fields = 'name,queue' }}\n"
                   f"profiles {{ test {{ includeConfig '{REPO_ROOT}/conf/test.config'\n"
                   "  process { queue = 'cpu_q'\n    withLabel: 'gpu' { queue = 'gpu_q' } } } }\n")
    crdir = _cellranger_tree(tmp_path / "cr", sids=["SRX0000001"])
    proc = _run(tmp_path, "-stub", "-c", str(cfg), "--downstream_cellranger_dir", str(crdir),
                *extra, parser=parser)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rows = [line.split("\t") for line in trace.read_text().splitlines()]
    head = rows[0]
    return {r[head.index("name")].split(" ")[0]: r[head.index("queue")] for r in rows[1:]}


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_cellbender_on_gpu_uses_the_gpu_label(tmp_path, parser):
    q = _queues(tmp_path, parser)
    assert q["AMBIENT_RNA"] == "gpu_q" and "AMBIENT_RNA_CPU" not in q


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
@pytest.mark.parametrize("extra", [["--downstream_ambient_method", "none"], ["--downstream_cellbender_cuda", "false"]],
                         ids=["ambient-none", "cuda-false"])
def test_ambient_without_gpu_stays_on_the_cpu_queue(tmp_path, parser, extra):
    q = _queues(tmp_path, parser, *extra)
    assert q["AMBIENT_RNA_CPU"] == "cpu_q" and "AMBIENT_RNA" not in q
