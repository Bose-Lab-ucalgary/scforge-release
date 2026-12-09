"""Run workflows/upstream.nf on tiny generated inputs.

* stub runs : wiring of every process (`-stub`), no tools needed.
* real runs : the actual bin/ scripts run through Nextflow; only `cellranger` is replaced by a
  stand-in that has the same CLI (`--version`, `count ...`) and lays out the same `outs/`,
  including a small BAM with HPV reads, so the HPV quantification is exercised too.

Run under Java 17+ (e.g. `module load java/openjdk-23.0.1`).
"""

from __future__ import annotations

import csv
import gzip
import importlib.util
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("nextflow") is None, reason="nextflow not on PATH")

FAKE_CELLRANGER = '''#!{python}
"""Stand-in for cellranger: `--version` and `count` only; `count` records its arguments."""
import gzip, os, sys

args = sys.argv[1:]
if args[0] == "--version":
    print("cellranger fake-9.0.1")
    sys.exit(0)
assert args[0] == "count", args
opts = dict(a[2:].split("=", 1) for a in args[1:] if a.startswith("--"))
if opts["sample"] == "SRX0000099":
    print("fake cellranger: simulated failure", file=sys.stderr)
    sys.exit(1)
outs = os.path.join(opts["id"], "outs")
for d in ("filtered_feature_bc_matrix", "raw_feature_bc_matrix"):
    os.makedirs(os.path.join(outs, d))
    with gzip.open(os.path.join(outs, d, "barcodes.tsv.gz"), "wt") as fh:
        fh.write("AAACCC-1\\nCCCGGG-1\\n" if d.startswith("filtered") else "AAACCC-1\\nCCCGGG-1\\nTTTTTT-1\\n")
    for f in ("features.tsv.gz", "matrix.mtx.gz"):
        open(os.path.join(outs, d, f), "wb").close()
open(os.path.join(outs, "raw_feature_bc_matrix.h5"), "wb").close()
open(os.path.join(outs, "web_summary.html"), "w").write("<html/>")
open(os.path.join(outs, "metrics_summary.csv"), "w").write("Estimated Number of Cells\\n2\\n")
with open(os.path.join(outs, "args.txt"), "w") as fh:
    fh.write("\\n".join(args) + "\\n")

import pysam
header = {{"HD": {{"VN": "1.6", "SO": "coordinate"}}, "SQ": [{{"LN": 248956422, "SN": "1"}}] + [{{"LN": 8000, "SN": "chrHPV%d" % t}} for t in (16, 18, 31, 33, 35, 45, 52, 58)]}}
bam = os.path.join(outs, "possorted_genome_bam.bam")
with pysam.AlignmentFile(bam, "wb", header=header) as bf:
    for i, (cb, ub) in enumerate([("AAACCC-1", "U1"), ("AAACCC-1", "U2"), ("CCCGGG-1", "U1"), ("TTTTTT-1", "U1")]):
        a = pysam.AlignedSegment()
        a.query_name, a.query_sequence, a.flag = f"r{{i}}", "A" * 60, 0
        a.reference_id, a.reference_start, a.mapping_quality = 1, 110 + i, 255
        a.cigar = [(0, 60)]
        a.query_qualities = pysam.qualitystring_to_array("I" * 60)
        a.tags = [("CB", cb), ("UB", ub)]
        bf.write(a)
pysam.index(bam)
'''


def _fake_cellranger(root: Path, whitelists: bool = True) -> Path:
    """Directory with a stand-in `cellranger`; `lib/python/cellranger/barcodes/` holds (empty) whitelist files."""
    d = root / "crbin"
    d.mkdir()
    exe = d / "cellranger"
    exe.write_text(FAKE_CELLRANGER.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    if whitelists:
        wl = d / "lib" / "python" / "cellranger" / "barcodes"
        wl.mkdir(parents=True)
        for name in ("737K-august-2016.txt", "3M-february-2018_TRU.txt.gz"):
            (wl / name).write_bytes(b"")
    return d


def _fake_cellranger_real_layout(root: Path) -> Path:
    """Cell Ranger 9 layout: `<CR>/cellranger -> bin/cellranger`, whitelists under `<CR>/lib/python/cellranger/barcodes`."""
    cr = root / "cellranger-9.0.1"
    (cr / "bin").mkdir(parents=True)
    exe = cr / "bin" / "cellranger"
    exe.write_text(FAKE_CELLRANGER.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    (cr / "cellranger").symlink_to("bin/cellranger")
    wl = cr / "lib" / "python" / "cellranger" / "barcodes"
    wl.mkdir(parents=True)
    for name in ("737K-august-2016.txt", "3M-february-2018_TRU.txt.gz"):
        (wl / name).write_bytes(b"")
    return cr


def _transcriptome(root: Path) -> Path:
    """Minimal reference directory: only genes/genes.gtf.gz matters to the workflow itself."""
    t = root / "GRCh38_HPV"
    (t / "genes").mkdir(parents=True)
    hpv = (REPO_ROOT / "assets" / "hpv_genes.gtf").read_text()
    with gzip.open(t / "genes" / "genes.gtf.gz", "wt") as fh:
        fh.write('1\tHAVANA\texon\t1\t9\t.\t+\t.\tgene_id "ENSG1"; transcript_id "ENST1";\n' + hpv)
    return t


def _crready(root: Path, sids: list[str]) -> Path:
    base = root / "crready"
    for sid in sids:
        (base / sid).mkdir(parents=True)
        for r in ("R1", "R2"):
            (base / sid / f"{sid}_S1_L001_{r}_001.fastq.gz").write_bytes(b"")
    return base


def _python_shim(tmp: Path) -> Path:
    """A directory whose ``python3`` is the interpreter running pytest.

    The processes call ``python3`` from PATH. On a compute node that is the system Python 3.6, which cannot run the scripts
    (and the status summary written by the onComplete handler then silently stays missing), so every Nextflow run of the tests
    puts this shim first. A wrapper script, not a symlink: a symlink would lose the virtual environment of the interpreter.
    """
    d = tmp / "pybin"
    if not d.exists():
        d.mkdir(parents=True)
        shim = d / "python3"
        shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        shim.chmod(0o755)
    return d


def _assert_launched(tmp: Path, proc) -> None:
    """Nextflow really started (so that a launch failure cannot pass a test that expects a non-zero exit)."""
    log = tmp / "nf.log"
    assert log.is_file() and "Launching `" in log.read_text(errors="ignore"), \
        "Nextflow did not launch:\n" + proc.stdout + proc.stderr


PARSERS = [None, "v2"]
PARSER_IDS = ["default-parser", "v2-parser"]


def _run(tmp: Path, *extra: str, parser: str | None = None, path_prefix: Path | None = None):
    env = os.environ.copy()
    env.pop("NXF_SYNTAX_PARSER", None)
    if parser:
        env["NXF_SYNTAX_PARSER"] = parser
    env["PATH"] = f"{_python_shim(tmp)}{os.pathsep}{env['PATH']}"
    if path_prefix:
        env["PATH"] = f"{path_prefix}{os.pathsep}{env['PATH']}"
    cmd = ["nextflow", "-log", str(tmp / "nf.log"), "run", "workflows/upstream.nf",
           "-profile", "test", "-w", str(tmp / "work"), "--outdir", str(tmp / "out"), *extra]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, env=env)
    _assert_launched(tmp, proc)
    return proc


def _tsv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _csv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _cohort(path: Path, rows: list[tuple]) -> Path:
    path.write_text("sample_id\tstudy\tsource\taccessions\tchemistry_override\twhitelist_rescue\n" +
                    "".join("\t".join(r) + "\n" for r in rows))
    return path


# ---------------------------------------------------------------------------
# Stub runs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_stub_cellranger_step_publishes_the_documented_layout(tmp_path, parser):
    cr = _fake_cellranger(tmp_path)
    ready = _crready(tmp_path, ["SRX0000001", "SRX0000002"])
    proc = _run(tmp_path, "-stub", "--start_step", "cellranger", "--cellranger_input_dir", str(ready),
                "--samples", "all", "--cellranger_path", str(cr), "--transcriptome", str(_transcriptome(tmp_path)), parser=parser)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = tmp_path / "out"
    for sid in ("SRX0000001", "SRX0000002"):
        outs = out / "cellranger" / sid / "outs"
        assert (outs / "filtered_feature_bc_matrix").is_dir()
        assert (outs / "raw_feature_bc_matrix.h5").exists()
        assert (outs / "possorted_genome_bam.bam").exists()
        assert (out / "hpv_quantification" / f"{sid}_hpv_quant.csv").exists()
    manifest = _tsv(out / "manifest.tsv")
    assert [(r["sample_id"], r["origin"], r["path"]) for r in manifest] == [
        ("SRX0000001", "upstream", "cellranger/SRX0000001"), ("SRX0000002", "upstream", "cellranger/SRX0000002")]
    status = {r["sample_id"]: r for r in _tsv(out / "sample_status.tsv")}
    assert status["SRX0000001"]["cellranger_success"] == "true" and status["SRX0000001"]["failure_class"] == "none"


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_stub_fastq_step_runs_validate_prepare_screen_and_cellranger(tmp_path, parser):
    cr = _fake_cellranger(tmp_path)
    fq = tmp_path / "fq" / "SRX0000003"
    fq.mkdir(parents=True)
    for r in ("1", "2"):
        (fq / f"SRR9000001_{r}.fastq.gz").write_bytes(b"")
    proc = _run(tmp_path, "-stub", "--start_step", "fastq", "--fastq_input_dir", str(tmp_path / "fq"),
                "--samples", "all", "--cellranger_path", str(cr), "--transcriptome", str(_transcriptome(tmp_path)),
                parser=parser)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (tmp_path / "out" / "cellranger" / "SRX0000003" / "outs" / "web_summary.html").exists()
    assert [r["sample_id"] for r in _tsv(tmp_path / "out" / "manifest.tsv")] == ["SRX0000003"]


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_stub_study_step_takes_its_studies_from_the_cohort_table(tmp_path, parser):
    cr = _fake_cellranger(tmp_path)
    cohort = _cohort(tmp_path / "samples.tsv", [("SRX1", "SRP1", "SRA", "SRR1", "", "false"),
                                                ("HRX1", "HRA1", "GSA", "HRR1", "", "false")])
    proc = _run(tmp_path, "-stub", "--start_step", "study", "--samples", str(cohort),
                "--cellranger_path", str(cr), "--transcriptome", str(_transcriptome(tmp_path)), parser=parser)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    resolved = sorted(p.name for p in (tmp_path / "out" / "study_resolution" / "per_study").glob("*_runs.tsv"))
    assert resolved == ["SRP1_runs.tsv"]  # the GSA study is staged with stage_gsa_study.py, not resolved here


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_unset_input_dir_is_reported_after_the_cellranger_check(tmp_path, parser):
    cr = _fake_cellranger(tmp_path)
    proc = _run(tmp_path, "-stub", "--start_step", "cellranger", "--cellranger_path", str(cr),
                "--transcriptome", str(_transcriptome(tmp_path)), parser=parser)
    assert proc.returncode != 0
    assert "--cellranger_input_dir" in proc.stdout + proc.stderr


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_missing_transcriptome_is_reported(tmp_path, parser):
    cr = _fake_cellranger(tmp_path)
    proc = _run(tmp_path, "-stub", "--start_step", "cellranger", "--cellranger_path", str(cr),
                "--cellranger_input_dir", str(_crready(tmp_path, ["SRX0000001"])), parser=parser)
    assert proc.returncode != 0
    assert "--transcriptome" in proc.stdout + proc.stderr


# ---------------------------------------------------------------------------
# Real runs with the stand-in cellranger
# ---------------------------------------------------------------------------
needs_pysam = pytest.mark.skipif(importlib.util.find_spec("pysam") is None, reason="the stand-in cellranger and the HPV quantifier need pysam")


@needs_pysam
def test_real_run_chemistry_overrides_skip_cohort_filter_and_hpv_counts(tmp_path):
    cr = _fake_cellranger(tmp_path)
    ready = _crready(tmp_path, ["SRX0000001", "SRX0000002", "SRX0000003", "SRX0000009"])
    (ready / "notes").mkdir()  # not a sample directory: ignored
    cohort = _cohort(tmp_path / "samples.tsv", [
        ("SRX0000001", "SRP1", "SRA", "SRR1", "SC5P-R2", "false"),  # override in the cohort table
        ("SRX0000002", "SRP1", "SRA", "SRR2", "", "false"),         # no override: auto
        ("SRX0000003", "SRP1", "SRA", "SRR3", "", "false"),         # `skip` in the overrides file
    ])
    overrides = tmp_path / "overrides.tsv"
    overrides.write_text("# comment\nsample_id\tchemistry\tsource\tnotes\nSRX0000003\tskip\tTCR library\t\n")
    proc = _run(tmp_path, "--start_step", "cellranger", "--cellranger_input_dir", str(ready),
                "--samples", str(cohort), "--sample_chemistry_overrides_file", str(overrides),
                "--cellranger_path", str(cr), "--transcriptome", str(_transcriptome(tmp_path)),
                "--python_bin", sys.executable)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = tmp_path / "out"

    args = lambda sid: (out / "cellranger" / sid / "outs" / "args.txt").read_text().splitlines()
    assert "--chemistry=SC5P-R2" in args("SRX0000001")
    assert "--chemistry=auto" in args("SRX0000002")
    assert "--sample=SRX0000002" in args("SRX0000002")
    assert any(a.startswith("--transcriptome=") and a.endswith("GRCh38_HPV") for a in args("SRX0000001"))
    assert not (out / "cellranger" / "SRX0000003").exists()   # skip
    assert not (out / "cellranger" / "SRX0000009").exists()   # not in the cohort

    status = {r["sample_id"]: r for r in _tsv(out / "sample_status.tsv")}
    assert status["SRX0000003"]["failure_class"] == "feature_or_vdj_library"
    assert "SRX0000009" not in status
    assert [r["sample_id"] for r in _tsv(out / "manifest.tsv")] == ["SRX0000001", "SRX0000002"]

    # HPV UMIs: derived GTF (from the reference), called cells only (TTTTTT-1 is not in the filtered matrix)
    rows = _csv(out / "hpv_quantification" / "SRX0000001_hpv_quant.csv")
    assert rows and {r["sample_id"] for r in rows} == {"SRX0000001"}
    assert {r["cell_barcode"] for r in rows} == {"AAACCC-1", "CCCGGG-1"}
    assert {r["hpv_type"] for r in rows} == {"HPV16"}
    e6 = {r["cell_barcode"]: int(r["umi_count"]) for r in rows if r["gene_id"] == "HPV16_E6"}
    assert e6 == {"AAACCC-1": 2, "CCCGGG-1": 1}


@needs_pysam
def test_hpv_gtf_param_overrides_the_derived_annotation(tmp_path):
    cr = _fake_cellranger(tmp_path)
    ready = _crready(tmp_path, ["SRX0000001"])
    proc = _run(tmp_path, "--start_step", "cellranger", "--cellranger_input_dir", str(ready), "--samples", "all",
                "--cellranger_path", str(cr), "--transcriptome", str(_transcriptome(tmp_path)),
                "--hpv_genes_gtf", str(REPO_ROOT / "assets" / "hpv_genes.gtf"), "--python_bin", sys.executable)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _csv(tmp_path / "out" / "hpv_quantification" / "SRX0000001_hpv_quant.csv")


# ---------------------------------------------------------------------------
# Cohort filter: loud, never silent
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_samples_path_that_does_not_exist_is_an_error(tmp_path, parser):
    cr = _fake_cellranger(tmp_path)
    proc = _run(tmp_path, "-stub", "--start_step", "cellranger", "--cellranger_path", str(cr),
                "--cellranger_input_dir", str(_crready(tmp_path, ["SRX0000001"])),
                "--transcriptome", str(_transcriptome(tmp_path)), "--samples", str(tmp_path / "typo" / "cohort.tsv"),
                parser=parser)
    assert proc.returncode != 0
    assert "--samples file not found" in proc.stdout + proc.stderr


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_empty_sample_set_fails_and_names_every_dropped_id(tmp_path, parser):
    cr = _fake_cellranger(tmp_path)
    cohort = _cohort(tmp_path / "samples.tsv", [("SRX0000001", "SRP1", "SRA", "SRR1", "", "false")])
    proc = _run(tmp_path, "-stub", "--start_step", "cellranger", "--cellranger_path", str(cr),
                "--cellranger_input_dir", str(_crready(tmp_path, ["SRX0000008", "SRX0000009"])),
                "--transcriptome", str(_transcriptome(tmp_path)), "--samples", str(cohort), parser=parser)
    text = proc.stdout + proc.stderr
    assert proc.returncode != 0, text
    assert "No sample is left to process" in text and "--samples all" in text
    assert "Dropping SRX0000008" in text and "Dropping SRX0000009" in text


def test_directory_names_that_are_not_accessions_are_reported(tmp_path):
    cr = _fake_cellranger(tmp_path)
    ready = _crready(tmp_path, ["GSM1234567", "patient_A"])
    proc = _run(tmp_path, "-stub", "--start_step", "cellranger", "--cellranger_path", str(cr),
                "--cellranger_input_dir", str(ready), "--transcriptome", str(_transcriptome(tmp_path)),
                "--samples", "all")
    text = proc.stdout + proc.stderr
    assert proc.returncode != 0, text
    assert "Skipping directory GSM1234567" in text and "SRX... / SRR... / HRX... / HRR..." in text
    assert "No sample is left to process" in text


def test_fastq_step_drops_unknown_ids_with_a_warning_and_fails_when_nothing_is_left(tmp_path):
    cr = _fake_cellranger(tmp_path)
    fq = tmp_path / "fq" / "patient_A"
    fq.mkdir(parents=True)
    (fq / "reads_R1.fastq.gz").write_bytes(b"")
    (fq / "reads_R2.fastq.gz").write_bytes(b"")
    proc = _run(tmp_path, "-stub", "--start_step", "fastq", "--fastq_input_dir", str(tmp_path / "fq"),
                "--cellranger_path", str(cr), "--transcriptome", str(_transcriptome(tmp_path)))
    text = proc.stdout + proc.stderr
    assert proc.returncode != 0, text
    assert "Dropping patient_A" in text and "No sample is left to process" in text


# ---------------------------------------------------------------------------
# Whitelist rescue must not be silently off
# ---------------------------------------------------------------------------
def _fastq_step_args(tmp_path: Path, extra: list[str]):
    cohort = _cohort(tmp_path / "samples.tsv", [("SRX0000003", "SRP1", "SRA", "SRR3", "auto", "false")])
    fq = tmp_path / "fq" / "SRX0000003"
    fq.mkdir(parents=True)
    for r in ("R1", "R2"):
        (fq / f"SRX0000003_S1_L001_{r}_001.fastq.gz").write_bytes(b"")
    return ["--start_step", "fastq", "--fastq_input_dir", str(tmp_path / "fq"), "--samples", str(cohort),
            "--skip_validation", "true", "--transcriptome", str(_transcriptome(tmp_path)),
            "--python_bin", sys.executable, "--run_hpv_quantification", "false", *extra]


def _prepare_scripts(tmp_path: Path) -> list[str]:
    return [p.read_text() for p in (tmp_path / "work").glob("*/*/.command.sh") if "prepare_cellranger_dispatch" in p.read_text()]


@needs_pysam
def test_cellranger_found_on_path_still_runs_the_whitelist_rescue_setup(tmp_path):
    cr = _fake_cellranger(tmp_path)
    proc = _run(tmp_path, *_fastq_step_args(tmp_path, []), path_prefix=cr)  # no --cellranger_path: PATH only
    assert proc.returncode == 0, proc.stdout + proc.stderr
    (script,) = _prepare_scripts(tmp_path)
    assert 'readlink -f "$cr_bin"' in script and '--barcode-whitelist-dir "$wl_dir"' in script
    assert "/lib/python/cellranger/barcodes" in script and "--barcode-whitelist-dir '/lib" not in script
    assert [r["sample_id"] for r in _tsv(tmp_path / "out" / "manifest.tsv")] == ["SRX0000003"]


def test_missing_whitelists_stop_the_run_instead_of_dropping_samples(tmp_path):
    cr = _fake_cellranger(tmp_path, whitelists=False)
    proc = _run(tmp_path, *_fastq_step_args(tmp_path, []), path_prefix=cr)
    text = proc.stdout + proc.stderr
    assert proc.returncode != 0, text
    assert "barcode whitelist" in text.lower()
    assert not (tmp_path / "out" / "manifest.tsv").exists()


@needs_pysam
def test_explicit_cellranger_path_and_whitelist_dir_override(tmp_path):
    cr = _fake_cellranger(tmp_path)
    proc = _run(tmp_path, *_fastq_step_args(tmp_path, ["--cellranger_path", str(cr)]))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    (script,) = _prepare_scripts(tmp_path)
    assert f"cr_bin='{cr}/cellranger'" in script and '--barcode-whitelist-dir "$wl_dir"' in script


# ---------------------------------------------------------------------------
# Site-tunable settings live in conf/, not in the workflow
# ---------------------------------------------------------------------------
def test_walltime_and_fork_limits_are_in_the_config_not_the_workflow():
    import re
    src = (REPO_ROOT / "workflows" / "upstream.nf").read_text()
    assert not re.search(r"^\s*(time|maxForks)\s+['\d]", src, flags=re.M), "hard-coded directive in upstream.nf"
    for parser in PARSERS:
        env = os.environ.copy()
        env.pop("NXF_SYNTAX_PARSER", None)
        if parser:
            env["NXF_SYNTAX_PARSER"] = parser
        flat = subprocess.run(["nextflow", "config", "-profile", "local", "-flat"], cwd=REPO_ROOT,
                              capture_output=True, text=True, env=env).stdout
        assert re.search(r"withName:VALIDATE_FASTQS\|VALIDATE_PREPARED_FASTQS'\.time = '12h'", flat), flat
        assert re.search(r"withName:RESOLVE_STUDY'\.maxForks = 4", flat), flat


# ---------------------------------------------------------------------------
# The real Cell Ranger layout (`<CR>/cellranger -> bin/cellranger`)
# ---------------------------------------------------------------------------
@needs_pysam
@pytest.mark.parametrize("mode", ["path-root", "path-bin", "cellranger_path-root", "cellranger_path-bin"])
def test_whitelist_found_with_the_real_cellranger_layout(tmp_path, mode):
    cr = _fake_cellranger_real_layout(tmp_path)
    where = cr if mode.endswith("root") else cr / "bin"
    extra = ["--cellranger_path", str(where)] if mode.startswith("cellranger_path") else []
    proc = _run(tmp_path, *_fastq_step_args(tmp_path, extra), path_prefix=where if mode.startswith("path") else None)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [r["sample_id"] for r in _tsv(tmp_path / "out" / "manifest.tsv")] == ["SRX0000003"]


# ---------------------------------------------------------------------------
# sample_status.tsv is written even when the run fails
# ---------------------------------------------------------------------------
@needs_pysam
@pytest.mark.parametrize("mode,fails", [("strict", True), ("hybrid", True), ("best_effort", False)])
def test_status_is_written_when_cellranger_fails(tmp_path, mode, fails):
    cr = _fake_cellranger(tmp_path)
    ready = _crready(tmp_path, ["SRX0000001", "SRX0000099"])
    proc = _run(tmp_path, "--start_step", "cellranger", "--cellranger_input_dir", str(ready), "--samples", "all",
                "--cellranger_path", str(cr), "--transcriptome", str(_transcriptome(tmp_path)),
                "--python_bin", sys.executable, "--run_hpv_quantification", "false", "--cellranger_failure_mode", mode)
    assert (proc.returncode != 0) == fails, proc.stdout + proc.stderr
    status = {r["sample_id"]: r for r in _tsv(tmp_path / "out" / "sample_status.tsv")}
    assert status["SRX0000099"]["cellranger_started"] == "true"
    assert status["SRX0000099"]["cellranger_success"] == "false"
    assert status["SRX0000099"]["failure_class"] == "runtime_failed"
    if mode == "best_effort":
        assert status["SRX0000001"]["failure_class"] == "none"


def test_status_is_written_when_nothing_is_left_to_process(tmp_path):
    cr = _fake_cellranger(tmp_path)
    cohort = _cohort(tmp_path / "samples.tsv", [("SRX0000001", "SRP1", "SRA", "SRR1", "", "false")])
    proc = _run(tmp_path, "-stub", "--start_step", "cellranger", "--cellranger_path", str(cr),
                "--cellranger_input_dir", str(_crready(tmp_path, ["SRX0000008"])),
                "--transcriptome", str(_transcriptome(tmp_path)), "--samples", str(cohort))
    assert proc.returncode != 0
    lines = (tmp_path / "out" / "sample_status.tsv").read_text().splitlines()
    assert lines[0].startswith("sample_id\tprepared\t")


def _fake_python(root: Path, name: str, body: str) -> Path:
    """An executable that stands in for --python_bin: a shell script that answers the questions of the pre-flight check."""
    exe = root / name
    exe.write_text("#!/bin/sh\n" + body)
    exe.chmod(0o755)
    return exe


def _preflight_run(tmp_path, python_bin, parser=None, extra=()):
    cr = _fake_cellranger(tmp_path)
    return _run(tmp_path, "-stub", "--start_step", "cellranger", "--cellranger_input_dir", str(_crready(tmp_path, ["SRX0000001"])),
                "--samples", "all", "--cellranger_path", str(cr), "--transcriptome", str(_transcriptome(tmp_path)),
                "--python_bin", str(python_bin), *extra, parser=parser)


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_python_bin_that_cannot_run_python_fails_before_any_sample_work(tmp_path, parser):
    proc = _preflight_run(tmp_path, "/bin/false", parser)
    text = proc.stdout + proc.stderr
    assert proc.returncode != 0, text
    assert "--python_bin='/bin/false' cannot be run as a Python interpreter" in text and "docs/upstream.md" in text
    tasks = [p for p in (tmp_path / "work").glob("*/*") if (p / ".command.sh").exists()]
    assert len(tasks) == 1, "only the pre-flight task may have started"


def test_python_bin_older_than_3_12_names_its_version(tmp_path):
    old = _fake_python(tmp_path, "python36", 'case "$*" in *version_info\\[:3\\]*) echo 3.6.8;; *) exit 1;; esac\n')
    proc = _preflight_run(tmp_path, old)
    text = proc.stdout + proc.stderr
    assert proc.returncode != 0, text
    assert "is Python 3.6.8" in text and "3.12 or newer" in text and "docs/upstream.md" in text


def test_python_bin_without_a_needed_package_names_it(tmp_path):
    nopysam = _fake_python(tmp_path, "nopysam", f'if [ "$1" = "-c" ] && [ "$2" = "import pysam" ]; then exit 1; fi\nexec "{sys.executable}" "$@"\n')
    proc = _preflight_run(tmp_path, nopysam)
    text = proc.stdout + proc.stderr
    assert proc.returncode != 0, text
    assert "cannot import: pysam" in text
    # the package is not needed when the HPV counting is switched off
    (tmp_path / "again").mkdir()
    assert _preflight_run(tmp_path / "again", nopysam, extra=("--run_hpv_quantification", "false")).returncode == 0


def test_verify_pass_stays_empty_when_unknown(tmp_path):
    cr = _fake_cellranger(tmp_path)
    proc = _run(tmp_path, "-stub", "--start_step", "cellranger", "--cellranger_input_dir",
                str(_crready(tmp_path, ["SRX0000001"])), "--samples", "all", "--cellranger_path", str(cr),
                "--transcriptome", str(_transcriptome(tmp_path)))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _tsv(tmp_path / "out" / "sample_status.tsv")[0]["verify_pass"] == ""


# ---------------------------------------------------------------------------
# Boolean parameters given on the command line (`--flag false` is the string "false" under the v2 parser)
# ---------------------------------------------------------------------------
@needs_pysam
@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_boolean_flags_false_on_the_command_line_are_honoured(tmp_path, parser):
    cr = _fake_cellranger(tmp_path)
    ready = _crready(tmp_path, ["SRX0000001"])
    proc = _run(tmp_path, "--start_step", "cellranger", "--cellranger_input_dir", str(ready), "--samples", "all",
                "--cellranger_path", str(cr), "--transcriptome", str(_transcriptome(tmp_path)),
                "--python_bin", sys.executable,
                "--stop_before_cellranger", "false", "--create_bam", "false", "--cellranger_screen_inputs", "false",
                "--run_hpv_quantification", "false", parser=parser)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = tmp_path / "out"
    args = (out / "cellranger" / "SRX0000001" / "outs" / "args.txt").read_text().splitlines()
    assert "--create-bam=false" in args                      # create_bam false
    assert not (out / "screening").exists()                  # cellranger_screen_inputs false: no screening step
    assert not (out / "hpv_quantification").exists()         # run_hpv_quantification false
    assert (out / "sample_status.tsv").exists()              # the completion handler read the flags too


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_stop_before_cellranger_true_on_the_command_line_skips_cellranger(tmp_path, parser):
    cr = _fake_cellranger(tmp_path)
    fq = tmp_path / "fq" / "SRX0000003"
    fq.mkdir(parents=True)
    for r in ("1", "2"):
        (fq / f"SRR9000001_{r}.fastq.gz").write_bytes(b"")
    proc = _run(tmp_path, "-stub", "--start_step", "fastq", "--fastq_input_dir", str(tmp_path / "fq"), "--samples", "all",
                "--cellranger_path", str(cr), "--transcriptome", str(_transcriptome(tmp_path)),
                "--stop_before_cellranger", "true", parser=parser)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not (tmp_path / "out" / "cellranger").exists()


@pytest.mark.parametrize("parser", [None, "v2"], ids=["default-parser", "v2-parser"])
def test_run_outside_repo_root_explains_missing_defaults(tmp_path, parser):
    """From another directory nextflow.config is not found; the workflow says so instead of failing on a null parameter."""
    env = os.environ.copy()
    env.pop("NXF_SYNTAX_PARSER", None)
    if parser:
        env["NXF_SYNTAX_PARSER"] = parser
    proc = subprocess.run(["nextflow", "-log", str(tmp_path / "nf.log"), "run", str(REPO_ROOT / "workflows" / "upstream.nf"),
                           "-stub", "-w", str(tmp_path / "work"), "--outdir", str(tmp_path / "out")],
                          cwd=tmp_path, capture_output=True, text=True, env=env)
    assert proc.returncode != 0
    assert "run from the repository root" in proc.stdout + proc.stderr
