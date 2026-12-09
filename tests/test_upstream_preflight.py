"""Pre-flight check of workflows/upstream.nf: a missing Cell Ranger must fail
in the very first process, before any sample is touched.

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


def _cellranger_ready(root: Path) -> Path:
    """One empty Cell Ranger-ready sample directory (enough for a -stub run)."""
    d = root / "crready" / "SRX0000001"
    d.mkdir(parents=True)
    for name in ("SRX0000001_S1_L001_R1_001.fastq.gz", "SRX0000001_S1_L001_R2_001.fastq.gz"):
        (d / name).write_bytes(b"")
    return d.parent


@pytest.mark.parametrize("parser", [None, "v2"], ids=["default-parser", "v2-parser"])
def test_missing_cellranger_fails_early(tmp_path, parser):
    env = os.environ.copy()
    env.pop("NXF_SYNTAX_PARSER", None)
    if parser:
        env["NXF_SYNTAX_PARSER"] = parser
    cmd = [
        "nextflow", "-log", str(tmp_path / "nf.log"), "run", "workflows/upstream.nf",
        "-profile", "test", "-stub", "-w", str(tmp_path / "work"),
        "--start_step", "cellranger",
        "--cellranger_input_dir", str(_cellranger_ready(tmp_path)),
        "--samples", "all",
        "--outdir", str(tmp_path / "out"),
        "--cellranger_path", "/nonexistent",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, env=env)
    assert proc.returncode != 0, proc.stdout + proc.stderr
    assert "cellranger_path" in proc.stderr, proc.stderr
    assert "README#install" in proc.stderr, proc.stderr
    # "Within the first process": exactly one task ran (CHECK_CELLRANGER), no sample work started.
    tasks = [p for p in (tmp_path / "work").glob("*/*") if (p / ".command.sh").exists()]
    assert len(tasks) == 1, [str(t) for t in tasks]
    assert "CHECK_CELLRANGER" in (tmp_path / "nf.log").read_text()


@pytest.mark.parametrize("parser", [None, "v2"], ids=["default-parser", "v2-parser"])
def test_missing_cellranger_fails_first_with_the_documented_minimal_command(tmp_path, parser):
    """No input given at all: the Cell Ranger check still comes first and explains itself."""
    env = os.environ.copy()
    env.pop("NXF_SYNTAX_PARSER", None)
    if parser:
        env["NXF_SYNTAX_PARSER"] = parser
    cmd = [
        "nextflow", "-log", str(tmp_path / "nf.log"), "run", "workflows/upstream.nf",
        "-profile", "test", "-stub", "-w", str(tmp_path / "work"), "--outdir", str(tmp_path / "out"),
        "--cellranger_path", "/nonexistent",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, env=env)
    assert proc.returncode != 0
    assert "cellranger_path" in proc.stderr and "README#install" in proc.stderr, proc.stderr


@pytest.mark.parametrize("parser", [None, "v2"], ids=["default-parser", "v2-parser"])
def test_no_other_process_starts_before_the_check_even_with_valid_inputs(tmp_path, parser):
    """With everything else in order, a missing Cell Ranger still leaves exactly one task behind."""
    import gzip
    t = tmp_path / "GRCh38_HPV" / "genes"
    t.mkdir(parents=True)
    with gzip.open(t / "genes.gtf.gz", "wt") as fh:
        fh.write('chrHPV16\tPaVE\texon\t1\t99\t.\t+\t.\tgene_id "HPV16_E6"; transcript_id "T";\n')
    env = os.environ.copy()
    env.pop("NXF_SYNTAX_PARSER", None)
    if parser:
        env["NXF_SYNTAX_PARSER"] = parser
    cmd = [
        "nextflow", "-log", str(tmp_path / "nf.log"), "run", "workflows/upstream.nf",
        "-profile", "test", "-stub", "-w", str(tmp_path / "work"), "--outdir", str(tmp_path / "out"),
        "--start_step", "cellranger", "--cellranger_input_dir", str(_cellranger_ready(tmp_path)),
        "--samples", "all", "--transcriptome", str(t.parent), "--cellranger_path", "/nonexistent",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, env=env)
    assert proc.returncode != 0
    assert "README#install" in proc.stderr, proc.stderr
    tasks = [p for p in (tmp_path / "work").glob("*/*") if (p / ".command.sh").exists()]
    assert len(tasks) == 1, [str(t) for t in tasks]
