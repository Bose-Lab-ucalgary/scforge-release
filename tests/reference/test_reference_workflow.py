"""Run workflows/reference.nf end to end on tiny generated inputs.

* stub run  : checks the wiring of every process (`-stub`).
* real run  : executes the actual bin/ scripts through Nextflow; only
  `cellranger mkref` is replaced by a fake that lays out the same directories,
  and the NCBI genomes by an offline cache, so no network or licence is needed.

Run under Java 17+ (e.g. `module load java/openjdk-23.0.1`).
"""

from __future__ import annotations

import json
import os
import random
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TYPES_TSV = REPO_ROOT / "assets" / "hpv_types.tsv"
ROWS = [dict(zip(["type", "contig", "pave_id", "genbank"], ln.split("\t")))
        for ln in TYPES_TSV.read_text().splitlines()[1:]]
TYPES = [r["type"] for r in ROWS]
ACCESSION = {r["type"]: r["genbank"] for r in ROWS}

pytestmark = pytest.mark.skipif(shutil.which("nextflow") is None, reason="nextflow not on PATH")


def _seq(seed: int, n: int = 7800) -> str:  # inside the 7700-8050 bp HPV length gate
    rng = random.Random(seed)
    return "ATG" + "".join(rng.choice("ACGT") for _ in range(n - 3))


def _make_inputs(root: Path) -> dict[str, Path]:
    """Tiny human refdata dir + 8 PaVE-style GFFs (one gene E6 each, ATG start)."""
    refdata = root / "refdata"
    (refdata / "fasta").mkdir(parents=True)
    (refdata / "genes").mkdir()
    (refdata / "fasta" / "genome.fa").write_text(">1\nACGTACGTAC\n>2\nGGGGCCCCAA\n")
    (refdata / "genes" / "genes.gtf").write_text(
        '#header\n1\tHAVANA\tgene\t1\t9\t.\t+\t.\tgene_id "ENSG1"; gene_type "protein_coding"; gene_name "A";\n'
        '1\tHAVANA\ttranscript\t1\t9\t.\t+\t.\tgene_id "ENSG1"; transcript_id "ENST1"; gene_type "protein_coding";\n'
        '1\tHAVANA\texon\t1\t9\t.\t+\t.\tgene_id "ENSG1"; transcript_id "ENST1"; gene_type "protein_coding"; exon_number "1";\n'
    )
    pave = root / "pave"
    pave.mkdir()
    canon = {}
    for i, t in enumerate(TYPES):
        s = _seq(1000 + i)
        canon[t] = s
        (pave / f"{t}REF.gff").write_text(
            f"##gff-version 3\n##sequence-region {t}REF 1 {len(s)}\n"
            f"{t}REF\tPaVE\tregion\t1\t{len(s)}\t.\t+\t.\tID={t}REF;Is_circular=true\n"
            f"{t}REF\tPaVE\tgene\t1\t99\t.\t+\t.\tID={t}_E6;Name=E6\n"
            f"{t}REF\tPaVE\tCDS\t1\t99\t.\t+\t0\tID={t}-E6;Name=E6 protein;Parent={t}_E6\n"
            f"##FASTA\n>{t}REF\n{s}\n"
        )
    cache = root / "canonicals.fasta"
    cache.write_text("".join(f">{t} {ACCESSION[t]}\n{s}\n" for t, s in canon.items()))
    (refdata / "reference.json").write_text(json.dumps({"genomes": ["GRCh38"], "version": "2024-A-test"}))
    return {"refdata": refdata, "pave": pave, "cache": cache}


FAKE_CELLRANGER = """\
#!/usr/bin/env bash
# Stand-in for `cellranger mkref`: same CLI, same output layout, no indexing.
set -euo pipefail
[[ "$1" == "mkref" ]] || { echo "fake cellranger: only mkref" >&2; exit 2; }
for a in "$@"; do
  case "$a" in
    --genome=*) genome="${a#*=}";;
    --fasta=*)  fasta="${a#*=}";;
    --genes=*)  genes="${a#*=}";;
  esac
done
mkdir -p "$genome/fasta" "$genome/genes" "$genome/star"
cp "$fasta" "$genome/fasta/genome.fa"
gzip -c "$genes" > "$genome/genes/genes.gtf.gz"
grep '^>' "$fasta" | cut -c2- | cut -d' ' -f1 > "$genome/star/chrName.txt"
"""


# Same fake, but its STAR index lists a contig the FASTA does not have: the
# assessment fails while the strain verification (sequences are right) passes.
FAKE_CELLRANGER_INCONSISTENT = FAKE_CELLRANGER + 'echo "extra_contig" >> "$genome/star/chrName.txt"\n'


def _fake_cellranger(tmp: Path, body: str = FAKE_CELLRANGER) -> Path:
    crdir = tmp / "crbin"
    crdir.mkdir()
    exe = crdir / "cellranger"
    exe.write_text(body)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return crdir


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



def _nf(tmp: Path, outdir: Path, inputs: dict, *extra: str, env_extra: dict | None = None):
    env = os.environ.copy()
    env.pop("NXF_SYNTAX_PARSER", None)
    env.update(env_extra or {})
    env["PATH"] = f"{_python_shim(tmp)}{os.pathsep}{env['PATH']}"
    cmd = [
        "nextflow", "-log", str(tmp / "nf.log"), "run", "workflows/reference.nf",
        "-profile", "test", "-w", str(tmp / "work"),
        "--human_refdata", str(inputs["refdata"]),
        "--pave_gff_dir", str(inputs["pave"]),
        "--outdir", str(outdir),
        *extra,
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, env=env)
    _assert_launched(tmp, proc)
    return proc


@pytest.mark.parametrize("parser", [None, "v2"], ids=["default-parser", "v2-parser"])
def test_stub_run_completes_and_publishes(tmp_path, parser):
    inputs = _make_inputs(tmp_path)
    out = tmp_path / "out"
    proc = _nf(tmp_path, out, inputs, "-stub",
               env_extra={"NXF_SYNTAX_PARSER": parser} if parser else None)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (out / "GRCh38_HPV" / "fasta" / "genome.fa").exists()
    for t in TYPES:
        assert (out / "artifacts" / "hpv" / f"chr{t}.fa").exists()
    assert (out / "qc" / "hpv_strain_verification.json").exists()
    assert (out / "build_manifest.json").exists()


def test_missing_required_param_fails_clearly(tmp_path):
    inputs = _make_inputs(tmp_path)
    inputs["refdata"] = Path("<set me>")
    proc = _nf(tmp_path, tmp_path / "out", inputs, "-stub")
    assert proc.returncode != 0
    assert "--human_refdata" in proc.stdout + proc.stderr


def test_run_outside_repo_root_explains_missing_defaults(tmp_path):
    inputs = _make_inputs(tmp_path)
    proc = subprocess.run(
        ["nextflow", "-log", str(tmp_path / "nf.log"), "run", str(REPO_ROOT / "workflows" / "reference.nf"),
         "-stub", "-w", str(tmp_path / "work"),
         "--human_refdata", str(inputs["refdata"]), "--pave_gff_dir", str(inputs["pave"])],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "run from the repository root" in proc.stdout + proc.stderr


def test_real_run_with_fake_mkref_builds_and_verifies(tmp_path):
    inputs = _make_inputs(tmp_path)
    crdir = _fake_cellranger(tmp_path)
    out = tmp_path / "out"
    proc = _nf(tmp_path, out, inputs,
               "--cellranger_path", str(crdir),
               "--verify_offline_cache", str(inputs["cache"]))
    assert proc.returncode == 0, proc.stdout + proc.stderr

    ref = out / "GRCh38_HPV"
    names = [l[1:].split()[0] for l in (ref / "fasta" / "genome.fa").read_text().splitlines() if l.startswith(">")]
    assert names == ["1", "2"] + [f"chr{t}" for t in TYPES]  # human first, HPV sorted by name

    verification = json.loads((out / "qc" / "hpv_strain_verification.json").read_text())
    assert [r["contig"] for r in verification] == [f"chr{t}" for t in TYPES]
    assert all(r["ok"] for r in verification)
    assert "VERDICT: PASS" in (out / "qc" / "hybrid_reference_assessment.md").read_text()
    manifest = json.loads((out / "build_manifest.json").read_text())
    assert [t["genbank"] for t in manifest["hpv_types"]][0] == "NC_001526.4"
    # human base comes from the refdata's own reference.json, not a hard-coded string
    assert manifest["human_base"] == {
        "refdata_dir": "refdata",
        "reference_json": {"genomes": ["GRCh38"], "version": "2024-A-test"},
    }
    assert manifest["assessment"].startswith("## VERDICT: PASS")
    assert (out / "GRCh38_HPV" / "star" / "chrName.txt").exists()
    assert not list(out.glob("GRCh38_HPV.partial*"))


def test_real_run_fails_when_a_contig_is_mislabelled(tmp_path):
    """A mislabelled contig: the PaVE file of one type carries the genome of another -> the build must fail."""
    inputs = _make_inputs(tmp_path)
    gff16 = (inputs["pave"] / "HPV16REF.gff").read_text()
    seq16 = gff16.split("##FASTA\n>HPV16REF\n")[1].strip()
    gff52 = (inputs["pave"] / "HPV52REF.gff").read_text()
    head, _ = gff52.split("##FASTA\n")
    (inputs["pave"] / "HPV52REF.gff").write_text(head + f"##FASTA\n>HPV52REF\n{seq16}\n")
    crdir = _fake_cellranger(tmp_path)
    proc = _nf(tmp_path, tmp_path / "out", inputs,
               "--cellranger_path", str(crdir),
               "--verify_offline_cache", str(inputs["cache"]))
    assert proc.returncode != 0
    assert "MISLABEL: labelled HPV52 but sequence matches HPV16" in proc.stdout + proc.stderr
    out = tmp_path / "out"
    assert not (out / "GRCh38_HPV").exists()  # an unverified reference is never published
    assert not (out / "build_manifest.json").exists()


def test_real_run_fails_when_the_assessment_fails(tmp_path):
    """Verification passes but the assessment fails: still no reference and no manifest."""
    inputs = _make_inputs(tmp_path)
    crdir = _fake_cellranger(tmp_path, FAKE_CELLRANGER_INCONSISTENT)
    proc = _nf(tmp_path, tmp_path / "out", inputs,
               "--cellranger_path", str(crdir),
               "--verify_offline_cache", str(inputs["cache"]))
    out = tmp_path / "out"
    assert proc.returncode != 0, proc.stdout + proc.stderr
    assert "Contig consistency (FASTA/GTF/STAR): **FAIL**" in proc.stdout + proc.stderr
    assert (out / "qc" / "hpv_strain_verification.json").exists()  # verification itself passed
    assert not (out / "GRCh38_HPV").exists()
    assert not (out / "build_manifest.json").exists()


def test_relative_outdir_publishes_into_launch_dir_layout(tmp_path):
    """--outdir may be relative: the reference lands next to qc/ and the manifest."""
    inputs = _make_inputs(tmp_path)
    crdir = _fake_cellranger(tmp_path)
    rel = "reloutdir_" + tmp_path.name
    proc = _nf(tmp_path, Path(rel), inputs,
               "--cellranger_path", str(crdir),
               "--verify_offline_cache", str(inputs["cache"]))
    out = REPO_ROOT / rel
    try:
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert (out / "GRCh38_HPV" / "fasta" / "genome.fa").exists()
        assert (out / "qc" / "hpv_strain_verification.json").exists()
        assert (out / "build_manifest.json").exists()
    finally:
        shutil.rmtree(out, ignore_errors=True)
