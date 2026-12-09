"""Tests for the extended validators (guardrail behavior).

Run: uv run --no-project --with pytest pytest tests/reference/test_validators.py
"""
import json
import pathlib
import subprocess
import sys

BIN = pathlib.Path(__file__).resolve().parents[2] / "bin"


def _run(script, *args):
    return subprocess.run(
        [sys.executable, str(BIN / script), *args],
        capture_output=True, text=True,
    )


# ---------------- validate_gtf.py ----------------

GOOD_GTF = (
    'chrHPV16\tPaVE\tgene\t104\t559\t.\t+\t.\tgene_id "HPV16_E6"; gene_name "E6"; gene_biotype "protein_coding";\n'
    'chrHPV16\tPaVE\ttranscript\t104\t559\t.\t+\t.\tgene_id "HPV16_E6"; transcript_id "HPV16_E6-1"; gene_biotype "protein_coding";\n'
    'chrHPV16\tPaVE\texon\t104\t559\t.\t+\t.\tgene_id "HPV16_E6"; transcript_id "HPV16_E6-1"; gene_biotype "protein_coding"; exon_number "1";\n'
)
GTF_NO_BIOTYPE = (
    'chrHPV16\tPaVE\tgene\t104\t559\t.\t+\t.\tgene_id "HPV16_E6"; gene_name "E6";\n'
    'chrHPV16\tPaVE\ttranscript\t104\t559\t.\t+\t.\tgene_id "HPV16_E6"; transcript_id "HPV16_E6-1";\n'
    'chrHPV16\tPaVE\texon\t104\t559\t.\t+\t.\tgene_id "HPV16_E6"; transcript_id "HPV16_E6-1"; exon_number "1";\n'
)


def test_gtf_require_biotype_fails_when_missing(tmp_path):
    g = tmp_path / "in.gtf"; g.write_text(GTF_NO_BIOTYPE)
    r = _run("validate_gtf.py", "--input", str(g), "--output", str(tmp_path / "o.json"), "--require-biotype")
    assert r.returncode != 0


def test_gtf_require_biotype_passes_when_present(tmp_path):
    g = tmp_path / "in.gtf"; g.write_text(GOOD_GTF)
    out = tmp_path / "o.json"
    r = _run("validate_gtf.py", "--input", str(g), "--output", str(out), "--require-biotype")
    assert r.returncode == 0, r.stderr
    assert json.loads(out.read_text())["passed"] is True


def test_gtf_require_biotype_accepts_gene_type(tmp_path):
    # GENCODE human GTF uses gene_type (not gene_biotype); must satisfy the guardrail.
    gencode = (
        'chr1\tHAVANA\tgene\t1\t9\t.\t+\t.\tgene_id "ENSG1"; gene_type "protein_coding"; gene_name "A";\n'
        'chr1\tHAVANA\ttranscript\t1\t9\t.\t+\t.\tgene_id "ENSG1"; transcript_id "ENST1"; gene_type "protein_coding";\n'
        'chr1\tHAVANA\texon\t1\t9\t.\t+\t.\tgene_id "ENSG1"; transcript_id "ENST1"; gene_type "protein_coding"; exon_number "1";\n'
    )
    g = tmp_path / "in.gtf"; g.write_text(gencode)
    r = _run("validate_gtf.py", "--input", str(g), "--output", str(tmp_path / "o.json"), "--require-biotype")
    assert r.returncode == 0, r.stderr


def test_gtf_with_a_failed_check_exits_nonzero_and_writes_the_report(tmp_path):
    bad_id = GOOD_GTF.replace('gene_id "HPV16_E6"', 'gene_id "HPV16 E6"')           # whitespace in an id
    g = tmp_path / "in.gtf"; g.write_text(bad_id)
    out = tmp_path / "o.json"
    r = _run("validate_gtf.py", "--input", str(g), "--output", str(out))
    assert r.returncode != 0
    assert json.loads(out.read_text())["passed"] is False


def test_gtf_require_contigs_fails_when_absent(tmp_path):
    g = tmp_path / "in.gtf"; g.write_text(GOOD_GTF)
    r = _run("validate_gtf.py", "--input", str(g), "--output", str(tmp_path / "o.json"),
             "--require-contigs", "chrHPV16,chrHPV18")  # chrHPV18 missing
    assert r.returncode != 0


# ---------------- validate_fasta.py ----------------

GOOD_FA = ">1\nACGT\n>chrHPV16\nACGTACGT\n"


def test_fasta_require_contigs_fails_when_absent(tmp_path):
    fa = tmp_path / "in.fa"; fa.write_text(GOOD_FA)
    r = _run("validate_fasta.py", "--input", str(fa), "--output", str(tmp_path / "o.json"),
             "--require-contigs", "chrHPV16,chrHPV52")  # chrHPV52 missing
    assert r.returncode != 0


def test_fasta_require_contigs_passes_when_present(tmp_path):
    fa = tmp_path / "in.fa"; fa.write_text(GOOD_FA)
    out = tmp_path / "o.json"
    r = _run("validate_fasta.py", "--input", str(fa), "--output", str(out),
             "--require-contigs", "chrHPV16")
    assert r.returncode == 0, r.stderr
    assert "chrHPV16" in json.loads(out.read_text())["contigs"]
