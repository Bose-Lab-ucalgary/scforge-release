"""Tests for bin/assess_hybrid_reference.py — automated post-build assessment.

Run: uv run --no-project --with pytest pytest tests/reference/test_assess_hybrid_reference.py
"""
import importlib.util
import pathlib
import sys

import pytest

_BIN = pathlib.Path(__file__).resolve().parents[2] / "bin" / "assess_hybrid_reference.py"
_spec = importlib.util.spec_from_file_location("assess_hybrid_reference", _BIN)
asm = importlib.util.module_from_spec(_spec)
sys.modules["assess_hybrid_reference"] = asm
_spec.loader.exec_module(asm)


# A minimal HPV contig: E6 starts with ATG at pos 1; a 2nd gene deliberately
# does NOT start with ATG to exercise the non-ATG counter.
SEQ = "ATGAAAAAATAGGGGCCCATGTTT"  # len 24
GTF = (
    'chrHPV16\tPaVE\tgene\t1\t9\t.\t+\t.\tgene_id "HPV16_E6"; gene_name "E6"; gene_biotype "protein_coding";\n'
    'chrHPV16\tPaVE\tCDS\t1\t9\t.\t+\t0\tgene_id "HPV16_E6"; transcript_id "HPV16_E6-1"; gene_name "E6"; gene_biotype "protein_coding";\n'
)


def test_read_fasta():
    seqs = asm.read_fasta_str(">1\nACGT\n>chrHPV16\n" + SEQ + "\n")
    assert seqs["chrHPV16"] == SEQ
    assert seqs["1"] == "ACGT"


def test_check_atg_counts_ok_and_bad():
    seqs = {"chrHPV16": SEQ}
    res = asm.check_atg(seqs, GTF, ["chrHPV16"])
    assert res["chrHPV16"]["ok"] == 1   # CDS at pos1 = ATG
    assert res["chrHPV16"]["non_atg"] == 0


def test_check_biotype_flags_missing():
    no_bt = 'chrHPV16\tPaVE\tgene\t1\t9\t.\t+\t.\tgene_id "HPV16_E6"; gene_name "E6";\n'
    assert asm.check_biotype(no_bt, ["chrHPV16"]) == 1
    assert asm.check_biotype(GTF, ["chrHPV16"]) == 0


def test_check_clean_gene_ids_flags_specials():
    bad = 'chrHPV16\tPaVE\tgene\t1\t9\t.\t+\t.\tgene_id "HPV16_E6*"; gene_name "E6*"; gene_biotype "protein_coding";\n'
    assert asm.check_clean_gene_ids(bad, ["chrHPV16"]) == ["HPV16_E6*"]
    assert asm.check_clean_gene_ids(GTF, ["chrHPV16"]) == []


def test_contig_consistency():
    assert asm.contigs_consistent({"1", "chrHPV16"}, {"1", "chrHPV16"}, {"1", "chrHPV16"}) is True
    assert asm.contigs_consistent({"1"}, {"1", "chrHPV16"}, {"1", "chrHPV16"}) is False


def test_build_report_passes_on_good_minimal_reference(tmp_path):
    # assemble a tiny cellranger-like reference layout
    ref = tmp_path / "GRCh38_HPV"
    (ref / "fasta").mkdir(parents=True)
    (ref / "genes").mkdir()
    (ref / "star").mkdir()
    (ref / "fasta" / "genome.fa").write_text(">1\nACGT\n>chrHPV16\n" + SEQ + "\n")
    (ref / "genes" / "genes.gtf").write_text(GTF)
    (ref / "star" / "chrName.txt").write_text("1\nchrHPV16\n")
    report, ok = asm.build_report(str(ref), ["chrHPV16"])
    assert ok is True
    assert "chrHPV16" in report
    assert "ATG" in report


def test_a_missing_star_listing_is_reported_as_not_available(tmp_path):
    ref = tmp_path / "GRCh38_HPV"
    (ref / "fasta").mkdir(parents=True)
    (ref / "genes").mkdir()
    (ref / "fasta" / "genome.fa").write_text(">1\nACGT\n>chrHPV16\n" + SEQ + "\n")
    (ref / "genes" / "genes.gtf").write_text(GTF)
    report, ok = asm.build_report(str(ref), ["chrHPV16"])
    assert "star/chrName.txt not available" in report and "n/a (no geneInfo.tab)" in report


def test_an_hpv_contig_without_gtf_records_fails(tmp_path):
    ref = tmp_path / "GRCh38_HPV"
    (ref / "fasta").mkdir(parents=True)
    (ref / "genes").mkdir()
    (ref / "star").mkdir()
    (ref / "fasta" / "genome.fa").write_text(">1\nACGT\n>chrHPV16\n" + SEQ + "\n>chrHPV18\n" + SEQ + "\n")
    (ref / "genes" / "genes.gtf").write_text(GTF)                     # records for chrHPV16 only
    (ref / "star" / "chrName.txt").write_text("1\nchrHPV16\nchrHPV18\n")
    report, ok = asm.build_report(str(ref), ["chrHPV16", "chrHPV18"])
    assert ok is False and "no GTF record: chrHPV18" in report


def test_scan_fasta_streams_names_and_keeps_only_requested(tmp_path):
    fa = tmp_path / "g.fa"
    fa.write_text(">1 desc\nACGT\nAC\n>chrHPV16\n" + SEQ[:12] + "\n" + SEQ[12:] + "\n>2\nGG\n")
    names, seqs = asm.scan_fasta(fa, ["chrHPV16"])
    assert names == {"1", "chrHPV16", "2"}
    assert seqs == {"chrHPV16": SEQ}


def test_scan_gtf_plain_and_gzipped_keeps_only_hpv_records(tmp_path):
    import gzip
    human = '1\tHAVANA\tgene\t1\t9\t.\t+\t.\tgene_id "ENSG1"; gene_type "protein_coding";\n'
    text = "#comment\n" + human + GTF
    plain = tmp_path / "g.gtf"
    plain.write_text(text)
    gz = tmp_path / "g.gtf.gz"
    with gzip.open(gz, "wt") as fh:
        fh.write(text)
    for path in (plain, gz):
        contigs, hpv_text = asm.scan_gtf(path, ["chrHPV16"])
        assert contigs == {"1", "chrHPV16"}
        assert hpv_text == GTF


def test_build_report_fails_on_non_atg_cds(tmp_path):
    ref = tmp_path / "GRCh38_HPV"
    for d in ("fasta", "genes", "star"):
        (ref / d).mkdir(parents=True)
    bad_seq = "CCC" + SEQ[3:]
    (ref / "fasta" / "genome.fa").write_text(">1\nACGT\n>chrHPV16\n" + bad_seq + "\n")
    # four CDS starts that are not ATG exceeds the allowed baseline of three
    gtf = "".join(
        f'chrHPV16\tPaVE\tCDS\t{s}\t{s + 5}\t.\t+\t0\tgene_id "HPV16_G{s}"; gene_biotype "protein_coding";\n'
        for s in (1, 4, 7, 10)
    )
    (ref / "genes" / "genes.gtf").write_text(gtf)
    report, ok = asm.build_report(str(ref), ["chrHPV16"])
    assert ok is False
    assert "FAIL" in report
