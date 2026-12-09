"""Tests for bin/prepare_hpv_reference.py — PaVE GFF (+embedded FASTA) -> Cell Ranger FASTA+GTF.

Run: uv run --no-project --with pytest pytest tests/reference/test_prepare_hpv_reference.py
"""
import importlib.util
import pathlib
import sys

import pytest

_BIN = pathlib.Path(__file__).resolve().parents[2] / "bin" / "prepare_hpv_reference.py"
_spec = importlib.util.spec_from_file_location("prepare_hpv_reference", _BIN)
phr = importlib.util.module_from_spec(_spec)
sys.modules["prepare_hpv_reference"] = phr  # required so @dataclass can resolve module
_spec.loader.exec_module(phr)


# A tiny synthetic PaVE-style GFF3 with embedded FASTA:
#   - GA  : single-exon gene 1-9
#   - GB* : spliced gene, two segments 1-3 and 7-9 (asterisk URL-encoded %2A)
MINI_GFF = """\
##gff-version 3
##sequence-region TESTV 1 12
TESTV\tPaVE\tregion\t1\t12\t.\t+\t.\tID=TESTV;Name=test genome;Is_circular=true
TESTV\tPaVE\tbinding_site\t2\t4\t.\t+\t.\tID=bs1;Name=E2BS
TESTV\tPaVE\tgene\t1\t9\t.\t+\t.\tID=TESTV_GA;Name=GA
TESTV\tPaVE\tCDS\t1\t9\t.\t+\t0\tID=TESTV-GA;Name=GA protein;Parent=TESTV_GA
TESTV\tPaVE\tgene\t1\t3\t.\t+\t.\tID=TESTV_GB%2A;Name=GB%2A
TESTV\tPaVE\tCDS\t1\t3\t.\t+\t0\tID=TESTV-GB%2A;Name=GB%2A protein;Parent=TESTV_GB%2A
TESTV\tPaVE\tgene\t7\t9\t.\t+\t.\tID=TESTV_GB%2A;Name=GB%2A
TESTV\tPaVE\tCDS\t7\t9\t.\t+\t0\tID=TESTV-GB%2A;Name=GB%2A protein;Parent=TESTV_GB%2A
##FASTA
>TESTV
ATGAAATAGCCC
"""


# ---- parsing ----------------------------------------------------------------

def test_parse_extracts_embedded_sequence():
    parsed = phr.parse_pave_gff(MINI_GFF)
    assert parsed.sequence == "ATGAAATAGCCC"
    assert parsed.seqid == "TESTV"
    assert parsed.length == 12


def test_parse_url_decodes_names():
    parsed = phr.parse_pave_gff(MINI_GFF)
    names = {f.attrs.get("Name") for f in parsed.features if f.feature == "gene"}
    assert "GB*" in names  # %2A -> *
    assert "GA" in names


# ---- gene models ------------------------------------------------------------

def test_build_gene_models_returns_only_orf_genes():
    parsed = phr.parse_pave_gff(MINI_GFF)
    models = phr.build_gene_models(parsed)
    assert {m.name for m in models} == {"GA", "GB*"}  # region/binding_site excluded


def test_spliced_gene_merges_segments():
    parsed = phr.parse_pave_gff(MINI_GFF)
    models = {m.name: m for m in phr.build_gene_models(parsed)}
    gb = models["GB*"]
    assert len(gb.segments) == 2
    assert gb.span == (1, 9)  # min start .. max end across segments
    ga = models["GA"]
    assert len(ga.segments) == 1
    assert ga.span == (1, 9)


# ---- gene_id namespacing ----------------------------------------------

def test_safe_gene_id_strips_asterisk():
    assert phr.safe_gene_id("HPV16", "E6*") == "HPV16_E6star"


def test_safe_gene_id_handles_caret():
    assert phr.safe_gene_id("HPV16", "E1^E4") == "HPV16_E1_E4"


def test_safe_gene_id_plain():
    assert phr.safe_gene_id("HPV16", "E6") == "HPV16_E6"


# ---- GTF emission -----------------------------------------------------

def _gtf_lines(hpv_type="TESTV", contig="chrTESTV"):
    parsed = phr.parse_pave_gff(MINI_GFF)
    models = phr.build_gene_models(parsed)
    gtf = phr.to_gtf(models, contig=contig, hpv_type=hpv_type)
    return [l for l in gtf.splitlines() if l and not l.startswith("#")]


def test_gtf_every_record_has_gene_biotype():
    lines = _gtf_lines()
    assert lines
    assert all('gene_biotype "' in l for l in lines)


def test_gtf_every_record_has_gene_type():
    # GENCODE human base uses gene_type; emit it on HPV records too for a
    # uniform merged GTF.
    lines = _gtf_lines()
    assert all('gene_type "' in l for l in lines)


def test_gtf_gene_id_distinct_from_gene_name_and_no_special_chars():
    import re
    for l in _gtf_lines():
        gid = re.search(r'gene_id "([^"]+)"', l).group(1)
        assert "*" not in gid and "^" not in gid and "%" not in gid
        gname = re.search(r'gene_name "([^"]+)"', l)
        if gname:
            # for the asterisk gene the id and name must differ
            if gname.group(1) == "GB*":
                assert gid != "GB*"


def test_gtf_preserves_asterisk_in_gene_name():
    lines = _gtf_lines()
    assert any('gene_name "GB*"' in l for l in lines)


def test_gtf_contains_all_feature_types_per_gene():
    lines = _gtf_lines()
    feats = [l.split("\t")[2] for l in lines]
    assert "gene" in feats and "transcript" in feats and "exon" in feats and "CDS" in feats
    # GA: 1 gene,1 transcript,1 exon,1 CDS ; GB*: 1 gene,1 transcript,2 exon,2 CDS
    assert feats.count("gene") == 2
    assert feats.count("transcript") == 2
    assert feats.count("exon") == 3
    assert feats.count("CDS") == 3


def test_gtf_uses_target_contig_name():
    lines = _gtf_lines(contig="chrTESTV")
    assert all(l.split("\t")[0] == "chrTESTV" for l in lines)


# ---- FASTA emission ---------------------------------------------------------

def test_fasta_renames_header_and_uppercases():
    parsed = phr.parse_pave_gff(MINI_GFF)
    fa = phr.to_fasta(parsed.sequence, contig="chrTESTV", width=6)
    assert fa.splitlines()[0] == ">chrTESTV"
    assert fa.splitlines()[1] == "ATGAAA"  # wrapped at width=6, uppercased
    assert fa.splitlines()[2] == "TAGCCC"
