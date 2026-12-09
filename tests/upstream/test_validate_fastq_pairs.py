"""bin/validate_fastq.py: the pair check compares read names by their mate suffix and a name mismatch makes the pair invalid."""
from __future__ import annotations

import gzip
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("validate_fastq_pairs", REPO / "bin" / "validate_fastq.py")
vf = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = vf
spec.loader.exec_module(vf)


def _fastq(path: Path, names):
    with gzip.open(path, "wt") as fh:
        for n in names:
            fh.write(f"@{n}\nACGTACGTACGT\n+\nIIIIIIIIIIII\n")
    return str(path)


def test_the_mate_suffix_is_one_trailing_slash_digit():
    assert vf._strip_mate_suffix("@r1/1") == "@r1" and vf._strip_mate_suffix("@r1/2") == "@r1"
    assert vf._strip_mate_suffix("@run.11") == "@run.11" and vf._strip_mate_suffix("@run.1") == "@run.1"
    assert vf._strip_mate_suffix("@a/11") == "@a/11"                  # not a character set: only /1 or /2 at the end


def test_matching_names_pass(tmp_path):
    names = [f"read{i}" for i in range(120)]
    r1 = _fastq(tmp_path / "S_R1.fastq.gz", [n + "/1" for n in names])
    r2 = _fastq(tmp_path / "S_R2.fastq.gz", [n + "/2" for n in names])
    res = vf.validate_paired_reads(r1, r2)
    assert res["valid"] and res["header_sample_match"]


def test_names_that_differ_by_a_trailing_digit_do_not_match(tmp_path):
    r1 = _fastq(tmp_path / "S_R1.fastq.gz", [f"run.{i}" for i in range(120)])
    r2 = _fastq(tmp_path / "S_R2.fastq.gz", [f"run.{i}1" for i in range(120)])      # a character-set rstrip of '/1' would make these equal
    res = vf.validate_paired_reads(r1, r2)
    assert not res["header_sample_match"]


def test_a_header_mismatch_makes_the_pair_and_the_report_invalid(tmp_path):
    r1 = _fastq(tmp_path / "S_S1_L001_R1_001.fastq.gz", [f"a{i}" for i in range(120)])
    r2 = _fastq(tmp_path / "S_S1_L001_R2_001.fastq.gz", [f"b{i}" for i in range(120)])
    res = vf.validate_paired_reads(r1, r2)
    assert res["valid"] is False and any("Header correspondence" in e for e in res["errors"])
    report = vf.validate_fastq_files([r1, r2], "S")
    assert report["overall_valid"] is False


def test_the_header_check_scales_to_the_number_of_pairs_examined(tmp_path):
    names = [f"read{i}" for i in range(20)]                                   # fewer than 100 pairs, all matching
    r1 = _fastq(tmp_path / "S_S1_L001_R1_001.fastq.gz", [n + "/1" for n in names])
    r2 = _fastq(tmp_path / "S_S1_L001_R2_001.fastq.gz", [n + "/2" for n in names])
    assert vf.validate_paired_reads(r1, r2)["valid"]
    r2b = _fastq(tmp_path / "S_S1_L002_R2_001.fastq.gz", [f"x{i}" for i in range(20)])
    assert not vf.validate_paired_reads(r1, r2b)["valid"]


def test_empty_files_have_no_headers_to_compare(tmp_path):
    r1 = _fastq(tmp_path / "S_S1_L001_R1_001.fastq.gz", [])
    r2 = _fastq(tmp_path / "S_S1_L001_R2_001.fastq.gz", [])
    assert vf.validate_paired_reads(r1, r2)["header_sample_match"] is True
