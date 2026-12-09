#!/usr/bin/env python3
"""Tests for the screen_cellranger_ready length-gate behavior.

An R1 median length outside [valid_r1_min, valid_r1_max] (default 24-35) is
rejected, unless the preparation step has already determined via entropy
discrimination that the sample IS valid long-R1 10x v3: when
prep.validation.is_10x_compatible is True, the length gate is a warning
rather than a reject.
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def _load(modname: str):
    """Import a script from /bin/<modname>.py as a module."""
    spec = importlib.util.spec_from_file_location(
        modname, _REPO / "bin" / f"{modname}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_fastq(path: Path, read_len: int, n: int = 50) -> None:
    seq = "ACGT" * (read_len // 4 + 1)
    seq = seq[:read_len]
    qual = "I" * read_len
    with gzip.open(path, "wt") as fh:
        for i in range(n):
            fh.write(f"@read_{i}\n{seq}\n+\n{qual}\n")


def _make_sample_dir(tmpdir: Path, *, r1_len: int, r2_len: int,
                     prep_validation: dict | None) -> Path:
    # arbitrary sentinel — must match SAMPLE_PATTERN ^SR[RXS]\d+.*$
    sid = "SRX1234567"
    sd = tmpdir / sid
    sd.mkdir()
    _write_fastq(sd / f"{sid}_S1_L001_R1_001.fastq.gz", r1_len)
    _write_fastq(sd / f"{sid}_S1_L001_R2_001.fastq.gz", r2_len)
    prep = {
        "sample_id": sid,
        "success": True,
        "lanes": 1,
        "output_files": {},
        "errors": [],
        "warnings": [],
    }
    if prep_validation is not None:
        prep["validation"] = prep_validation
    (sd / "preparation_report.json").write_text(json.dumps(prep))
    return sd


def _run_screen(screen, sd: Path) -> dict:
    report_path = sd / "screen_report.json"
    argv = [
        "screen_cellranger_ready",
        "--sample-id", sd.name,
        "--fastq-dir", str(sd),
        "--report", str(report_path),
        "--valid-r1-min", "24",
        "--valid-r1-max", "35",
        "--require-r2",
    ]
    old = sys.argv
    sys.argv = argv
    try:
        screen.main()
    finally:
        sys.argv = old
    return json.loads(report_path.read_text())


class ScreenLengthGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.screen = _load("screen_cellranger_ready")

    def test_long_r1_with_prep_10x_true_passes(self):
        """Long-R1 v3 (R1=150bp) but prep says is_10x_compatible=True -> PASS."""
        with tempfile.TemporaryDirectory() as td:
            sd = _make_sample_dir(
                Path(td),
                r1_len=150, r2_len=150,
                prep_validation={
                    "is_10x_compatible": True,
                    "is_bulk_rnaseq": False,
                    "r1_length_bp": 150.0,
                    "r2_length_bp": 150.0,
                    "validation_warnings": ["Long-R1 10x detected"],
                },
            )
            rpt = _run_screen(self.screen, sd)
            self.assertTrue(rpt["pass"], rpt.get("reason"))

    def test_long_r1_with_prep_bulk_true_fails(self):
        """Long-R1+R2 with prep says bulk -> still rejected."""
        with tempfile.TemporaryDirectory() as td:
            sd = _make_sample_dir(
                Path(td),
                r1_len=150, r2_len=150,
                prep_validation={
                    "is_10x_compatible": False,
                    "is_bulk_rnaseq": True,
                    "r1_length_bp": 150.0,
                    "r2_length_bp": 150.0,
                    "validation_warnings": ["Bulk RNA-seq detected"],
                },
            )
            rpt = _run_screen(self.screen, sd)
            self.assertFalse(rpt["pass"])
            self.assertIn("not 10x-compatible", rpt["reason"])

    def test_long_r1_with_prep_validation_missing_falls_back_to_length(self):
        """No validation block in the prep report -> length gate applies."""
        with tempfile.TemporaryDirectory() as td:
            sd = _make_sample_dir(
                Path(td), r1_len=150, r2_len=150, prep_validation=None,
            )
            rpt = _run_screen(self.screen, sd)
            self.assertFalse(rpt["pass"])
            self.assertIn("R1 median length", rpt["reason"])

    def test_short_r1_passes_normally(self):
        """Standard 10x v3 R1=28bp -> PASS regardless of prep validation."""
        with tempfile.TemporaryDirectory() as td:
            sd = _make_sample_dir(
                Path(td),
                r1_len=28, r2_len=90,
                prep_validation={
                    "is_10x_compatible": True,
                    "is_bulk_rnaseq": False,
                    "r1_length_bp": 28.0,
                    "r2_length_bp": 90.0,
                    "validation_warnings": [],
                },
            )
            rpt = _run_screen(self.screen, sd)
            self.assertTrue(rpt["pass"], rpt.get("reason"))


class SamplePatternTests(unittest.TestCase):
    """Pin the accepted sample-id prefixes: SRR/SRX/SRS (SRA) + HRR/HRX/HRS (GSA-Human)."""

    @classmethod
    def setUpClass(cls):
        cls.screen = _load("screen_cellranger_ready")

    def test_sra_prefixes_match(self):
        for sid in ("SRR123456", "SRX1234567", "SRS9999999"):
            self.assertTrue(bool(self.screen.SAMPLE_PATTERN.match(sid)), sid)

    def test_gsa_human_prefixes_match(self):
        for sid in ("HRR907945", "HRX659735", "HRS550468"):
            self.assertTrue(bool(self.screen.SAMPLE_PATTERN.match(sid)), sid)

    def test_unrelated_prefix_rejected(self):
        for sid in ("ERX12345", "DRR12345", "RANDOM01", "SRZ12345"):
            self.assertFalse(bool(self.screen.SAMPLE_PATTERN.match(sid)), sid)


if __name__ == "__main__":
    unittest.main()
