#!/usr/bin/env python3
"""Tests for prepare_cellranger_dispatch.merge_reports.

The per-lane preparation_report_L001.json carries validation.is_10x_compatible
(set by the entropy discriminator in prepare_cellranger.classify_fastq_files for
long-R1 10x v3 samples). merge_reports keeps the validation block, so the aggregated
preparation_report.json carries the key and screen_cellranger_ready does not fall
through to the length gate.
"""
from __future__ import annotations

import importlib.util
import sys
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


class MergeReportsValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dispatch = _load("prepare_cellranger_dispatch")

    def _lane(self, *, is_10x: bool, is_bulk: bool, r1_len: float, r2_len: float,
              warnings: list[str] | None = None) -> dict:
        return {
            # arbitrary sentinel — must match SAMPLE_PATTERN ^SR[RXS]\d+.*$
            "sample_id": "SRX1234567",
            "success": True,
            "output_files": {"R1": {"destination": "x_R1.fastq.gz"}},
            "errors": [],
            "warnings": warnings or [],
            "validation": {
                "r1_length_bp": r1_len,
                "r2_length_bp": r2_len,
                "i1_length_bp": None,
                "is_10x_compatible": is_10x,
                "swapped_r1_r2": False,
                "is_bulk_rnaseq": is_bulk,
                "validation_warnings": warnings or [],
            },
        }

    def test_single_lane_long_r1_10x_propagates_validation(self):
        """Long-R1 v3 lane (R1=150bp, entropy verdict True) -> aggregated True."""
        lane = self._lane(is_10x=True, is_bulk=False, r1_len=150.0, r2_len=150.0,
                          warnings=["Long-R1 10x detected"])
        merged = self.dispatch.merge_reports([lane])
        self.assertIn("validation", merged)
        self.assertTrue(merged["validation"]["is_10x_compatible"])
        self.assertFalse(merged["validation"]["is_bulk_rnaseq"])
        self.assertEqual(merged["validation"]["r1_length_bp"], 150.0)

    def test_multi_lane_one_false_aggregates_false(self):
        """Mixed lanes -> conservative: any False makes the aggregate False."""
        lanes = [
            self._lane(is_10x=True, is_bulk=False, r1_len=150.0, r2_len=150.0),
            self._lane(is_10x=False, is_bulk=True, r1_len=150.0, r2_len=150.0),
        ]
        merged = self.dispatch.merge_reports(lanes)
        self.assertFalse(merged["validation"]["is_10x_compatible"])
        self.assertTrue(merged["validation"]["is_bulk_rnaseq"])

    def test_bulk_lane_marks_bulk(self):
        """Genuine bulk lane is preserved through the aggregate."""
        lane = self._lane(is_10x=False, is_bulk=True, r1_len=150.0, r2_len=150.0,
                          warnings=["Bulk RNA-seq detected (both reads long, random)"])
        merged = self.dispatch.merge_reports([lane])
        self.assertFalse(merged["validation"]["is_10x_compatible"])
        self.assertTrue(merged["validation"]["is_bulk_rnaseq"])

    def test_empty_reports_returns_safe_default(self):
        """Empty input -> safe default; no IndexError, no spurious validation."""
        merged = self.dispatch.merge_reports([])
        self.assertEqual(merged, {"success": True, "lanes": 0})


if __name__ == "__main__":
    unittest.main()
