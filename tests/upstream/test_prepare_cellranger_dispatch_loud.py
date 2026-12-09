#!/usr/bin/env python3
"""
"Loud drops" tests for prepare_cellranger_dispatch.main().

When the per-lane prepare vetoes a sample (e.g. bulk RNA-seq), dispatch.main()
ALWAYS writes the merged preparation_report.json (carrying the rejection reason)
to --outdir/--report, and then exits non-zero, so the drop reason is never lost.

Run with:  python3 -m pytest tests/upstream/test_prepare_cellranger_dispatch_loud.py -v
"""
from __future__ import annotations

import gzip
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_DISPATCH = _REPO / "bin" / "prepare_cellranger_dispatch.py"


def _fq(p: Path, reads: list[str]) -> None:
    with gzip.open(p, "wt") as fh:
        for i, s in enumerate(reads):
            fh.write(f"@r{i}\n{s}\n+\n{'I'*len(s)}\n")


def _rand(n: int, seed: int) -> str:
    rg = random.Random(seed)
    return "".join(rg.choice("ACGT") for _ in range(n))


class DispatchLoudDropTests(unittest.TestCase):
    def test_vetoed_sample_writes_report_with_reason(self):
        """A bulk sample (2x150 random) must still produce a preparation_report.json
        recording the rejection — not exit silently with no report."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # genuine bulk: both reads long + random -> vetoed by prepare
            r1 = d / "SRR9999999_1.fastq.gz"
            r2 = d / "SRR9999999_2.fastq.gz"
            _fq(r1, [_rand(150, i) for i in range(200)])
            _fq(r2, [_rand(150, 5000 + i) for i in range(200)])
            outdir = d / "out"

            proc = subprocess.run(
                [sys.executable, str(_DISPATCH), str(r1), str(r2),
                 "--sample", "SRX9999999", "--outdir", str(outdir),
                 "--report", "preparation_report.json",
                 "--valid-r1-min", "24", "--valid-r1-max", "35",
                 "--strict-10x", "--require-r2"],
                capture_output=True, text=True)

            # It SHOULD still signal failure (non-zero) ...
            self.assertNotEqual(proc.returncode, 0,
                                "bulk sample must still be reported as a failure")
            # ... but the reason must be PRESERVED in the merged report.
            report_path = outdir / "preparation_report.json"
            self.assertTrue(report_path.exists(),
                            f"merged report must be written even on veto; stderr={proc.stderr[-500:]}")
            report = json.loads(report_path.read_text())
            self.assertFalse(report.get("success", True))
            blob = json.dumps(report).lower()
            self.assertTrue(
                "bulk" in blob or "not 10x" in blob or report.get("errors"),
                f"report must carry a human-readable drop reason; got {report}")



class WhitelistDirRequiredTests(unittest.TestCase):
    """--barcode-whitelist-dir without any whitelist in it must stop the sample loudly (exit 78)."""

    def _run(self, wl_dir: Path, outdir: Path, r1: Path, r2: Path):
        return subprocess.run(
            [sys.executable, str(_DISPATCH), str(r1), str(r2), "--sample", "SRX9999998",
             "--outdir", str(outdir), "--report", "preparation_report.json",
             "--barcode-whitelist-dir", str(wl_dir)],
            capture_output=True, text=True)

    def test_empty_whitelist_dir_exits_78_with_message(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            r1, r2 = d / "SRR9999998_1.fastq.gz", d / "SRR9999998_2.fastq.gz"
            _fq(r1, [_rand(28, i) for i in range(20)])
            _fq(r2, [_rand(90, 90 + i) for i in range(20)])
            (d / "wl").mkdir()
            proc = self._run(d / "wl", d / "out", r1, r2)
            self.assertEqual(proc.returncode, 78, proc.stderr)
            self.assertIn("barcode whitelist", proc.stderr.lower())
            self.assertIn(str(d / "wl"), proc.stderr)

    def test_cellranger_named_inputs_are_checked_too(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            r1, r2 = d / "SRX9999998_S1_L001_R1_001.fastq.gz", d / "SRX9999998_S1_L001_R2_001.fastq.gz"
            _fq(r1, [_rand(28, i) for i in range(20)])
            _fq(r2, [_rand(90, 90 + i) for i in range(20)])
            (d / "wl").mkdir()
            proc = self._run(d / "wl", d / "out", r1, r2)
            self.assertEqual(proc.returncode, 78, proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
