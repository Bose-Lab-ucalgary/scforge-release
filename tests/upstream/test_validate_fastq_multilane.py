#!/usr/bin/env python3
"""Guard test: VALIDATE_PREPARED_FASTQS now receives multi-lane prepared dirs.

The dispatch pass-through symlinks every lane (e.g. 8 lanes = 16 files) into
the prepared dir, where validate_fastq.py runs over all of them. This test
locks in that a well-formed multi-lane dir passes (the paired-end check must
not reject valid data when there is more than one R1/R2).
"""
from __future__ import annotations

import gzip
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def _load(modname: str):
    spec = importlib.util.spec_from_file_location(
        modname, _REPO / "bin" / f"{modname}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_fastq(path: Path, n_reads: int) -> None:
    with gzip.open(path, "wt") as f:
        for i in range(n_reads):
            f.write(f"@read{i}\nACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIII\n")


class ValidateMultiLaneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = _load("validate_fastq")

    def test_multilane_prepared_dir_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            paths = []
            for lane in range(1, 4):  # 3 lanes x R1/R2
                for read in ("R1", "R2"):
                    p = d / f"HRX1_S1_L{lane:03d}_{read}_001.fastq.gz"
                    _write_fastq(p, n_reads=10)
                    paths.append(str(p))
            report = self.v.validate_fastq_files(sorted(paths), sample_id="HRX1")
            self.assertTrue(report["overall_valid"], report.get("errors"))


if __name__ == "__main__":
    unittest.main()
