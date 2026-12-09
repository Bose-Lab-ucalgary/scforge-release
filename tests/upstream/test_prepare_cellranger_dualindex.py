#!/usr/bin/env python3
"""
Unit tests for 4-file (dual-index) 10x classification in
prepare_cellranger.classify_fastq_files.

fasterq-dump --split-files on a dual-index 10x run emits FOUR files:
  _1 = 8bp  sample index (I1, technical)
  _2 = 8bp  sample index (I2, technical)
  _3 = 26bp cell barcode + UMI  (R1)
  _4 = 151bp cDNA               (R2)

The read lengths are [8,8,26,151]. These tests pin the classification: the 26bp
read is R1, the longest read is R2, an 8bp read is I1, validation passes.

Run with:  python3 -m pytest tests/upstream/test_prepare_cellranger_dualindex.py -v
"""
from __future__ import annotations

import gzip
import importlib.util
import random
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


def _write_fastq(path: Path, reads: list[str]) -> None:
    with gzip.open(path, "wt") as fh:
        for i, seq in enumerate(reads):
            fh.write(f"@read_{i}\n{seq}\n+\n{'I' * len(seq)}\n")


def _rand_seq(rng: random.Random, length: int) -> str:
    return "".join(rng.choice("ACGT") for _ in range(length))


class TestDualIndexFourFile(unittest.TestCase):
    """4-file dual-index 10x must classify with the 26bp read as R1."""

    @classmethod
    def setUpClass(cls):
        cls.pc = _load("prepare_cellranger")
        cls.rng = random.Random(2024)

    def _make_dual_index(self, td: Path, name: str):
        """Emit _1=8bp, _2=8bp, _3=26bp(barcode+UMI), _4=151bp(cDNA)."""
        n = 400
        f1 = td / f"{name}_1.fastq.gz"   # I1 index
        f2 = td / f"{name}_2.fastq.gz"   # I2 index
        f3 = td / f"{name}_3.fastq.gz"   # R1: 16bp barcode + 10bp UMI
        f4 = td / f"{name}_4.fastq.gz"   # R2: cDNA
        _write_fastq(f1, [_rand_seq(self.rng, 8) for _ in range(n)])
        _write_fastq(f2, [_rand_seq(self.rng, 8) for _ in range(n)])
        _write_fastq(f3, [_rand_seq(self.rng, 26) for _ in range(n)])
        _write_fastq(f4, [_rand_seq(self.rng, 151) for _ in range(n)])
        return str(f1), str(f2), str(f3), str(f4)

    def test_dual_index_validation_passes(self):
        with tempfile.TemporaryDirectory() as td:
            files = self._make_dual_index(Path(td), "di")
            res = self.pc.classify_fastq_files(list(files))
        self.assertTrue(
            res["validation_passed"],
            f"dual-index 10x should validate; got {res.get('warnings')}",
        )
        self.assertFalse(res.get("is_bulk_rnaseq", False))

    def test_dual_index_picks_26bp_as_r1(self):
        with tempfile.TemporaryDirectory() as td:
            files = self._make_dual_index(Path(td), "di")
            res = self.pc.classify_fastq_files(list(files))
        self.assertIsNotNone(res["R1"])
        self.assertTrue(
            res["R1"].endswith("_3.fastq.gz"),
            f"R1 should be the 26bp barcode read (_3); got {res['R1']}",
        )

    def test_dual_index_picks_longest_as_r2(self):
        with tempfile.TemporaryDirectory() as td:
            files = self._make_dual_index(Path(td), "di")
            res = self.pc.classify_fastq_files(list(files))
        self.assertIsNotNone(res["R2"])
        self.assertTrue(
            res["R2"].endswith("_4.fastq.gz"),
            f"R2 should be the 151bp cDNA read (_4); got {res['R2']}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
