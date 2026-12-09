#!/usr/bin/env python3
"""
Unit tests for the content-based 10x-vs-bulk discriminator in
prepare_cellranger.classify_fastq_files (Case 3: both reads long).

The discriminator uses the minimum 8bp-window Shannon entropy after pos 26
on R1/R2 to distinguish:
  - long-R1 10x v3: poly-T padding past pos 28 -> entropy ~0
  - long-R1 10x v2: fixed linker at pos 26-35 -> entropy ~0
  - true bulk paired-end: random cDNA -> entropy ~2.0

Run with:  python3 -m pytest tests/upstream/test_prepare_cellranger_entropy.py -v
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
    """Import a script from /bin/<modname>.py as a module."""
    spec = importlib.util.spec_from_file_location(
        modname, _REPO / "bin" / f"{modname}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_fastq(path: Path, reads: list[str]) -> None:
    """Write a gzipped FASTQ from a list of read sequences."""
    with gzip.open(path, "wt") as fh:
        for i, seq in enumerate(reads):
            fh.write(f"@read_{i}\n{seq}\n+\n{'I' * len(seq)}\n")


def _rand_seq(rng: random.Random, length: int) -> str:
    return "".join(rng.choice("ACGT") for _ in range(length))


def _synth_long_r1_v3(rng: random.Random, n_reads: int = 500) -> list[str]:
    """Long-R1 10x v3: 16bp random barcode + 12bp random UMI + 122bp poly-T."""
    out = []
    for _ in range(n_reads):
        bc = _rand_seq(rng, 16)
        umi = _rand_seq(rng, 12)
        polyT = "T" * 122
        out.append(bc + umi + polyT)
    return out


def _synth_long_r1_v2(rng: random.Random, n_reads: int = 500) -> list[str]:
    """Long-R1 10x v2: 16bp barcode + 10bp UMI + TCTTATAT linker + random tail.

    A fixed linker right after barcode+UMI, then less-structured tail content.
    The min-window-entropy check catches the linker.
    """
    out = []
    for _ in range(n_reads):
        bc = _rand_seq(rng, 16)
        umi = _rand_seq(rng, 10)
        linker = "TCTTATAT"  # 8bp fixed linker at pos 26-33
        tail = _rand_seq(rng, 151 - 16 - 10 - 8)
        out.append(bc + umi + linker + tail)
    return out


def _synth_bulk(rng: random.Random, length: int = 150, n_reads: int = 500) -> list[str]:
    """True bulk paired-end: random cDNA across all positions."""
    return [_rand_seq(rng, length) for _ in range(n_reads)]


class TestAnalyzeReadStructureEntropy(unittest.TestCase):
    """The min_window_entropy_after_28 metric distinguishes
    structural vs random read content."""

    @classmethod
    def setUpClass(cls):
        cls.pc = _load("prepare_cellranger")
        cls.rng = random.Random(42)

    def test_v3_long_r1_has_very_low_entropy(self):
        """poly-T padding -> entropy ~0 bits."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "v3_r1.fastq.gz"
            _write_fastq(p, _synth_long_r1_v3(self.rng))
            s = self.pc.analyze_read_structure(str(p), sample_size=500)
        self.assertIsNotNone(s["min_window_entropy_after_28"])
        self.assertLess(s["min_window_entropy_after_28"], 0.5)

    def test_v2_long_r1_with_linker_has_low_entropy(self):
        """Fixed TCTTATAT linker -> low entropy in the linker window."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "v2_r1.fastq.gz"
            _write_fastq(p, _synth_long_r1_v2(self.rng))
            s = self.pc.analyze_read_structure(str(p), sample_size=500)
        self.assertIsNotNone(s["min_window_entropy_after_28"])
        self.assertLess(s["min_window_entropy_after_28"], 1.0)

    def test_random_cdna_has_high_entropy(self):
        """Random cDNA -> ~2 bits at every position."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bulk.fastq.gz"
            _write_fastq(p, _synth_bulk(self.rng))
            s = self.pc.analyze_read_structure(str(p), sample_size=500)
        self.assertIsNotNone(s["min_window_entropy_after_28"])
        self.assertGreater(s["min_window_entropy_after_28"], 1.7)

    def test_short_read_returns_none_entropy(self):
        """Reads shorter than scan window -> entropy is None."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "short.fastq.gz"
            _write_fastq(p, [_rand_seq(self.rng, 20) for _ in range(50)])
            s = self.pc.analyze_read_structure(str(p), sample_size=50)
        self.assertIsNone(s["min_window_entropy_after_28"])


class TestClassifyCase3Discriminator(unittest.TestCase):
    """End-to-end behavior of classify_fastq_files for the (both long) case."""

    @classmethod
    def setUpClass(cls):
        cls.pc = _load("prepare_cellranger")
        cls.rng = random.Random(123)

    def _make_pair(self, td: Path, name: str, r1_reads, r2_reads):
        r1 = td / f"{name}_1.fastq.gz"
        r2 = td / f"{name}_2.fastq.gz"
        _write_fastq(r1, r1_reads)
        _write_fastq(r2, r2_reads)
        return str(r1), str(r2)

    def test_long_r1_v3_accepted_as_10x(self):
        with tempfile.TemporaryDirectory() as td:
            r1, r2 = self._make_pair(
                Path(td), "v3",
                _synth_long_r1_v3(self.rng),
                _synth_bulk(self.rng),  # R2 = cDNA, high entropy
            )
            res = self.pc.classify_fastq_files([r1, r2])
        self.assertTrue(res["validation_passed"])
        self.assertTrue(res.get("long_r1_10x", False))
        self.assertFalse(res.get("is_bulk_rnaseq", False))
        self.assertFalse(res.get("swapped_r1_r2", False))

    def test_long_r1_v2_with_linker_accepted_as_10x(self):
        with tempfile.TemporaryDirectory() as td:
            r1, r2 = self._make_pair(
                Path(td), "v2",
                _synth_long_r1_v2(self.rng),
                _synth_bulk(self.rng),
            )
            res = self.pc.classify_fastq_files([r1, r2])
        self.assertTrue(res["validation_passed"])
        self.assertTrue(res.get("long_r1_10x", False))
        self.assertFalse(res.get("is_bulk_rnaseq", False))

    def test_true_bulk_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            r1, r2 = self._make_pair(
                Path(td), "bulk",
                _synth_bulk(self.rng),
                _synth_bulk(self.rng),
            )
            res = self.pc.classify_fastq_files([r1, r2])
        self.assertFalse(res["validation_passed"])
        self.assertTrue(res.get("is_bulk_rnaseq", False))
        self.assertFalse(res.get("long_r1_10x", False))

    def test_flipped_upload_triggers_swap(self):
        """If the structural read landed in _2, classify should swap R1<->R2."""
        with tempfile.TemporaryDirectory() as td:
            # _1 holds cDNA (high entropy), _2 holds barcode+poly-T (low entropy)
            r1, r2 = self._make_pair(
                Path(td), "flipped",
                _synth_bulk(self.rng),         # cDNA, in _1 position
                _synth_long_r1_v3(self.rng),   # barcode+poly-T, in _2 position
            )
            res = self.pc.classify_fastq_files([r1, r2])
        self.assertTrue(res["validation_passed"])
        self.assertTrue(res.get("long_r1_10x", False))
        self.assertTrue(res.get("swapped_r1_r2", False))
        # After swap, R1 points to the file originally named _2
        self.assertTrue(res["R1"].endswith("_2.fastq.gz"))
        self.assertTrue(res["R2"].endswith("_1.fastq.gz"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
