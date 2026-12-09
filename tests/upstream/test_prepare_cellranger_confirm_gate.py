#!/usr/bin/env python3
"""
Confirmation-gate tests: the whitelist also vets samples the entropy
heuristic PASSED, not only those it rejected.

A bulk paired-end sample whose R1 happens to carry a low-complexity stretch after
pos 28 (e.g. a genomic poly-A run) passes the Case-3 entropy discriminator
(`long_r1_10x = True` / `validation_passed = True`); the whitelist rescue itself
runs ONLY on the failure path.

With whitelist confirmation enabled, a sample that the heuristic accepted as
long-R1 10x but whose first-16bp match NO barcode whitelist is REJECTED
(with an error, never silently). A genuine long-R1 10x — real barcodes in the
first 16bp — still passes.

Run with:  python3 -m pytest tests/upstream/test_prepare_cellranger_confirm_gate.py -v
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


def _load(m):
    spec = importlib.util.spec_from_file_location(m, _REPO / "bin" / f"{m}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[m] = mod
    spec.loader.exec_module(mod)
    return mod


BARCODES = ["AAACCTGAGAAACCAT", "AAACCTGAGAAACCGC", "AAACCTGAGAAACGGA"]


def _fq(p, reads):
    with gzip.open(p, "wt") as fh:
        for i, s in enumerate(reads):
            fh.write(f"@r{i}\n{s}\n+\n{'I'*len(s)}\n")


def _rand(n, seed):
    rg = random.Random(seed)
    return "".join(rg.choice("ACGT") for _ in range(n))


class ConfirmGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pc = _load("prepare_cellranger")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.wl = d / "wl"
        self.wl.mkdir()
        (self.wl / "737K-august-2016.txt").write_text("\n".join(BARCODES) + "\n")
        self.out = d / "out"
        self.out.mkdir()
        self.d = d

    def tearDown(self):
        self.tmp.cleanup()

    def test_bulk_that_fools_entropy_is_rejected_by_whitelist(self):
        """R1 = random 16bp (NOT a real barcode) + random UMI + poly-A tail.
        The poly-A window gives a low min-window-entropy → entropy heuristic
        accepts as long-R1 10x. But first-16bp match no whitelist → reject."""
        r1 = self.d / "SRR_1.fastq.gz"
        _fq(r1, [_rand(16, i) + _rand(12, 9000 + i) + "A" * 123 for i in range(200)])
        r2 = self.d / "SRR_2.fastq.gz"
        _fq(r2, [_rand(151, 1000 + i) for i in range(200)])

        # confirm the entropy heuristic alone WOULD accept this (the
        # false-positive the gate catches)
        cls = self.pc.classify_fastq_files([str(r1), str(r2)])
        self.assertTrue(cls.get("long_r1_10x", False),
                        "fixture must trip the entropy long-R1 path to be a valid test")

        rpt = self.pc.prepare_for_cellranger(
            fastq_paths=[str(r1), str(r2)], sample_id="S", output_dir=str(self.out),
            copy_files=False, strict_10x=True, require_r2=True,
            whitelist_dir=str(self.wl), rescue_min_match=0.4)
        self.assertFalse(rpt["validation"]["is_10x_compatible"],
                         "bulk with no real barcode must NOT pass the confirmation gate")
        self.assertTrue(rpt["errors"], "rejection must carry an error, never silent")

    def test_genuine_long_r1_10x_still_passes_confirmation(self):
        """Real barcodes in first 16bp + poly-T tail → must still pass."""
        r1 = self.d / "SRR_1.fastq.gz"
        _fq(r1, [BARCODES[i % 3] + _rand(12, 5000 + i) + "T" * 123 for i in range(200)])
        r2 = self.d / "SRR_2.fastq.gz"
        _fq(r2, [_rand(151, 1000 + i) for i in range(200)])

        rpt = self.pc.prepare_for_cellranger(
            fastq_paths=[str(r1), str(r2)], sample_id="S", output_dir=str(self.out),
            copy_files=False, strict_10x=True, require_r2=True,
            whitelist_dir=str(self.wl), rescue_min_match=0.4)
        self.assertTrue(rpt["validation"]["is_10x_compatible"],
                        "genuine long-R1 10x with real barcodes must pass")


if __name__ == "__main__":
    unittest.main(verbosity=2)
