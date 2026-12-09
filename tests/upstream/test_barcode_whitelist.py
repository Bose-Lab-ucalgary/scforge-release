from __future__ import annotations
import gzip
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]

def _load(modname: str):
    spec = importlib.util.spec_from_file_location(modname, _REPO / "bin" / f"{modname}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod

BARCODES = ["AAACCTGAGAAACCAT", "AAACCTGAGAAACCGC", "AAACCTGAGAAACGGA"]

def _fastq(path: Path, reads: list[str]):
    with gzip.open(path, "wt") as fh:
        for i, seq in enumerate(reads):
            fh.write(f"@r{i}\n{seq}\n+\n{'I'*len(seq)}\n")

class WhitelistMembershipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.m = _load("barcode_whitelist")

    def test_load_plain_and_gz(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "wl.txt"
            p.write_text("\n".join(BARCODES) + "\n")
            self.assertEqual(self.m.load_whitelist(str(p)), set(BARCODES))
            pg = Path(d) / "wl.txt.gz"
            with gzip.open(pg, "wt") as fh:
                fh.write("\n".join(BARCODES) + "\n")
            self.assertEqual(self.m.load_whitelist(str(pg)), set(BARCODES))

    def test_match_fraction_barcode_read_high(self):
        wl = set(BARCODES)
        with tempfile.TemporaryDirectory() as d:
            # barcode read: first 16bp is a real barcode + read-through padding
            p = Path(d) / "R1.fastq.gz"
            _fastq(p, [b + "T"*135 for b in BARCODES * 50])
            self.assertGreater(self.m.match_fraction(str(p), wl, n_reads=100), 0.9)

    def test_match_fraction_random_low(self):
        wl = set(BARCODES)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cdna.fastq.gz"
            _fastq(p, ["ACGTACGTACGTACGT" + "A"*135] * 100)  # not in whitelist
            self.assertLess(self.m.match_fraction(str(p), wl, n_reads=100), 0.02)

    def test_iter_first16_respects_n_reads(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.fastq.gz"
            _fastq(p, ["AAACCTGAGAAACCAT" + "T"*135] * 50)
            self.assertEqual(len(list(self.m.iter_first16(str(p), 7))), 7)

    def test_match_fraction_skips_short_reads(self):
        wl = set(BARCODES)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "short.fastq.gz"
            _fastq(p, ["ACGTACGT"] * 50)  # 8bp reads, all < 16bp → skipped
            self.assertEqual(self.m.match_fraction(str(p), wl, n_reads=50), 0.0)

    def test_match_fraction_excludes_n_barcodes_from_denominator(self):
        # A real-10x R1 whose barcode reads sometimes carry an N in the first 16bp
        # (a sequencing-cycle artifact) must NOT have those N reads counted against
        # the match fraction — an N barcode can never be in the whitelist, so
        # counting it in the denominator artificially deflates the score.
        wl = set(BARCODES)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "R1.fastq.gz"
            good = [b + "T" * 135 for b in (BARCODES * 20)]            # 60 clean barcode reads
            ncorrupt = ["N" + b[1:] + "T" * 135 for b in (BARCODES * 80)]  # 240 N-at-pos0 reads
            _fastq(p, good + ncorrupt)
            # 60 valid (all whitelist) / 240 N (skipped) → fraction over valid ≈ 1.0
            # (counting the 240 N reads would give 60/300 = 0.20).
            self.assertGreater(self.m.match_fraction(str(p), wl, n_reads=200), 0.9)

    def test_match_fraction_scans_past_leading_low_quality_block(self):
        # A leading block of R1 reads with an N at position 2 (a bad starting tile):
        # a fixed first-N-reads sample would land entirely in that block and report
        # 0.000. match_fraction scans past a leading bad block to reach valid barcodes.
        wl = set(BARCODES)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "R1.fastq.gz"
            lead_bad = ["TN" + b[2:] + "T" * 135 for b in (BARCODES * 400)]  # 1200 N reads
            good = [b + "T" * 135 for b in (BARCODES * 100)]                  # 300 clean barcodes
            _fastq(p, lead_bad + good)
            # n_reads is the target count of VALID barcodes to evaluate; the scanner
            # must look past the 1200-read leading block to collect them.
            self.assertGreater(self.m.match_fraction(str(p), wl, n_reads=200), 0.9)

class RescueClassificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.m = _load("barcode_whitelist")

    def _mk(self, d, name, reads):
        p = Path(d) / name; _fastq(p, reads); return str(p)

    def test_long_r1_2file(self):
        wl = {"v2": set(BARCODES)}
        with tempfile.TemporaryDirectory() as d:
            r1 = self._mk(d, "SRR_1.fastq.gz", [b + "T"*135 for b in BARCODES*40])  # 151bp, barcode
            r2 = self._mk(d, "SRR_2.fastq.gz", ["ACGT"*37 + "ACG"] * 120)            # 151bp, cDNA
            res = self.m.rescue_classification([r1, r2], wl, min_match=0.4,
                                               read_len_fn=lambda p: 151.0)
            self.assertEqual(res["R1"], r1); self.assertEqual(res["R2"], r2)
            self.assertIsNone(res["I1"])
            self.assertEqual(res["barcode_generation"], "v2")

    def test_3file_8_150_150(self):
        wl = {"v2": set(BARCODES)}
        with tempfile.TemporaryDirectory() as d:
            i1 = self._mk(d, "SRR_1.fastq.gz", ["ACGTACGT"] * 120)                   # 8bp index
            bc = self._mk(d, "SRR_2.fastq.gz", [b + "T"*134 for b in BARCODES*40])   # 150bp, barcode
            cd = self._mk(d, "SRR_3.fastq.gz", ["ACGT"*37 + "AC"] * 120)             # 150bp, cDNA
            lens = {i1: 8.0, bc: 150.0, cd: 150.0}
            res = self.m.rescue_classification([i1, bc, cd], wl, min_match=0.4,
                                               read_len_fn=lambda p: lens[p])
            self.assertEqual(res["R1"], bc); self.assertEqual(res["I1"], i1)
            self.assertEqual(res["R2"], cd)

    def test_bulk_no_match_returns_none(self):
        wl = {"v2": set(BARCODES)}
        with tempfile.TemporaryDirectory() as d:
            a = self._mk(d, "SRR_1.fastq.gz", ["ACGTACGTACGTACGT" + "A"*135] * 120)
            b = self._mk(d, "SRR_2.fastq.gz", ["TGCATGCATGCATGCA" + "A"*135] * 120)
            self.assertIsNone(self.m.rescue_classification([a, b], wl, min_match=0.4,
                                                           read_len_fn=lambda p: 151.0))

    def test_multifile_requires_read_len_fn(self):
        wl = {"v2": set(BARCODES)}
        with tempfile.TemporaryDirectory() as d:
            a = self._mk(d, "SRR_1.fastq.gz", [b + "T"*135 for b in BARCODES*40])
            b = self._mk(d, "SRR_2.fastq.gz", ["ACGT"*37 + "ACG"] * 120)
            with self.assertRaises(ValueError):
                self.m.rescue_classification([a, b], wl, min_match=0.4)

    def test_default_threshold_in_validated_gap(self):
        # Default min_match (0.15) must rescue a real-10x-like file (~0.20 of reads
        # are whitelist barcodes) and reject a near-noise file (~0.05). Guards the
        # empirically-calibrated 0.15 default against silent regression.
        import random
        wl = {"v2": set(BARCODES)}
        def mix(frac, n, seed):
            rg = random.Random(seed)
            out = []
            for i in range(n):
                if rg.random() < frac:
                    out.append(rg.choice(BARCODES) + "T" * 135)          # real barcode read
                else:
                    out.append("".join(rg.choice("ACGT") for _ in range(151)))  # noise
            return out
        with tempfile.TemporaryDirectory() as d:
            hi_r1 = self._mk(d, "hi_1.fastq.gz", mix(0.20, 400, 1))   # ~0.20 match
            hi_r2 = self._mk(d, "hi_2.fastq.gz", ["ACGT"*37 + "ACG"] * 400)
            res = self.m.rescue_classification([hi_r1, hi_r2], wl, read_len_fn=lambda p: 151.0)
            self.assertIsNotNone(res)            # ~0.20 >= default 0.15 -> rescued
            self.assertEqual(res["R1"], hi_r1)
        with tempfile.TemporaryDirectory() as d:
            lo_r1 = self._mk(d, "lo_1.fastq.gz", mix(0.05, 400, 2))   # ~0.05 match
            lo_r2 = self._mk(d, "lo_2.fastq.gz", ["ACGT"*37 + "ACG"] * 400)
            self.assertIsNone(self.m.rescue_classification([lo_r1, lo_r2], wl,
                                                           read_len_fn=lambda p: 151.0))  # < 0.15


class RequireWhitelistsTests(unittest.TestCase):
    """Rescue requested but no whitelist on disk must be an error, not a silent no-op."""

    @classmethod
    def setUpClass(cls): cls.m = _load("barcode_whitelist")

    def test_empty_or_missing_dir_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(self.m.WhitelistDirError) as cm:
                self.m.require_whitelists(d)
            self.assertIn(d, str(cm.exception))
            with self.assertRaises(self.m.WhitelistDirError):
                self.m.require_whitelists(str(Path(d) / "does-not-exist"))
            with self.assertRaises(self.m.WhitelistDirError):
                self.m.require_whitelists("/lib/python/cellranger/barcodes")

    def test_any_whitelist_file_is_enough(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / self.m.WHITELIST_FILES["v2"]).write_text("AAACCTGAGAAACCAT\n")
            self.assertEqual(self.m.require_whitelists(d), [self.m.WHITELIST_FILES["v2"]])

    def test_exit_code_is_distinct(self):
        self.assertEqual(self.m.EXIT_WHITELIST_MISSING, 78)


if __name__ == "__main__":
    unittest.main()
