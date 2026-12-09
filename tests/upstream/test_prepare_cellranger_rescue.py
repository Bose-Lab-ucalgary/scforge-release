# Whitelist rescue of prepare_cellranger.py.
from __future__ import annotations
import gzip, importlib.util, random, sys, tempfile, unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
def _load(m):
    spec = importlib.util.spec_from_file_location(m, _REPO / "bin" / f"{m}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[m] = mod
    spec.loader.exec_module(mod); return mod

BARCODES = ["AAACCTGAGAAACCAT", "AAACCTGAGAAACCGC", "AAACCTGAGAAACGGA"]
def _fq(p, reads):
    with gzip.open(p, "wt") as fh:
        for i, s in enumerate(reads): fh.write(f"@r{i}\n{s}\n+\n{'I'*len(s)}\n")
def _rand(n, seed):
    # Per-READ random tail → high per-POSITION entropy across reads. This forces
    # prepare_cellranger's long-R1 logic to VETO (treat as bulk) — the failure path
    # the rescue overrides. A constant tail ("T"*n) yields zero per-position entropy
    # and is passed as "structural long-R1 10x" WITHOUT the rescue, so the
    # synthetic reads MUST vary per read.
    rg = random.Random(seed)
    return "".join(rg.choice("ACGT") for _ in range(n))

class RescueIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.pc = _load("prepare_cellranger")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); d = Path(self.tmp.name)
        self.wl = d / "wl"; self.wl.mkdir()
        (self.wl / "737K-august-2016.txt").write_text("\n".join(BARCODES) + "\n")
        self.out = d / "out"; self.out.mkdir()
        self.d = d
    def tearDown(self): self.tmp.cleanup()

    def test_long_r1_rescued_under_strict(self):
        r1 = self.d / "SRR_1.fastq.gz"
        _fq(r1, [BARCODES[i % 3] + _rand(135, i) for i in range(150)])
        r2 = self.d / "SRR_2.fastq.gz"
        _fq(r2, [_rand(151, 1000 + i) for i in range(150)])
        rpt = self.pc.prepare_for_cellranger(
            fastq_paths=[str(r1), str(r2)], sample_id="S", output_dir=str(self.out),
            copy_files=False, strict_10x=True, require_r2=True,
            whitelist_dir=str(self.wl), rescue_min_match=0.4)
        self.assertTrue(rpt["success"])
        self.assertTrue(rpt["validation"]["is_10x_compatible"])
        self.assertTrue(any("Whitelist rescue" in w for w in rpt["warnings"]))

    def test_genuine_bulk_still_rejected(self):
        r1 = self.d / "SRR_1.fastq.gz"; _fq(r1, [_rand(151, i) for i in range(150)])
        r2 = self.d / "SRR_2.fastq.gz"; _fq(r2, [_rand(151, 1000 + i) for i in range(150)])
        rpt = self.pc.prepare_for_cellranger(
            fastq_paths=[str(r1), str(r2)], sample_id="S", output_dir=str(self.out),
            copy_files=False, strict_10x=True, require_r2=True,
            whitelist_dir=str(self.wl), rescue_min_match=0.4)
        self.assertFalse(rpt["success"])
        self.assertTrue(rpt["errors"])  # rejection must carry an error, not silent

if __name__ == "__main__":
    unittest.main()
