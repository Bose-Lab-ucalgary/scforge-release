#!/usr/bin/env python3
"""Tests for the Cell Ranger-named pass-through branch of
prepare_cellranger_dispatch.

GSA-Human FASTQs arrive already in Cell Ranger naming convention
(``{sample}_S1_L00N_R[12]_001.fastq.gz``). The pass-through symlinks every lane
unchanged (Cell Ranger merges L00N natively) and, when ``--assume-10x`` is
set (sample has a chemistry override), records
``is_10x_compatible=True`` so the strict-10x prep gate and the screen step
both pass.
"""
from __future__ import annotations

import importlib.util
import json
import sys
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


class CellRangerNameDetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = _load("prepare_cellranger_dispatch")

    def test_recognizes_cellranger_named_r1(self):
        self.assertTrue(self.d.is_cellranger_named("HRX659743_S1_L001_R1_001.fastq.gz"))

    def test_recognizes_cellranger_named_r2_and_index(self):
        self.assertTrue(self.d.is_cellranger_named("HRX659743_S1_L008_R2_001.fastq.gz"))
        self.assertTrue(self.d.is_cellranger_named("Sample_S2_L002_I1_001.fastq.gz"))

    def test_rejects_sra_underscore_naming(self):
        self.assertFalse(self.d.is_cellranger_named("SRR12345_1.fastq.gz"))
        self.assertFalse(self.d.is_cellranger_named("SRR12345_R1.fastq.gz"))

    def test_all_cellranger_named_requires_every_file(self):
        good = [
            "HRX1_S1_L001_R1_001.fastq.gz",
            "HRX1_S1_L001_R2_001.fastq.gz",
        ]
        mixed = good + ["HRX1_extra.fastq.gz"]
        self.assertTrue(self.d.all_cellranger_named(good))
        self.assertFalse(self.d.all_cellranger_named(mixed))
        self.assertFalse(self.d.all_cellranger_named([]))


    def test_whitelist_flags_forwarded_to_common(self):
        d = _load("prepare_cellranger_dispatch")
        common = d.build_common_flags(
            valid_r1_min=24, valid_r1_max=35, symlink=True, no_auto_correct=False,
            strict_10x=True, require_r2=True,
            barcode_whitelist_dir="/wl", rescue_min_match=0.4, rescue_sample_reads=1000)
        self.assertIn("--barcode-whitelist-dir", common)
        self.assertIn("/wl", common)
        self.assertIn("--strict-10x", common)

    def test_whitelist_flags_absent_when_dir_empty(self):
        d = _load("prepare_cellranger_dispatch")
        common = d.build_common_flags(
            valid_r1_min=24, valid_r1_max=35, symlink=True, no_auto_correct=False,
            strict_10x=True, require_r2=True)  # barcode_whitelist_dir defaults to ""
        self.assertNotIn("--barcode-whitelist-dir", common)
        self.assertNotIn("--rescue-min-match", common)
        # existing flags still present + correct order preserved
        self.assertEqual(common[:4], ["--valid-r1-min", "24", "--valid-r1-max", "35"])


class PassthroughTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = _load("prepare_cellranger_dispatch")

    def _make_lanes(self, root: Path, sample: str, n_lanes: int) -> list[str]:
        root.mkdir(parents=True, exist_ok=True)
        paths = []
        for lane in range(1, n_lanes + 1):
            for read in ("R1", "R2"):
                p = root / f"{sample}_S1_L{lane:03d}_{read}_001.fastq.gz"
                p.write_bytes(b"")  # symlink target only; contents irrelevant here
                paths.append(str(p))
        return paths

    def test_passthrough_symlinks_every_lane(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sample = "HRX659755"
            srcs = self._make_lanes(tmp / "src", sample, n_lanes=8)
            outdir = tmp / "out" / sample
            report = self.d.run_passthrough(
                srcs, sample=sample, outdir=str(outdir), assume_10x=True
            )
            # all 16 files present in outdir, names unchanged
            out_files = sorted(p.name for p in outdir.glob("*.fastq.gz"))
            self.assertEqual(len(out_files), 16)
            self.assertIn(f"{sample}_S1_L008_R1_001.fastq.gz", out_files)
            self.assertIn(f"{sample}_S1_L001_R2_001.fastq.gz", out_files)
            # they are symlinks, not copies
            self.assertTrue((outdir / f"{sample}_S1_L001_R1_001.fastq.gz").is_symlink())
            self.assertTrue(report["success"])

    def test_assume_10x_marks_compatible(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sample = "HRX659743"
            srcs = self._make_lanes(tmp / "src", sample, n_lanes=2)
            outdir = tmp / "out" / sample
            report = self.d.run_passthrough(
                srcs, sample=sample, outdir=str(outdir), assume_10x=True
            )
            self.assertTrue(report["validation"]["is_10x_compatible"])
            self.assertFalse(report["validation"]["is_bulk_rnaseq"])

    def test_report_written_to_outdir(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sample = "HRX659739"
            srcs = self._make_lanes(tmp / "src", sample, n_lanes=2)
            outdir = tmp / "out" / sample
            self.d.run_passthrough(
                srcs, sample=sample, outdir=str(outdir),
                assume_10x=True, report_name="preparation_report.json",
            )
            rpt = outdir / "preparation_report.json"
            self.assertTrue(rpt.exists())
            data = json.loads(rpt.read_text())
            self.assertTrue(data["success"])
            self.assertEqual(data["sample_id"], sample)


class FallbackVerdictTests(unittest.TestCase):
    """Without --assume-10x, the verdict aggregates ALL lanes, passing if the
    best lane shows 10x structure (not a single arbitrary lane)."""

    @classmethod
    def setUpClass(cls):
        cls.d = _load("prepare_cellranger_dispatch")
        # Preload so the dispatch's `from prepare_cellranger import ...`
        # resolves to this instance in sys.modules (and we can patch it).
        cls.pc = _load("prepare_cellranger")

    def _patch_classify(self, per_lane_verdicts):
        """Stub prepare_cellranger.classify_fastq_files keyed by lane token.

        classify is a genuine collaborator whose entropy behavior is covered
        by test_prepare_cellranger_entropy; here we test only the cross-lane
        aggregation, so we feed it controlled per-lane verdicts.
        """
        def fake(files, *_a, **_k):
            token = self.d._RE_CR_LANE.search(Path(files[0]).name).group(1)
            v = per_lane_verdicts[token]
            return {
                "validation_passed": v["pass"],
                "is_bulk_rnaseq": v["bulk"],
                "read_lengths": {"R1": 150.0, "R2": 150.0},
                "warnings": [],
            }

        self._orig = self.pc.classify_fastq_files
        self.pc.classify_fastq_files = fake
        self.addCleanup(
            lambda: setattr(self.pc, "classify_fastq_files", self._orig)
        )

    def test_any_clean_lane_passes(self):
        # L008 looks bulk, but L001 is clean 10x -> sample passes (not all()).
        self._patch_classify({
            "S1_L001": {"pass": True, "bulk": False},
            "S1_L008": {"pass": False, "bulk": True},
        })
        paths = [
            "HRX1_S1_L001_R1_001.fastq.gz", "HRX1_S1_L001_R2_001.fastq.gz",
            "HRX1_S1_L008_R1_001.fastq.gz", "HRX1_S1_L008_R2_001.fastq.gz",
        ]
        is_10x, is_bulk, *_ = self.d._passthrough_verdict(paths, False, 24, 35)
        self.assertTrue(is_10x)
        self.assertFalse(is_bulk)

    def test_all_lanes_bulk_fails(self):
        self._patch_classify({
            "S1_L001": {"pass": False, "bulk": True},
            "S1_L002": {"pass": False, "bulk": True},
        })
        paths = [
            "HRX1_S1_L001_R1_001.fastq.gz", "HRX1_S1_L001_R2_001.fastq.gz",
            "HRX1_S1_L002_R1_001.fastq.gz", "HRX1_S1_L002_R2_001.fastq.gz",
        ]
        is_10x, is_bulk, *_ = self.d._passthrough_verdict(paths, False, 24, 35)
        self.assertFalse(is_10x)
        self.assertTrue(is_bulk)


if __name__ == "__main__":
    unittest.main()
