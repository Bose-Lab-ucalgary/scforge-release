#!/usr/bin/env python3
"""Unit tests for bin/merge_cohorts.py (merge cohort cellranger/ directories, run manifest)."""
from __future__ import annotations

import csv
import importlib.util
import os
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


class ResolveSourcesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.br = _load("merge_cohorts")

    def _cohort(self, root: Path, cohort: str, sids: list[str]) -> Path:
        """Create <root>/results/<cohort>/results/cellranger/<sid>/ real dirs."""
        cr = root / "results" / cohort / "results" / "cellranger"
        for sid in sids:
            (cr / sid).mkdir(parents=True)
            (cr / sid / "marker.txt").write_text(f"{cohort}:{sid}")
        return cr

    def test_collects_all_samples_across_sources(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            a = self._cohort(tdp, "cohort_a", ["SRX1", "SRX2"])
            b = self._cohort(tdp, "cohort_b", ["HRX1"])
            resolved = self.br.resolve_sources([a, b])
            self.assertEqual(set(resolved), {"SRX1", "SRX2", "HRX1"})

    def test_first_source_wins_on_duplicate(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            a = self._cohort(tdp, "cohort_b", ["HRX1"])   # priority
            b = self._cohort(tdp, "cohort_c", ["HRX1"])    # lower priority
            resolved = self.br.resolve_sources([a, b])
            # The winning target must be the cohort_b real dir.
            self.assertEqual(
                (resolved["HRX1"] / "marker.txt").read_text(), "cohort_b:HRX1"
            )

    def test_resolves_through_symlink_to_realpath(self):
        """A source containing a symlink must
        resolve to the real underlying dir, not the intermediate symlink."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            rerun = self._cohort(tdp, "cohort_a_rerun", ["SRX9"])
            canonical = tdp / "results" / "cohort_a" / "results" / "cellranger"
            canonical.mkdir(parents=True)
            # canonical holds a symlink to the rerun real dir
            (canonical / "SRX9").symlink_to(rerun / "SRX9", target_is_directory=True)
            resolved = self.br.resolve_sources([canonical])
            self.assertEqual(resolved["SRX9"], (rerun / "SRX9").resolve())
            self.assertFalse(resolved["SRX9"].is_symlink())


class LinkReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.br = _load("merge_cohorts")

    def test_creates_relative_symlinks_resolving_to_target(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            real = tdp / "src" / "SRX1"
            real.mkdir(parents=True)
            (real / "marker.txt").write_text("hello")
            dest = tdp / "release" / "cellranger"
            linked, skipped = self.br.link_release(
                dest, {"SRX1": real.resolve()}, dry_run=False
            )
            self.assertEqual((linked, skipped), (1, 0))
            self.assertTrue((dest / "SRX1").is_symlink())
            # relative, not absolute
            self.assertFalse(os.path.isabs(os.readlink(dest / "SRX1")))
            self.assertEqual((dest / "SRX1" / "marker.txt").read_text(), "hello")

    def test_idempotent_skip_existing(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            real = tdp / "src" / "SRX1"
            real.mkdir(parents=True)
            dest = tdp / "release" / "cellranger"
            self.br.link_release(dest, {"SRX1": real.resolve()}, dry_run=False)
            linked, skipped = self.br.link_release(
                dest, {"SRX1": real.resolve()}, dry_run=False
            )
            self.assertEqual((linked, skipped), (0, 1))

    def test_dry_run_creates_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            real = tdp / "src" / "SRX1"
            real.mkdir(parents=True)
            dest = tdp / "release" / "cellranger"
            linked, skipped = self.br.link_release(
                dest, {"SRX1": real.resolve()}, dry_run=True
            )
            self.assertEqual(linked, 1)
            self.assertFalse((dest / "SRX1").exists())


class CohortAndManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.br = _load("merge_cohorts")

    def test_derive_cohort_from_results_path(self):
        p = Path("/data/x/results/cohort_a_rerun_length/results/cellranger/SRX9")
        self.assertEqual(self.br.derive_cohort(p), "cohort_a_rerun_length")

    def test_derive_cohort_external_when_no_results(self):
        self.assertEqual(self.br.derive_cohort(Path("/tmp/foo/SRX9")), "external")

    def test_manifest_has_provenance_columns(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            real = tdp / "results" / "cohort_b" / "results" / "cellranger" / "HRX1"
            real.mkdir(parents=True)
            out = tdp / "manifest.tsv"
            self.br.write_manifest(out, {"HRX1": real.resolve()}, dry_run=False)
            rows = list(csv.DictReader(out.open(), delimiter="\t"))
            self.assertEqual(rows[0]["sample_id"], "HRX1")
            self.assertEqual(rows[0]["origin"], "cohort_b")
            self.assertEqual(rows[0]["path"], str(real.resolve()))


    def test_manifest_uses_explicit_origin_label_over_path(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            real = tdp / "results" / "cohort_b" / "results" / "cellranger" / "HRX1"
            real.mkdir(parents=True)
            out = tdp / "manifest.tsv"
            self.br.write_manifest(out, {"HRX1": real.resolve()}, dry_run=False, origins={"HRX1": "run_a"})
            rows = list(csv.DictReader(out.open(), delimiter="\t"))
            self.assertEqual(rows[0]["origin"], "run_a")


class RunManifestAndCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.br = _load("merge_cohorts")

    def test_run_manifest_paths_are_relative_to_outdir(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "manifest.tsv"
            n = self.br.write_run_manifest(out, ["SRX2", "SRX1", "SRX1", ""], origin="upstream")
            self.assertEqual(n, 2)
            lines = out.read_text().splitlines()
            self.assertEqual(lines, [
                "sample_id\torigin\tpath",
                "SRX1\tupstream\tcellranger/SRX1",
                "SRX2\tupstream\tcellranger/SRX2",
            ])

    def test_run_manifest_of_no_samples_is_header_only(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "manifest.tsv"
            self.assertEqual(self.br.write_run_manifest(out, [], origin="upstream"), 0)
            self.assertEqual(out.read_text(), "sample_id\torigin\tpath\n")

    def test_merge_cli_first_labelled_source_wins_and_labels_origin(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            a = tdp / "a" / "cellranger"
            b = tdp / "b" / "cellranger"
            for root, sids in ((a, ["SRX1"]), (b, ["SRX1", "SRX2"])):
                for sid in sids:
                    (root / sid).mkdir(parents=True)
                    (root / sid / "marker.txt").write_text(f"{root.parent.name}:{sid}")
            rel = tdp / "release"
            rc = self.br.main(["merge", "--release-dir", str(rel), "--source", f"run_a={a}", "--source", f"run_b={b}"])
            self.assertEqual(rc, 0)
            self.assertEqual((rel / "cellranger" / "SRX1" / "marker.txt").read_text(), "a:SRX1")
            self.assertEqual((rel / "cellranger" / "SRX2" / "marker.txt").read_text(), "b:SRX2")
            rows = {r["sample_id"]: r for r in csv.DictReader((rel / "manifest.tsv").open(), delimiter="\t")}
            self.assertEqual((rows["SRX1"]["origin"], rows["SRX2"]["origin"]), ("run_a", "run_b"))


if __name__ == "__main__":
    unittest.main()
