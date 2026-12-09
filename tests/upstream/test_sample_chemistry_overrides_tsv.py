#!/usr/bin/env python3
"""Smoke tests for the sample-chemistry-overrides TSV read by workflows/upstream.nf.

upstream.nf parses the TSV in Groovy. This test exercises a Python re-implementation
of the same rules to catch regressions in the data file (malformed rows, blank
chemistry values, etc.) without requiring a Nextflow execution.
"""
from __future__ import annotations

import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
TSV = _REPO / "assets" / "sample_chemistry_overrides.tsv"
SAMPLES = _REPO / "assets" / "samples.tsv"

VALID_CHEMISTRIES = {
    "auto", "SC3Pv2", "SC3Pv3", "SC3Pv4", "SC5P-R2", "SC5P-R2-v3",
    "SC5PHT", "SC3Pv1", "SFRP", "skip",
}


def parse_overrides(path: Path) -> dict[str, dict]:
    """Mirror the Groovy parser in workflows/upstream.nf: skip comments, skip header, split TSV."""
    out: dict[str, dict] = {}
    header_seen = False
    for raw in path.read_text().splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split("\t")
        if not header_seen:
            header_seen = True
            if parts and parts[0] == "sample_id":
                continue
        if len(parts) >= 2 and parts[0] and parts[1]:
            out[parts[0]] = {"chemistry": parts[1]}
    return out


class ChemistryOverridesTsvTests(unittest.TestCase):
    def test_file_exists(self):
        self.assertTrue(TSV.is_file(), f"missing: {TSV}")

    def test_parses_at_least_one_override(self):
        overrides = parse_overrides(TSV)
        self.assertGreater(len(overrides), 0)

    def test_all_chemistry_values_are_recognized(self):
        overrides = parse_overrides(TSV)
        for sid, row in overrides.items():
            self.assertIn(row["chemistry"], VALID_CHEMISTRIES,
                          f"{sid} has unrecognized chemistry: {row['chemistry']!r}")

    def test_the_table_has_the_two_columns_the_workflow_reads(self):
        lines = [l for l in TSV.read_text().splitlines() if l.strip() and not l.startswith("#")]
        self.assertEqual(lines[0].split("\t"), ["sample_id", "chemistry"])
        for l in lines[1:]:
            self.assertEqual(len(l.split("\t")), 2, l)

    def test_listed_samples_are_covered(self):
        overrides = parse_overrides(TSV)
        for sid in ("SRX13128904", "SRX13128905", "SRX13128906",
                    "SRX11485429", "SRX19910565"):
            self.assertIn(sid, overrides, f"missing: {sid}")

    def test_gse188737_cluster_is_sc5p_r2(self):
        overrides = parse_overrides(TSV)
        for sid in ("SRX13128904", "SRX13128905", "SRX13128906"):
            self.assertEqual(overrides[sid]["chemistry"], "SC5P-R2")

    def test_feature_and_vdj_libraries_are_skip(self):
        overrides = parse_overrides(TSV)
        self.assertEqual(overrides["SRX11485429"]["chemistry"], "skip")
        self.assertEqual(overrides["SRX19910565"]["chemistry"], "skip")


    def test_cohort_table_agrees_with_overrides_file(self):
        """samples.tsv repeats the override of every cohort sample that has one (no contradictions)."""
        overrides = parse_overrides(TSV)
        rows = [dict(zip(SAMPLES.read_text().splitlines()[0].split("\t"), l.split("\t")))
                for l in SAMPLES.read_text().splitlines()[1:]]
        listed = {r["sample_id"]: r["chemistry_override"] for r in rows if r["chemistry_override"]}
        self.assertEqual(listed, {s: overrides[s]["chemistry"] for s in listed})
        # every override of a cohort sample is recorded in the table
        cohort = {r["sample_id"] for r in rows}
        self.assertEqual({s for s in overrides if s in cohort}, set(listed))


if __name__ == "__main__":
    unittest.main()
