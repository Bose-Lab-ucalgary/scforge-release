#!/usr/bin/env python3
"""
Unit tests for the study-resolution + aggregation logic of the upstream workflow.

Covers:
  1. resolve_study.classify        -- inclusive single-cell filter decision tree
  2. resolve_study (TSV output)    -- via mocked resolve_study()
  3. aggregate_study_manifest      -- dedupe across studies, fail-on-empty

Run with:  python3 -m pytest tests/upstream/test_resolve_study.py -v
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "bin"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "bin" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


INCLUDE = {"RNA-Seq", "OTHER", "ncRNA-Seq", "miRNA-Seq", "EST", "Targeted-Capture"}
EXCLUDE = {"WGS", "WXS", "AMPLICON", "ChIP-Seq", "ATAC-Seq", "Bisulfite-Seq",
           "Hi-C", "MNase-Seq", "RIP-Seq", "MeDIP-Seq", "MRE-Seq", "ChIA-PET",
           "FAIRE-seq", "DNase-Hypersensitivity"}
SC_KEYWORDS = ("10x,10X,Chromium,single cell,single-cell,scRNA,snRNA,sc-RNA,"
               "sn-RNA,single nucleus,Drop-seq,DropSeq,Smart-seq,CITE-seq,"
               "Visium,multiome,sci-RNA,MARS-seq,Seq-Well,inDrops,STARsolo")


class TestFilterDecisionTree(unittest.TestCase):
    def setUp(self):
        self.mod = _load("resolve_study")
        self.kw_re = self.mod._build_keyword_regex(SC_KEYWORDS)

    def _classify(self, **fields):
        return self.mod.classify(fields, INCLUDE, EXCLUDE, self.kw_re)

    # ---- Force-include via sc keyword ----
    def test_force_include_10x(self):
        d, r = self._classify(library_strategy="RNA-Seq", study_title="10x Chromium scRNA-seq")
        self.assertEqual(d, "include")
        self.assertTrue(r.startswith("sc_keyword:"))

    def test_force_include_wgs_with_sc_keyword_in_study_title(self):
        # WGS strategy but study is sc — force-include
        d, r = self._classify(
            library_strategy="WGS",
            library_source="GENOMIC",
            study_title="single cell genomics atlas",
        )
        self.assertEqual(d, "include")
        self.assertIn("sc_keyword", r)

    def test_force_include_smartseq_with_empty_strategy(self):
        d, r = self._classify(library_strategy="", experiment_title="Smart-seq2 plate-based protocol")
        self.assertEqual(d, "include")
        self.assertIn("sc_keyword", r)

    def test_force_include_visium(self):
        d, r = self._classify(library_strategy="RNA-Seq", study_title="Visium spatial transcriptomics")
        self.assertEqual(d, "include")
        self.assertIn("sc_keyword", r)

    # ---- ATAC override ----
    def test_atac_override_scatac_multiome(self):
        d, r = self._classify(library_strategy="ATAC-Seq", sample_title="scATAC-seq 10x Multiome")
        self.assertEqual(d, "include")
        # Either sc_keyword (10x/multiome) or sc_atac_override is acceptable
        self.assertTrue(r.startswith("sc_keyword") or r == "sc_atac_override")

    def test_atac_bulk_excluded(self):
        d, r = self._classify(library_strategy="ATAC-Seq", sample_title="bulk ATAC tissue")
        self.assertEqual(d, "exclude")
        self.assertEqual(r, "excluded_strategy:ATAC-Seq")

    # ---- Hard exclusions ----
    def test_wgs_no_sc_excluded(self):
        d, r = self._classify(library_strategy="WGS", study_title="tumor whole genome sequencing")
        self.assertEqual(d, "exclude")
        self.assertEqual(r, "excluded_strategy:WGS")

    def test_chipseq_excluded(self):
        d, r = self._classify(library_strategy="ChIP-Seq", study_title="H3K27ac mapping in normal tissue")
        self.assertEqual(d, "exclude")
        self.assertEqual(r, "excluded_strategy:ChIP-Seq")

    # ---- Whitelist ----
    def test_rnaseq_bulk_included(self):
        # Bulk RNA-seq companion in an SC study: included at the metadata stage
        # (the downstream R1-length filter in prepare_cellranger will catch it)
        d, r = self._classify(library_strategy="RNA-Seq", study_title="bulk RNA-seq validation")
        self.assertEqual(d, "include")
        self.assertEqual(r, "included_strategy:RNA-Seq")

    def test_mirnaseq_included(self):
        d, r = self._classify(library_strategy="miRNA-Seq", study_title="miRNA profiling")
        self.assertEqual(d, "include")
        self.assertEqual(r, "included_strategy:miRNA-Seq")

    def test_other_strategy_included(self):
        d, r = self._classify(library_strategy="OTHER", library_source="TRANSCRIPTOMIC")
        self.assertEqual(d, "include")
        self.assertEqual(r, "included_strategy:OTHER")

    # ---- Uncertain → include ----
    def test_empty_strategy_included(self):
        d, r = self._classify(library_strategy="", library_source="TRANSCRIPTOMIC")
        self.assertEqual(d, "include")
        self.assertEqual(r, "strategy_unspecified")

    def test_dash_strategy_included(self):
        d, r = self._classify(library_strategy="-")
        self.assertEqual(d, "include")
        self.assertEqual(r, "strategy_unspecified")

    def test_unknown_strategy_included(self):
        d, r = self._classify(library_strategy="Synthetic-Long-Read")
        self.assertEqual(d, "include")
        self.assertEqual(r, "strategy_unknown_default_include")


class TestResolveStudyEndToEnd(unittest.TestCase):
    def setUp(self):
        self.mod = _load("resolve_study")

    def _make_rows(self):
        return [
            {  # included via sc_keyword
                "run_accession": "SRR1000001",
                "experiment_accession": "SRX5001",
                "study_accession": "SRP9001",
                "library_strategy": "RNA-Seq",
                "library_source": "TRANSCRIPTOMIC",
                "study_title": "scRNA-seq of melanoma 10x Chromium",
                "fastq_ftp": "ftp.sra.ebi.ac.uk/vol1/fastq/SRR100/001/SRR1000001/SRR1000001_1.fastq.gz;"
                             "ftp.sra.ebi.ac.uk/vol1/fastq/SRR100/001/SRR1000001/SRR1000001_2.fastq.gz",
                "fastq_md5": "deadbeef;cafebabe",
                "fastq_bytes": "1000;2000",
            },
            {  # excluded WGS, no sc hint
                "run_accession": "SRR1000002",
                "experiment_accession": "SRX5002",
                "study_accession": "SRP9001",
                "library_strategy": "WGS",
                "library_source": "GENOMIC",
                "study_title": "tumor WGS",
                "fastq_ftp": "",
            },
        ]

    def test_resolve_writes_tsv_and_report(self):
        rows = self._make_rows()
        with patch.object(self.mod, "resolve_study", return_value=rows):
            with tempfile.TemporaryDirectory() as td:
                tsv = Path(td) / "out.tsv"
                rpt = Path(td) / "report.json"
                rc = self.mod.main([
                    "--study-id", "GSE000001",
                    "--out-tsv", str(tsv),
                    "--out-report", str(rpt),
                    "--include-strategies", ",".join(INCLUDE),
                    "--exclude-strategies", ",".join(EXCLUDE),
                    "--sc-keywords", SC_KEYWORDS,
                ])
                self.assertEqual(rc, 0)
                self.assertTrue(tsv.exists())
                self.assertTrue(rpt.exists())

                with open(tsv, newline="", encoding="utf-8") as fh:
                    out_rows = list(csv.DictReader(fh, delimiter="\t"))
                self.assertEqual(len(out_rows), 2)
                by_acc = {r["run_accession"]: r for r in out_rows}
                self.assertEqual(by_acc["SRR1000001"]["filter_decision"], "include")
                self.assertEqual(by_acc["SRR1000002"]["filter_decision"], "exclude")

                with open(rpt, encoding="utf-8") as fh:
                    rj = json.load(fh)
                self.assertEqual(rj["total_runs"], 2)
                self.assertEqual(rj["included_count"], 1)
                self.assertEqual(rj["excluded_count"], 1)
                self.assertEqual(rj["included_srx_count"], 1)


class TestAggregator(unittest.TestCase):
    def setUp(self):
        self.mod = _load("aggregate_study_manifest")
        self.resolve = _load("resolve_study")

    def _write_study(self, td: Path, study_id: str, rows: list[dict[str, str]]):
        # Apply classifier so filter_decision/reason columns are present
        kw_re = self.resolve._build_keyword_regex(SC_KEYWORDS)
        for r in rows:
            r["requested_study_id"] = study_id
            d, why = self.resolve.classify(r, INCLUDE, EXCLUDE, kw_re)
            r["filter_decision"] = d
            r["filter_reason"] = why
        tsv = td / f"{study_id}_runs.tsv"
        self.resolve.write_tsv(rows, str(tsv))
        rpt = td / f"{study_id}_report.json"
        self.resolve.write_report(study_id, rows, str(rpt))
        return tsv, rpt

    def test_dedup_and_summary(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            shared = {
                "run_accession": "SRR2000001",
                "experiment_accession": "SRX7001",
                "study_accession": "SRP1",
                "library_strategy": "RNA-Seq",
                "study_title": "single cell RNA-seq",
                "fastq_ftp": "ftp.sra.ebi.ac.uk/vol1/fastq/x.fastq.gz",
            }
            tsv_a, rpt_a = self._write_study(td, "GSE_A", [
                dict(shared),
                {
                    "run_accession": "SRR2000002",
                    "experiment_accession": "SRX7002",
                    "study_accession": "SRP1",
                    "library_strategy": "RNA-Seq",
                    "study_title": "single cell RNA-seq",
                    "fastq_ftp": "",
                },
            ])
            tsv_b, rpt_b = self._write_study(td, "GSE_B", [
                dict(shared),  # duplicate SRR across studies
                {
                    "run_accession": "SRR2000003",
                    "experiment_accession": "SRX7003",
                    "study_accession": "SRP1",
                    "library_strategy": "WGS",
                    "study_title": "tumor WGS",
                    "fastq_ftp": "",
                },
            ])

            out_srr = td / "manifest_srr.tsv"
            out_srx = td / "manifest_srx.tsv"
            out_rec = td / "records.json"
            out_rpt = td / "report.json"
            rc = self.mod.main([
                "--in-tsvs", str(tsv_a), str(tsv_b),
                "--in-reports", str(rpt_a), str(rpt_b),
                "--out-srr-manifest", str(out_srr),
                "--out-srx-manifest", str(out_srx),
                "--out-records-json", str(out_rec),
                "--out-report", str(out_rpt),
            ])
            self.assertEqual(rc, 0)

            with open(out_srr, newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh, delimiter="\t"))
            # 4 input rows, but SRR2000001 is duplicated across studies -> 3 unique
            self.assertEqual(len(rows), 3)
            decisions = [r["filter_decision"] for r in rows]
            self.assertEqual(decisions.count("include"), 2)
            self.assertEqual(decisions.count("exclude"), 1)

            with open(out_rec, encoding="utf-8") as fh:
                records = json.load(fh)
            self.assertEqual(len(records), 2)  # 2 SRX included
            with open(out_rpt, encoding="utf-8") as fh:
                report = json.load(fh)
            self.assertEqual(report["included_srx_count"], 2)
            self.assertIn("SRR2000001", report["cross_study_duplicate_srrs"])

    def test_fail_on_empty_study(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # Study had runs but all were excluded -> empty after filter
            tsv, rpt = self._write_study(td, "GSE_BAD", [
                {
                    "run_accession": "SRR3000001",
                    "experiment_accession": "SRX8001",
                    "library_strategy": "WGS",
                    "study_title": "germline WGS",
                    "fastq_ftp": "",
                },
            ])
            out_srr = td / "manifest_srr.tsv"
            out_srx = td / "manifest_srx.tsv"
            out_rec = td / "records.json"
            out_rpt = td / "report.json"
            rc = self.mod.main([
                "--in-tsvs", str(tsv),
                "--in-reports", str(rpt),
                "--out-srr-manifest", str(out_srr),
                "--out-srx-manifest", str(out_srx),
                "--out-records-json", str(out_rec),
                "--out-report", str(out_rpt),
                "--fail-on-empty",
            ])
            self.assertEqual(rc, 2)
            with open(out_rpt, encoding="utf-8") as fh:
                report = json.load(fh)
            # This is a filter-empty study, NOT a resolver-empty study
            self.assertEqual(report["filter_empty_studies"], ["GSE_BAD"])
            self.assertEqual(report["resolver_empty_studies"], [])

    def test_fail_on_resolver_empty_study(self):
        """A study whose resolver returned zero rows
        (network/rate-limit failure) must be reported as resolver-empty, distinct
        from a study whose runs were all filtered out by the single-cell filter."""
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # Resolver got nothing for this study (e.g. SSL cert verify + NCBI 429)
            tsv, rpt = self._write_study(td, "GSE_NETFAIL", [])
            out_paths = {n: td / f"{n}.json" if n.endswith("json") else td / f"{n}.tsv"
                         for n in ("manifest_srr", "manifest_srx", "records", "report")}
            rc = self.mod.main([
                "--in-tsvs", str(tsv),
                "--in-reports", str(rpt),
                "--out-srr-manifest", str(out_paths["manifest_srr"]),
                "--out-srx-manifest", str(out_paths["manifest_srx"]),
                "--out-records-json", str(out_paths["records"]),
                "--out-report", str(out_paths["report"]),
                "--fail-on-empty",
            ])
            self.assertEqual(rc, 2)
            with open(out_paths["report"], encoding="utf-8") as fh:
                report = json.load(fh)
            self.assertEqual(report["resolver_empty_studies"], ["GSE_NETFAIL"])
            self.assertEqual(report["filter_empty_studies"], [])

    def test_resolver_and_filter_empty_reported_separately(self):
        """When both failure modes co-occur, the aggregator must separate them
        in the report so operators can tell network failures from data issues."""
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # Study A: resolver returned nothing
            tsv_a, rpt_a = self._write_study(td, "GSE_NETFAIL", [])
            # Study B: resolver returned data but filter excluded everything
            tsv_b, rpt_b = self._write_study(td, "GSE_ALL_BULK", [
                {"run_accession": "SRR4000001", "experiment_accession": "SRX9001",
                 "library_strategy": "WGS", "study_title": "tumor WGS", "fastq_ftp": ""},
            ])
            # Study C: healthy single-cell study
            tsv_c, rpt_c = self._write_study(td, "GSE_OK", [
                {"run_accession": "SRR4000002", "experiment_accession": "SRX9002",
                 "library_strategy": "RNA-Seq", "study_title": "scRNA-seq 10x Chromium",
                 "fastq_ftp": "ftp.x/SRR4000002_1.fastq.gz"},
            ])
            out_paths = {n: td / f"{n}.json" if n.endswith("json") else td / f"{n}.tsv"
                         for n in ("manifest_srr", "manifest_srx", "records", "report")}
            rc = self.mod.main([
                "--in-tsvs", str(tsv_a), str(tsv_b), str(tsv_c),
                "--in-reports", str(rpt_a), str(rpt_b), str(rpt_c),
                "--out-srr-manifest", str(out_paths["manifest_srr"]),
                "--out-srx-manifest", str(out_paths["manifest_srx"]),
                "--out-records-json", str(out_paths["records"]),
                "--out-report", str(out_paths["report"]),
                "--fail-on-empty",
            ])
            self.assertEqual(rc, 2)
            with open(out_paths["report"], encoding="utf-8") as fh:
                report = json.load(fh)
            self.assertEqual(set(report["resolver_empty_studies"]), {"GSE_NETFAIL"})
            self.assertEqual(set(report["filter_empty_studies"]), {"GSE_ALL_BULK"})
            # The healthy study is in neither bucket
            self.assertNotIn("GSE_OK", report["empty_studies"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
