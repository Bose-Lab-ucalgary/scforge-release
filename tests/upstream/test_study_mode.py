#!/usr/bin/env python3
"""
Comprehensive unit tests for the study-mode ingestion path of the upstream workflow.

Coverage layout (one class per concern):
  - TestKeywordRegex           : `_build_keyword_regex` word-boundary/escape behavior
  - TestHelperPrimitives       : `_norm`, `parse_csv_set`
  - TestClassifyEdges          : extra `classify` cases (NA/None tokens, multi-field merge)
  - TestEnaFilereportParser    : mocked `urlopen` -> filereport TSV parser
  - TestResolveStudyMocked     : `resolve_study()` mocking ENA + pysradb branches
  - TestResolveStudyMainExit   : `resolve_study.main()` end-to-end exit codes
  - TestAggregateSrxRecords    : aggregator records-JSON shape, no-SRX fallback, glob inputs
  - TestNormalizeEnaUrl        : URL prefix normalization for aria2c/curl
  - TestMd5File                : MD5 round-trip
  - TestDownloadFastqDownload  : `download_with_aria2` skip/error paths
  - TestDownloadFastqProcess   : `process_run` paths (ENA ok / ENA fail+SRA fallback / fail)
  - TestDownloadFastqMain      : `download_fastq_srx.main()` exit codes + report file
  - TestStudyModeIntegration   : end-to-end mocked pipeline resolve -> aggregate -> download

Run with:  pytest tests/upstream/test_study_mode.py
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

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


# ── 1. Regex behavior ──────────────────────────────────────────────────────
class TestKeywordRegex(unittest.TestCase):
    def setUp(self):
        self.mod = _load("resolve_study")

    def test_alnum_keyword_has_word_boundary(self):
        # Pure-alphanumeric keywords ('10x', 'visium') are wrapped in \b
        # so they do not match concatenated words like "10xanother".
        rx = self.mod._build_keyword_regex("10x")
        self.assertIsNotNone(rx.search("Single-cell 10x chromium"))
        self.assertIsNone(rx.search("Tenx10xprotocol"))

    def test_hyphenated_keyword_no_word_boundary(self):
        # 'Smart-seq' contains a non-alnum and should match within strings
        # like 'Smart-seq2' (the trailing '2' is not blocked by a word break).
        rx = self.mod._build_keyword_regex("Smart-seq")
        self.assertIsNotNone(rx.search("Smart-seq2 plate protocol"))

    def test_case_insensitive(self):
        rx = self.mod._build_keyword_regex("Chromium")
        self.assertIsNotNone(rx.search("10X CHROMIUM v3"))
        self.assertIsNotNone(rx.search("chromium"))

    def test_empty_keyword_list_never_matches(self):
        rx = self.mod._build_keyword_regex("")
        # Sentinel pattern '$^' never matches non-empty strings
        # (zero-width edge case at offset 0 of an empty string is irrelevant
        # in practice — classify() always operates on concatenated title text).
        for s in ["anything", "10x Chromium", "scRNA"]:
            self.assertIsNone(rx.search(s))

    def test_whitespace_and_blanks_skipped(self):
        # Whitespace-only entries should be silently dropped
        rx = self.mod._build_keyword_regex(" , , 10x , ")
        self.assertIsNotNone(rx.search("10x kit"))

    def test_regex_metachars_escaped(self):
        # Keywords with regex metachars must be literal-matched, not interpreted
        rx = self.mod._build_keyword_regex("sc-RNA,sci-RNA")
        self.assertIsNotNone(rx.search("sci-RNA-seq3"))
        self.assertIsNone(rx.search("sciXRNA"))


class TestHelperPrimitives(unittest.TestCase):
    def setUp(self):
        self.mod = _load("resolve_study")

    def test_norm_handles_none(self):
        self.assertEqual(self.mod._norm(None), "")

    def test_norm_strips_whitespace(self):
        self.assertEqual(self.mod._norm("  hello  "), "hello")

    def test_norm_passes_through_str(self):
        self.assertEqual(self.mod._norm("abc"), "abc")

    def test_parse_csv_set_basic(self):
        self.assertEqual(self.mod.parse_csv_set("a,b,c"), {"a", "b", "c"})

    def test_parse_csv_set_strips_and_drops_blanks(self):
        self.assertEqual(self.mod.parse_csv_set("  a , , b , c  "), {"a", "b", "c"})

    def test_parse_csv_set_empty(self):
        self.assertEqual(self.mod.parse_csv_set(""), set())


# ── 2. classify edge cases beyond test_resolve_study.py ────────────────────
class TestClassifyEdges(unittest.TestCase):
    def setUp(self):
        self.mod = _load("resolve_study")
        self.kw_re = self.mod._build_keyword_regex(SC_KEYWORDS)

    def _classify(self, **fields):
        return self.mod.classify(fields, INCLUDE, EXCLUDE, self.kw_re)

    def test_na_string_treated_as_unspecified(self):
        d, r = self._classify(library_strategy="NA")
        self.assertEqual((d, r), ("include", "strategy_unspecified"))

    def test_none_string_treated_as_unspecified(self):
        d, r = self._classify(library_strategy="None")
        self.assertEqual((d, r), ("include", "strategy_unspecified"))

    def test_slash_n_a_treated_as_unspecified(self):
        d, r = self._classify(library_strategy="N/A")
        self.assertEqual((d, r), ("include", "strategy_unspecified"))

    def test_keyword_in_library_name_field_force_includes(self):
        # library_name is one of the merged text fields. Use a hyphenated
        # keyword (no \b) so it matches even when adjacent to '_' (a word char).
        d, r = self._classify(library_strategy="WGS", library_name="drop-seq_lib_v2")
        self.assertEqual(d, "include")
        self.assertTrue(r.startswith("sc_keyword:"))

    def test_keyword_in_experiment_title_force_includes(self):
        d, r = self._classify(library_strategy="WGS",
                              experiment_title="Drop-seq library prep")
        self.assertEqual(d, "include")
        self.assertTrue(r.startswith("sc_keyword:"))

    def test_atac_override_without_sc_keyword(self):
        # Pure 'single cell atac' (no 10x/multiome) should trigger sc_atac_override
        d, r = self._classify(library_strategy="ATAC-Seq",
                              sample_title="single-cell atac chromatin")
        # 'single cell' is also an sc-keyword, so either reason is acceptable
        self.assertEqual(d, "include")
        self.assertTrue(r == "sc_atac_override" or r.startswith("sc_keyword:"))

    def test_atac_without_any_hint_excluded(self):
        d, r = self._classify(library_strategy="ATAC-Seq",
                              sample_title="tissue ATAC")
        self.assertEqual((d, r), ("exclude", "excluded_strategy:ATAC-Seq"))

    def test_mismatched_case_strategy_passthrough(self):
        # Strategy values are matched case-sensitively against include/exclude sets
        # (mirroring how ENA + pysradb emit canonical names).
        d, r = self._classify(library_strategy="rna-seq")  # lowercase != "RNA-Seq"
        # Falls through to default_include (not in either set)
        self.assertEqual((d, r), ("include", "strategy_unknown_default_include"))


# ── 3. ENA filereport parser (mocked HTTP) ─────────────────────────────────
class TestEnaFilereportParser(unittest.TestCase):
    def setUp(self):
        self.mod = _load("resolve_study")

    def _mock_response(self, body: str):
        m = MagicMock()
        m.__enter__.return_value.read.return_value = body.encode("utf-8")
        m.__exit__.return_value = False
        return m

    def test_parses_typical_two_run_tsv(self):
        # Build a tab-separated body matching the ENA_FIELDS columns
        header = self.mod.ENA_FIELDS.split(",")
        row1 = [""] * len(header)
        row1[header.index("run_accession")] = "SRR0001"
        row1[header.index("experiment_accession")] = "SRX1"
        row1[header.index("fastq_ftp")] = (
            "ftp.sra.ebi.ac.uk/vol1/fastq/SRR000/SRR0001/SRR0001_1.fastq.gz;"
            "ftp.sra.ebi.ac.uk/vol1/fastq/SRR000/SRR0001/SRR0001_2.fastq.gz"
        )
        row1[header.index("library_strategy")] = "RNA-Seq"
        row2 = list(row1)
        row2[header.index("run_accession")] = "SRR0002"
        row2[header.index("experiment_accession")] = "SRX2"
        row2[header.index("fastq_ftp")] = ""
        body = "\t".join(header) + "\n" + "\t".join(row1) + "\n" + "\t".join(row2) + "\n"

        with patch.object(self.mod.urllib.request, "urlopen",
                          return_value=self._mock_response(body)):
            rows = self.mod.fetch_ena_filereport("SRP000001")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["run_accession"], "SRR0001")
        self.assertTrue(rows[0]["fastq_ftp"].startswith("ftp.sra.ebi.ac.uk/"))
        self.assertEqual(rows[1]["fastq_ftp"], "")

    def test_empty_body_returns_empty_list(self):
        with patch.object(self.mod.urllib.request, "urlopen",
                          return_value=self._mock_response("")):
            rows = self.mod.fetch_ena_filereport("SRP000001")
        self.assertEqual(rows, [])

    def test_short_row_is_padded(self):
        header = ["run_accession", "experiment_accession", "fastq_ftp"]
        body = "\t".join(header) + "\nSRR0001\tSRX1\n"  # missing fastq_ftp col
        with patch.object(self.mod.urllib.request, "urlopen",
                          return_value=self._mock_response(body)):
            rows = self.mod.fetch_ena_filereport("SRP000001")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["fastq_ftp"], "")

    def test_retries_on_failure_then_returns_empty(self):
        with patch.object(self.mod.urllib.request, "urlopen",
                          side_effect=Exception("boom")), \
             patch.object(self.mod.time, "sleep") as mock_sleep:
            rows = self.mod.fetch_ena_filereport("SRP000001", retries=2)
        self.assertEqual(rows, [])
        # Two sleeps for two retry attempts
        self.assertEqual(mock_sleep.call_count, 2)


# ── 4. resolve_study() branches ────────────────────────────────────────────
class TestResolveStudyMocked(unittest.TestCase):
    def setUp(self):
        self.mod = _load("resolve_study")

    def test_srp_path_uses_ena_directly(self):
        ena_rows = [{"run_accession": "SRR1", "experiment_accession": "SRX1",
                     "fastq_ftp": "ftp.sra.ebi.ac.uk/x.fastq.gz"}]
        with patch.object(self.mod, "fetch_ena_filereport", return_value=ena_rows):
            out = self.mod.resolve_study("SRP123456")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["requested_study_id"], "SRP123456")

    def test_gse_path_maps_to_srp_then_queries_ena(self):
        ena_rows = [{"run_accession": "SRR1", "experiment_accession": "SRX1",
                     "fastq_ftp": "ftp.sra.ebi.ac.uk/x.fastq.gz"}]
        with patch.object(self.mod, "gse_to_srp", return_value="SRP999"), \
             patch.object(self.mod, "fetch_ena_filereport",
                          return_value=ena_rows) as mock_ena:
            out = self.mod.resolve_study("GSE12345")
        # ENA was queried with the SRP returned by gse_to_srp
        mock_ena.assert_called_once_with("SRP999")
        self.assertEqual(out[0]["requested_study_id"], "GSE12345")

    def test_gse_path_falls_back_to_direct_query_when_pysradb_returns_none(self):
        ena_rows = [{"run_accession": "SRR1", "experiment_accession": "SRX1"}]
        with patch.object(self.mod, "gse_to_srp", return_value=None), \
             patch.object(self.mod, "fetch_ena_filereport",
                          return_value=ena_rows) as mock_ena:
            out = self.mod.resolve_study("GSE12345")
        mock_ena.assert_called_once_with("GSE12345")  # fell back to literal
        self.assertEqual(out[0]["requested_study_id"], "GSE12345")

    def test_empty_ena_no_pysradb_returns_empty(self):
        with patch.object(self.mod, "fetch_ena_filereport", return_value=[]), \
             patch.dict(sys.modules, {"pysradb": None}):
            out = self.mod.resolve_study("SRP123456")
        # No exception; just empty
        self.assertEqual(out, [])


class TestResolveStudyMainExit(unittest.TestCase):
    def setUp(self):
        self.mod = _load("resolve_study")

    def test_main_writes_outputs_on_empty(self):
        # When the resolver returns zero rows, main() still writes a (header-only)
        # TSV + a zero-count report (so Nextflow's declared outputs exist for
        # debugging), but exits non-zero so the process-level retry kicks in.
        with patch.object(self.mod, "resolve_study", return_value=[]):
            with tempfile.TemporaryDirectory() as td:
                tsv = Path(td) / "out.tsv"
                rpt = Path(td) / "report.json"
                rc = self.mod.main([
                    "--study-id", "SRP000001",
                    "--out-tsv", str(tsv),
                    "--out-report", str(rpt),
                    "--include-strategies", ",".join(INCLUDE),
                    "--exclude-strategies", ",".join(EXCLUDE),
                    "--sc-keywords", SC_KEYWORDS,
                ])
                self.assertEqual(rc, self.mod.EXIT_RESOLVER_EMPTY)
                self.assertNotEqual(rc, 0)
                self.assertTrue(tsv.exists())
                self.assertTrue(rpt.exists())
                with open(rpt, encoding="utf-8") as fh:
                    rj = json.load(fh)
                self.assertEqual(rj["total_runs"], 0)
                self.assertEqual(rj["included_count"], 0)
                self.assertEqual(rj["excluded_count"], 0)

    def test_main_allow_empty_overrides_nonzero_exit(self):
        # --allow-empty lets callers that genuinely
        # want to treat an empty resolver result as success (e.g. CI smoke tests).
        with patch.object(self.mod, "resolve_study", return_value=[]):
            with tempfile.TemporaryDirectory() as td:
                rc = self.mod.main([
                    "--study-id", "SRP000001",
                    "--out-tsv", str(Path(td) / "out.tsv"),
                    "--out-report", str(Path(td) / "report.json"),
                    "--include-strategies", ",".join(INCLUDE),
                    "--exclude-strategies", ",".join(EXCLUDE),
                    "--sc-keywords", SC_KEYWORDS,
                    "--allow-empty",
                ])
                self.assertEqual(rc, 0)

    def test_main_exit_when_both_ena_and_pysradb_fail(self):
        # A study whose ENA query fails (SSL) and whose pysradb fallback is rate-limited: resolve_study()
        # returns [] and the script exits non-zero, so the failure is not masked until the aggregator.
        mock_filereport_calls = []
        mock_pysradb_calls = []

        def fake_filereport(acc, retries=3):
            mock_filereport_calls.append(acc)
            return []  # ENA returned no data (e.g. SSL cert verify failed)

        class _RateLimitedSRAweb:
            def gse_to_srp(self, sid):
                mock_pysradb_calls.append(("gse_to_srp", sid))
                # Force the gse->srp lookup to fail too
                raise Exception("Unable to parse xml: API rate limit exceeded")

            def sra_metadata(self, target, detailed=False):
                mock_pysradb_calls.append(("sra_metadata", target))
                raise Exception("Unable to parse xml: API rate limit exceeded")

        # Patch the import target inside resolve_study so the lazy `from pysradb
        # import SRAweb` inside resolve_study() returns our fake.
        fake_pysradb_mod = type(sys)("pysradb")
        fake_pysradb_mod.SRAweb = _RateLimitedSRAweb
        with patch.object(self.mod, "fetch_ena_filereport", side_effect=fake_filereport), \
             patch.dict(sys.modules, {"pysradb": fake_pysradb_mod}), \
             patch.object(self.mod.time, "sleep"), \
             patch.object(self.mod.random, "uniform", return_value=0):
            with tempfile.TemporaryDirectory() as td:
                tsv = Path(td) / "out.tsv"
                rpt = Path(td) / "report.json"
                rc = self.mod.main([
                    "--study-id", "GSE182227",
                    "--out-tsv", str(tsv),
                    "--out-report", str(rpt),
                    "--include-strategies", ",".join(INCLUDE),
                    "--exclude-strategies", ",".join(EXCLUDE),
                    "--sc-keywords", SC_KEYWORDS,
                ])
                # Resolver exhausted both code paths and returned []
                self.assertGreaterEqual(len(mock_pysradb_calls), 1)
                # Script must exit non-zero so the Nextflow process retries
                self.assertNotEqual(rc, 0)
                self.assertEqual(rc, self.mod.EXIT_RESOLVER_EMPTY)
                # Outputs still written for debugging
                self.assertTrue(tsv.exists())
                self.assertTrue(rpt.exists())
                with open(rpt, encoding="utf-8") as fh:
                    rj = json.load(fh)
                self.assertEqual(rj["total_runs"], 0)

    def test_main_report_counts_reasons(self):
        rows = [
            {"run_accession": "SRR1", "experiment_accession": "SRX1",
             "library_strategy": "RNA-Seq", "study_title": "10x Chromium scRNA"},
            {"run_accession": "SRR2", "experiment_accession": "SRX2",
             "library_strategy": "WGS", "study_title": "tumor genome"},
            {"run_accession": "SRR3", "experiment_accession": "SRX3",
             "library_strategy": "RNA-Seq", "study_title": "bulk validation"},
        ]
        with patch.object(self.mod, "resolve_study", return_value=rows):
            with tempfile.TemporaryDirectory() as td:
                tsv = Path(td) / "out.tsv"
                rpt = Path(td) / "report.json"
                self.mod.main([
                    "--study-id", "SRP1",
                    "--out-tsv", str(tsv), "--out-report", str(rpt),
                    "--include-strategies", ",".join(INCLUDE),
                    "--exclude-strategies", ",".join(EXCLUDE),
                    "--sc-keywords", SC_KEYWORDS,
                ])
                with open(rpt, encoding="utf-8") as fh:
                    rj = json.load(fh)
        self.assertEqual(rj["total_runs"], 3)
        self.assertEqual(rj["included_count"], 2)
        self.assertEqual(rj["excluded_count"], 1)
        # reason counts: one sc_keyword:*, one included_strategy:RNA-Seq,
        # one excluded_strategy:WGS
        rc = rj["filter_reason_counts"]
        self.assertEqual(rc.get("excluded_strategy:WGS"), 1)
        self.assertEqual(rc.get("included_strategy:RNA-Seq"), 1)
        self.assertTrue(any(k.startswith("sc_keyword:") for k in rc))
        # excluded_runs payload carries the SRR + reason
        self.assertEqual(len(rj["excluded_runs"]), 1)
        self.assertEqual(rj["excluded_runs"][0]["run"], "SRR2")


# ── 5. aggregate_study_manifest extras ─────────────────────────────────────
class TestAggregateSrxRecords(unittest.TestCase):
    def setUp(self):
        self.agg = _load("aggregate_study_manifest")
        self.resolve = _load("resolve_study")

    def _write_study_tsv(self, td: Path, study_id: str,
                         rows: list[dict[str, str]]) -> tuple[Path, Path]:
        kw_re = self.resolve._build_keyword_regex(SC_KEYWORDS)
        for r in rows:
            r.setdefault("requested_study_id", study_id)
            d, why = self.resolve.classify(r, INCLUDE, EXCLUDE, kw_re)
            r["filter_decision"] = d
            r["filter_reason"] = why
        tsv = td / f"{study_id}_runs.tsv"
        self.resolve.write_tsv(rows, str(tsv))
        rpt = td / f"{study_id}_report.json"
        self.resolve.write_report(study_id, rows, str(rpt))
        return tsv, rpt

    def test_records_json_groups_runs_per_srx(self):
        # Two SRRs in one SRX (lane scenario) -> single record with two runs
        rows = [
            {
                "run_accession": "SRR1001", "experiment_accession": "SRX2001",
                "library_strategy": "RNA-Seq", "study_title": "10x Chromium scRNA",
                "fastq_ftp": "ftp.x/SRR1001_1.fastq.gz;ftp.x/SRR1001_2.fastq.gz",
                "fastq_md5": "aa;bb",
                "fastq_bytes": "100;200",
            },
            {
                "run_accession": "SRR1002", "experiment_accession": "SRX2001",
                "library_strategy": "RNA-Seq", "study_title": "10x Chromium scRNA",
                "fastq_ftp": "ftp.x/SRR1002_1.fastq.gz;ftp.x/SRR1002_2.fastq.gz",
                "fastq_md5": "cc;dd",
                "fastq_bytes": "300;400",
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            tsv, rpt = self._write_study_tsv(td, "GSE_A", rows)
            paths = {
                "srr": td / "srr.tsv", "srx": td / "srx.tsv",
                "rec": td / "rec.json", "rpt": td / "rpt.json",
            }
            rc = self.agg.main([
                "--in-tsvs", str(tsv), "--in-reports", str(rpt),
                "--out-srr-manifest", str(paths["srr"]),
                "--out-srx-manifest", str(paths["srx"]),
                "--out-records-json", str(paths["rec"]),
                "--out-report", str(paths["rpt"]),
            ])
            self.assertEqual(rc, 0)
            with open(paths["rec"], encoding="utf-8") as fh:
                records = json.load(fh)

        # One SRX record with two runs, runs sorted by SRR, URLs split
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec["experiment_accession"], "SRX2001")
        self.assertEqual(len(rec["runs"]), 2)
        self.assertEqual([r["run_accession"] for r in rec["runs"]],
                         ["SRR1001", "SRR1002"])
        for run in rec["runs"]:
            self.assertEqual(len(run["fastq_urls"]), 2)
            self.assertEqual(len(run["fastq_md5"]), 2)
            self.assertEqual(len(run["fastq_bytes"]), 2)

    def test_run_with_no_experiment_accession_falls_back_to_srr(self):
        rows = [
            {"run_accession": "SRR9001", "experiment_accession": "",
             "library_strategy": "RNA-Seq", "study_title": "10x Chromium",
             "fastq_ftp": "ftp.x/SRR9001_1.fastq.gz"},
        ]
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            tsv, rpt = self._write_study_tsv(td, "GSE_X", rows)
            paths = {
                "srr": td / "srr.tsv", "srx": td / "srx.tsv",
                "rec": td / "rec.json", "rpt": td / "rpt.json",
            }
            self.agg.main([
                "--in-tsvs", str(tsv), "--in-reports", str(rpt),
                "--out-srr-manifest", str(paths["srr"]),
                "--out-srx-manifest", str(paths["srx"]),
                "--out-records-json", str(paths["rec"]),
                "--out-report", str(paths["rpt"]),
            ])
            with open(paths["rec"], encoding="utf-8") as fh:
                records = json.load(fh)
        # SRX key falls back to the run accession when experiment_accession is blank
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["experiment_accession"], "SRR9001")

    def test_srx_manifest_columns_and_run_concat(self):
        rows = [
            {"run_accession": "SRR1", "experiment_accession": "SRX1",
             "library_strategy": "RNA-Seq", "study_title": "scRNA 10x",
             "fastq_ftp": "ftp.x/SRR1_1.fastq.gz", "fastq_md5": "aa",
             "fastq_bytes": "100"},
            {"run_accession": "SRR2", "experiment_accession": "SRX1",
             "library_strategy": "RNA-Seq", "study_title": "scRNA 10x",
             "fastq_ftp": "", "fastq_md5": "", "fastq_bytes": ""},
        ]
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            tsv, rpt = self._write_study_tsv(td, "GSE_C", rows)
            paths = {"srr": td / "srr.tsv", "srx": td / "srx.tsv",
                     "rec": td / "rec.json", "rpt": td / "rpt.json"}
            self.agg.main([
                "--in-tsvs", str(tsv), "--in-reports", str(rpt),
                "--out-srr-manifest", str(paths["srr"]),
                "--out-srx-manifest", str(paths["srx"]),
                "--out-records-json", str(paths["rec"]),
                "--out-report", str(paths["rpt"]),
            ])
            with open(paths["srx"], newline="", encoding="utf-8") as fh:
                srx_rows = list(csv.DictReader(fh, delimiter="\t"))
        self.assertEqual(len(srx_rows), 1)
        r = srx_rows[0]
        self.assertEqual(r["experiment_accession"], "SRX1")
        self.assertEqual(r["n_runs"], "2")
        self.assertEqual(r["run_accessions"], "SRR1|SRR2")
        # At least one run lacks ENA fastq -> ena_fastq_available=false, sra_fallback_required=true
        self.assertEqual(r["ena_fastq_available"], "false")
        self.assertEqual(r["sra_fallback_required"], "true")

    def test_report_counts_include_srx(self):
        rows = [
            {"run_accession": "SRR1", "experiment_accession": "SRX1",
             "library_strategy": "RNA-Seq", "study_title": "scRNA"},
            {"run_accession": "SRR2", "experiment_accession": "SRX2",
             "library_strategy": "WGS", "study_title": "tumor"},
        ]
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            tsv, rpt = self._write_study_tsv(td, "GSE_D", rows)
            paths = {"srr": td / "srr.tsv", "srx": td / "srx.tsv",
                     "rec": td / "rec.json", "rpt": td / "rpt.json"}
            self.agg.main([
                "--in-tsvs", str(tsv), "--in-reports", str(rpt),
                "--out-srr-manifest", str(paths["srr"]),
                "--out-srx-manifest", str(paths["srx"]),
                "--out-records-json", str(paths["rec"]),
                "--out-report", str(paths["rpt"]),
            ])
            with open(paths["rpt"], encoding="utf-8") as fh:
                rpt_data = json.load(fh)
        self.assertEqual(rpt_data["study_count"], 1)
        self.assertEqual(rpt_data["total_runs_across_studies"], 2)
        self.assertEqual(rpt_data["included_run_count"], 1)
        self.assertEqual(rpt_data["excluded_run_count"], 1)
        self.assertEqual(rpt_data["included_srx_count"], 1)

    def test_expand_paths_handles_glob(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "a_runs.tsv").write_text("x")
            (td / "b_runs.tsv").write_text("y")
            (td / "ignored.txt").write_text("z")
            paths = self.agg.expand_paths([str(td / "*_runs.tsv")])
        self.assertEqual(len(paths), 2)
        for p in paths:
            self.assertTrue(p.endswith("_runs.tsv"))


# ── 6. download_fastq_srx primitives ───────────────────────────────────────
class TestNormalizeEnaUrl(unittest.TestCase):
    def setUp(self):
        self.mod = _load("download_fastq_srx")

    def test_bare_ftp_host_prefixed_with_https(self):
        self.assertEqual(
            self.mod.normalize_ena_url("ftp.sra.ebi.ac.uk/vol1/x.fastq.gz"),
            "https://ftp.sra.ebi.ac.uk/vol1/x.fastq.gz",
        )

    def test_already_https_unchanged(self):
        u = "https://ftp.sra.ebi.ac.uk/vol1/x.fastq.gz"
        self.assertEqual(self.mod.normalize_ena_url(u), u)

    def test_ftp_protocol_unchanged(self):
        u = "ftp://ftp.sra.ebi.ac.uk/vol1/x.fastq.gz"
        self.assertEqual(self.mod.normalize_ena_url(u), u)

    def test_http_unchanged(self):
        u = "http://ftp.sra.ebi.ac.uk/vol1/x.fastq.gz"
        self.assertEqual(self.mod.normalize_ena_url(u), u)

    def test_empty(self):
        self.assertEqual(self.mod.normalize_ena_url(""), "")
        self.assertEqual(self.mod.normalize_ena_url("   "), "")


class TestMd5File(unittest.TestCase):
    def setUp(self):
        self.mod = _load("download_fastq_srx")

    def test_md5_matches_hashlib(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f.bin"
            payload = b"hello, scforge"
            p.write_bytes(payload)
            self.assertEqual(self.mod.md5_file(p),
                             hashlib.md5(payload).hexdigest())

    def test_md5_chunked_read(self):
        # Larger payload to exercise the chunked read path
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "big.bin"
            payload = b"0123456789" * 200_000  # 2 MB
            p.write_bytes(payload)
            self.assertEqual(self.mod.md5_file(p, chunk=64 * 1024),
                             hashlib.md5(payload).hexdigest())


class TestDownloadFastqDownload(unittest.TestCase):
    def setUp(self):
        self.mod = _load("download_fastq_srx")

    def test_skip_existing_when_md5_matches(self):
        with tempfile.TemporaryDirectory() as td:
            outdir = Path(td)
            payload = b"existing fastq"
            (outdir / "x.fastq.gz").write_bytes(payload)
            md5 = hashlib.md5(payload).hexdigest()
            with patch.object(self.mod, "have", return_value=False) as mock_have, \
                 patch.object(self.mod.subprocess, "run") as mock_run:
                ok, msg = self.mod.download_with_aria2(
                    "https://ena/x.fastq.gz", outdir, md5, threads=2,
                )
            self.assertTrue(ok)
            self.assertIn("skip_existing", msg)
            mock_run.assert_not_called()  # never invoked the downloader

    def test_no_downloader_no_existing_file_fails(self):
        with tempfile.TemporaryDirectory() as td:
            outdir = Path(td)
            with patch.object(self.mod, "have", return_value=False):
                ok, msg = self.mod.download_with_aria2(
                    "https://ena/x.fastq.gz", outdir, "", threads=2,
                )
            self.assertFalse(ok)
            self.assertEqual(msg, "no_downloader_available")

    def test_md5_mismatch_after_download_fails(self):
        # Simulate a "successful" download (curl creates the file) but with a
        # body that does not match the expected MD5.
        with tempfile.TemporaryDirectory() as td:
            outdir = Path(td)
            target_name = "x.fastq.gz"

            def fake_run(cmd, **kw):
                # Find -o <path> argument (curl) or -d <dir> -o <name> (aria2c)
                if "curl" in cmd[0]:
                    out_path = Path(cmd[cmd.index("-o") + 1])
                else:
                    out_path = outdir / cmd[cmd.index("-o") + 1]
                out_path.write_bytes(b"wrong body")
                return MagicMock(returncode=0)

            def fake_have(name):
                return name == "curl"

            with patch.object(self.mod, "have", side_effect=fake_have), \
                 patch.object(self.mod.subprocess, "run", side_effect=fake_run):
                ok, msg = self.mod.download_with_aria2(
                    f"https://ena/{target_name}", outdir,
                    "deadbeef" + "0" * 24,  # fake md5 that won't match "wrong body"
                    threads=2,
                )
            self.assertFalse(ok)
            self.assertTrue(msg.startswith("md5_mismatch:"))


class TestDownloadFastqProcess(unittest.TestCase):
    """
    Covers the SRA-primary download dispatcher in `process_run`.

    The API now uses `mode="sra"|"ena"|"auto"` and SRA is the primary path (not a
    fallback). In auto mode, ENA serves as the fallback if SRA fails.
    """

    def setUp(self):
        self.mod = _load("download_fastq_srx")

    def test_process_run_ena_only_mode_ok(self):
        """mode="ena" uses the ENA-only path."""
        run = {
            "run_accession": "SRR1",
            "fastq_urls": ["ftp.sra.ebi.ac.uk/x_1.fastq.gz",
                           "ftp.sra.ebi.ac.uk/x_2.fastq.gz"],
            "fastq_md5": ["", ""],
            "fastq_bytes": ["", ""],
        }
        with tempfile.TemporaryDirectory() as td:
            with patch.object(self.mod, "download_with_aria2",
                              return_value=(True, "ok:x")):
                r = self.mod.process_run(run, Path(td), threads=2, mode="ena")
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["source"], "ena")
        self.assertEqual(sum(1 for m in r["log"] if m.startswith("ok:")), 2)

    def test_process_run_sra_primary_ok(self):
        """mode='sra' uses extract_sra; success returns source='sra'."""
        run = {"run_accession": "SRR1",
               "fastq_urls": ["ftp.sra.ebi.ac.uk/x_1.fastq.gz"],
               "fastq_md5": [""], "fastq_bytes": [""]}
        with tempfile.TemporaryDirectory() as td:
            with patch.object(self.mod, "extract_sra",
                              return_value={"run_accession": "SRR1",
                                            "status": "ok", "source": "sra",
                                            "log": ["sra_emitted:SRR1_1.fastq.gz"]}):
                r = self.mod.process_run(run, Path(td), threads=2, mode="sra")
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["source"], "sra")

    def test_process_run_auto_sra_fails_ena_fallback_ok(self):
        """mode='auto' falls back to ENA when SRA extraction fails."""
        run = {"run_accession": "SRR1",
               "fastq_urls": ["ftp.sra.ebi.ac.uk/x_1.fastq.gz"],
               "fastq_md5": [""], "fastq_bytes": [""]}
        with tempfile.TemporaryDirectory() as td:
            with patch.object(self.mod, "extract_sra",
                              return_value={"run_accession": "SRR1",
                                            "status": "failed", "source": "sra",
                                            "log": ["fasterq_dump_failed:1"]}), \
                 patch.object(self.mod, "download_with_aria2",
                              return_value=(True, "ok:x")):
                r = self.mod.process_run(run, Path(td), threads=2, mode="auto")
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["source"], "ena")
        self.assertIn("sra_failed_trying_ena", r["log"])

    def test_process_run_sra_mode_no_fallback_on_failure(self):
        """mode='sra' does NOT fall back to ENA even with ENA URLs present."""
        run = {"run_accession": "SRR1",
               "fastq_urls": ["ftp.sra.ebi.ac.uk/x_1.fastq.gz"],
               "fastq_md5": [""], "fastq_bytes": [""]}
        with tempfile.TemporaryDirectory() as td:
            with patch.object(self.mod, "extract_sra",
                              return_value={"run_accession": "SRR1",
                                            "status": "failed", "source": "sra",
                                            "log": ["fasterq_dump_failed:1"]}):
                r = self.mod.process_run(run, Path(td), threads=2, mode="sra")
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["source"], "sra")


class TestDownloadFastqMain(unittest.TestCase):
    def setUp(self):
        self.mod = _load("download_fastq_srx")

    def _records_file(self, td: Path) -> Path:
        rec = td / "records.json"
        rec.write_text(json.dumps([
            {
                "experiment_accession": "SRX1",
                "requested_study_id": "GSE1",
                "study_accession": "SRP1",
                "runs": [
                    {"run_accession": "SRR1",
                     "fastq_urls": ["ftp.sra.ebi.ac.uk/SRR1_1.fastq.gz"],
                     "fastq_md5": [""], "fastq_bytes": [""]},
                ],
            },
        ]))
        return rec

    def test_main_unknown_srx_returns_2(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rec = self._records_file(td)
            rc = self.mod.main([
                "--srx", "SRX_DOES_NOT_EXIST",
                "--records-json", str(rec),
                "--outdir", str(td / "out"),
            ])
        self.assertEqual(rc, 2)

    def test_main_success_returns_0_and_writes_report(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rec = self._records_file(td)
            report = td / "SRX1_report.json"
            with patch.object(self.mod, "process_run",
                              return_value={"run_accession": "SRR1",
                                            "status": "ok", "source": "ena",
                                            "log": ["ok:SRR1_1.fastq.gz"]}):
                rc = self.mod.main([
                    "--srx", "SRX1",
                    "--records-json", str(rec),
                    "--outdir", str(td / "out"),
                    "--report", str(report),
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(report.exists())
            with open(report, encoding="utf-8") as fh:
                summary = json.load(fh)
        self.assertEqual(summary["experiment_accession"], "SRX1")
        self.assertEqual(summary["n_ok"], 1)
        self.assertEqual(summary["n_failed"], 0)

    def test_main_partial_failure_returns_1(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rec = self._records_file(td)
            with patch.object(self.mod, "process_run",
                              return_value={"run_accession": "SRR1",
                                            "status": "failed", "source": "none",
                                            "log": ["download_failed:1"]}):
                rc = self.mod.main([
                    "--srx", "SRX1",
                    "--records-json", str(rec),
                    "--outdir", str(td / "out"),
                ])
        self.assertEqual(rc, 1)


# ── 7. End-to-end mocked integration ───────────────────────────────────────
class TestStudyModeIntegration(unittest.TestCase):
    """
    Wires resolve_study -> aggregate -> download (all mocked at the network
    layer) and asserts the data flows end-to-end with the expected SRX/run
    grouping and tracker stats.
    """

    def setUp(self):
        self.resolve = _load("resolve_study")
        self.aggregate = _load("aggregate_study_manifest")
        self.dl = _load("download_fastq_srx")

    def test_full_pipeline_mocked(self):
        # Two ENA-resolved runs for GSE_X under SRP_X, in one SRX
        ena_rows = [
            {
                "run_accession": "SRR8001", "experiment_accession": "SRX9001",
                "study_accession": "SRP_X",
                "library_strategy": "RNA-Seq",
                "study_title": "scRNA-seq atlas 10x Chromium v3",
                "fastq_ftp": "ftp.sra.ebi.ac.uk/SRR8001_1.fastq.gz;ftp.sra.ebi.ac.uk/SRR8001_2.fastq.gz",
                "fastq_md5": "aa;bb",
                "fastq_bytes": "100;200",
            },
            {
                "run_accession": "SRR8002", "experiment_accession": "SRX9001",
                "study_accession": "SRP_X",
                "library_strategy": "RNA-Seq",
                "study_title": "scRNA-seq atlas 10x Chromium v3",
                "fastq_ftp": "ftp.sra.ebi.ac.uk/SRR8002_1.fastq.gz",
                "fastq_md5": "cc",
                "fastq_bytes": "300",
            },
        ]

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            outdir = td / "out"
            outdir.mkdir()
            manifest_dir = outdir / "results" / "study_resolution"
            manifest_dir.mkdir(parents=True)
            per_study_dir = manifest_dir / "per_study"
            per_study_dir.mkdir()

            # Step 1: resolve
            per_tsv = per_study_dir / "GSE_X_runs.tsv"
            per_rpt = per_study_dir / "GSE_X_report.json"
            with patch.object(self.resolve, "gse_to_srp", return_value="SRP_X"), \
                 patch.object(self.resolve, "fetch_ena_filereport",
                              return_value=ena_rows):
                rc = self.resolve.main([
                    "--study-id", "GSE_X",
                    "--out-tsv", str(per_tsv),
                    "--out-report", str(per_rpt),
                    "--include-strategies", ",".join(INCLUDE),
                    "--exclude-strategies", ",".join(EXCLUDE),
                    "--sc-keywords", SC_KEYWORDS,
                ])
            self.assertEqual(rc, 0)

            # Step 2: aggregate
            srr_manifest = manifest_dir / "study_srr_manifest.tsv"
            srx_manifest = manifest_dir / "study_srx_manifest.tsv"
            records = manifest_dir / "study_srx_records.json"
            agg_report = manifest_dir / "study_resolution_report.json"
            rc = self.aggregate.main([
                "--in-tsvs", str(per_tsv),
                "--in-reports", str(per_rpt),
                "--out-srr-manifest", str(srr_manifest),
                "--out-srx-manifest", str(srx_manifest),
                "--out-records-json", str(records),
                "--out-report", str(agg_report),
                "--fail-on-empty",
            ])
            self.assertEqual(rc, 0)

            # Sanity: aggregate produced one SRX with two runs
            with open(records, encoding="utf-8") as fh:
                rec_list = json.load(fh)
            self.assertEqual(len(rec_list), 1)
            self.assertEqual(rec_list[0]["experiment_accession"], "SRX9001")
            self.assertEqual(len(rec_list[0]["runs"]), 2)

            # Step 3: download (mocked) per SRX -> writes per-SRX reports
            dl_dir = manifest_dir / "download_reports"
            dl_dir.mkdir()
            report_path = dl_dir / "SRX9001_download_report.json"
            with patch.object(self.dl, "process_run",
                              side_effect=[
                                  {"run_accession": "SRR8001", "status": "ok",
                                   "source": "ena", "log": ["ok:SRR8001_1"]},
                                  {"run_accession": "SRR8002", "status": "ok",
                                   "source": "sra_fallback",
                                   "log": ["sra_fallback_emitted:SRR8002_1.fastq.gz"]},
                              ]):
                rc = self.dl.main([
                    "--srx", "SRX9001",
                    "--records-json", str(records),
                    "--outdir", str(outdir / "data" / "fastq_raw"),
                    "--report", str(report_path),
                    "--allow-sra-fallback",
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(report_path.exists())

            report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(report["experiment_accession"], "SRX9001")
        self.assertEqual(report["n_runs"], 2)
        self.assertEqual(report["n_ok"], 2)
        self.assertEqual(report["n_failed"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
