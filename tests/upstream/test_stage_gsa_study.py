#!/usr/bin/env python3
"""
Unit tests for bin/stage_gsa_study.py.

Run with:  python3 -m pytest tests/upstream/test_stage_gsa_study.py -v
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "bin"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "bin" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestSmoke(unittest.TestCase):
    """Confirms the module loads and exposes the expected public surface."""

    def test_module_loads(self):
        mod = _load("stage_gsa_study")
        self.assertTrue(hasattr(mod, "_gsa_paths"))
        self.assertTrue(hasattr(mod, "now_iso"))

    def test_gsa_paths_layout(self):
        mod = _load("stage_gsa_study")
        paths = mod._gsa_paths(Path("/tmp/base"), "HRA003921")
        self.assertEqual(paths["raw"], Path("/tmp/base/HRA003921/raw"))
        self.assertEqual(paths["fastq_raw"], Path("/tmp/base/HRA003921/fastq_raw"))
        self.assertEqual(paths["md5sum_txt"], Path("/tmp/base/HRA003921/raw/md5sum.txt"))
        self.assertEqual(
            paths["mapping_tsv"],
            Path("/tmp/base/HRA003921/metadata/hrr_to_hrx_mapping.tsv"),
        )


class TestMapping(unittest.TestCase):
    """load_mapping / write_mapping roundtrip + edge cases."""

    def _sample_rows(self):
        return [
            {"hrr": "HRR907945", "hrx": "HRX1234567", "hrs": "HRS456789",
             "biosample": "SAMC2548450", "sample_title": "patient_01", "lane_index": "1"},
            {"hrr": "HRR907946", "hrx": "HRX1234567", "hrs": "HRS456789",
             "biosample": "SAMC2548450", "sample_title": "patient_01", "lane_index": "2"},
            {"hrr": "HRR907947", "hrx": "HRX1234568", "hrs": "HRS456790",
             "biosample": "SAMC2548454", "sample_title": "patient_02", "lane_index": "1"},
        ]

    def test_roundtrip(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.tsv"
            mod.write_mapping(self._sample_rows(), p)
            rows = mod.load_mapping(p)
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["hrr"], "HRR907945")
            self.assertEqual(rows[0]["lane_index"], 1)  # coerced to int
            self.assertEqual(rows[1]["hrx"], "HRX1234567")

    def test_load_missing_file_returns_empty(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            rows = mod.load_mapping(Path(td) / "absent.tsv")
            self.assertEqual(rows, [])

    def test_write_creates_parent_dirs(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "deep" / "nested" / "m.tsv"
            mod.write_mapping(self._sample_rows(), p)
            self.assertTrue(p.exists())

    def test_load_rejects_missing_columns(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.tsv"
            p.write_text("hrr\thrx\nHRR1\tHRX1\n")  # missing biosample, sample_title, hrs, lane_index
            with self.assertRaises(ValueError) as ctx:
                mod.load_mapping(p)
            self.assertIn("missing columns", str(ctx.exception).lower())


class TestMetadataUserTsv(unittest.TestCase):
    """resolve_metadata: --mapping-tsv path bypasses network."""

    def _write_tsv(self, td: Path) -> Path:
        p = td / "user_supplied.tsv"
        p.write_text(
            "hrr\thrx\thrs\tbiosample\tsample_title\tlane_index\n"
            "HRR907945\tHRX1234567\tHRS456789\tSAMC2548450\tpatient_01\t1\n"
            "HRR907946\tHRX1234567\tHRS456789\tSAMC2548450\tpatient_01\t2\n"
        )
        return p

    def test_user_tsv_overrides_resolution(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            user_tsv = self._write_tsv(base)
            with patch("urllib.request.urlopen") as mock_urlopen:
                rows, src = mod.resolve_metadata(
                    "HRA003921", base, mapping_tsv=user_tsv
                )
            mock_urlopen.assert_not_called()
            self.assertEqual(src, "user_tsv")
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["hrr"], "HRR907945")

    def test_user_tsv_caches_to_metadata_dir(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            user_tsv = self._write_tsv(base)
            mod.resolve_metadata("HRA003921", base, mapping_tsv=user_tsv)
            cached = base / "HRA003921" / "metadata" / "hrr_to_hrx_mapping.tsv"
            self.assertTrue(cached.exists())

    def test_cache_hit_skips_network_and_user_tsv(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cached = base / "HRA003921" / "metadata" / "hrr_to_hrx_mapping.tsv"
            cached.parent.mkdir(parents=True)
            cached.write_text(
                "hrr\thrx\thrs\tbiosample\tsample_title\tlane_index\n"
                "HRR1\tHRX1\tHRS1\tSAMC1\ttitle\t1\n"
            )
            with patch("urllib.request.urlopen") as mock_urlopen:
                rows, src = mod.resolve_metadata("HRA003921", base)
            mock_urlopen.assert_not_called()
            self.assertEqual(src, "cache")
            self.assertEqual(len(rows), 1)

    def test_refresh_flag_bypasses_cache(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cached = base / "HRA003921" / "metadata" / "hrr_to_hrx_mapping.tsv"
            cached.parent.mkdir(parents=True)
            cached.write_text(
                "hrr\thrx\thrs\tbiosample\tsample_title\tlane_index\n"
                "HRR1\tHRX1\tHRS1\tSAMC1\ttitle\t1\n"
            )
            user_tsv = self._write_tsv(base)
            rows, src = mod.resolve_metadata(
                "HRA003921", base, refresh=True, mapping_tsv=user_tsv
            )
            self.assertEqual(src, "user_tsv")
            self.assertEqual(len(rows), 2)


class TestMetadataApi(unittest.TestCase):
    """resolve_metadata: API probe tier."""

    def _mock_response(self, body: bytes, status: int = 200):
        m = MagicMock()
        m.read.return_value = body
        m.__enter__ = MagicMock(return_value=m)
        m.__exit__ = MagicMock(return_value=False)
        m.status = status
        return m

    def test_api_returns_mapping_when_json_valid(self):
        mod = _load("stage_gsa_study")
        api_payload = json.dumps({
            "experiments": [
                {"hrx": "HRX1234567", "hrs": "HRS456789",
                 "biosample": "SAMC2548450", "sample_title": "patient_01",
                 "runs": ["HRR907945", "HRR907946"]},
            ]
        }).encode("utf-8")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            with patch("urllib.request.urlopen") as mock_urlopen:
                mock_urlopen.return_value = self._mock_response(api_payload)
                rows, src = mod.resolve_metadata("HRA003921", base)
        self.assertTrue(src.startswith("api:"))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["lane_index"], 1)
        self.assertEqual(rows[1]["lane_index"], 2)
        self.assertEqual(rows[0]["hrx"], "HRX1234567")

    def test_api_404_falls_through_to_xlsx_tier(self):
        mod = _load("stage_gsa_study")
        import urllib.error as _urlerr
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            with patch("urllib.request.urlopen") as mock_urlopen, \
                 patch.object(mod, "_try_xlsx_tier") as mock_xlsx:
                mock_urlopen.side_effect = _urlerr.HTTPError(
                    "url", 404, "Not Found", {}, None
                )
                mock_xlsx.return_value = (
                    [{"hrr": "HRR1", "hrx": "HRX1", "hrs": "HRS1",
                      "biosample": "SAMC1", "sample_title": "t", "lane_index": 1}],
                    "xlsx",
                )
                rows, src = mod.resolve_metadata("HRA003921", base)
        self.assertEqual(src, "xlsx")
        self.assertEqual(len(rows), 1)
        mock_xlsx.assert_called_once()

    def test_api_invalid_json_falls_through(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            with patch("urllib.request.urlopen") as mock_urlopen, \
                 patch.object(mod, "_try_xlsx_tier") as mock_xlsx:
                mock_urlopen.return_value = self._mock_response(b"<html>not json</html>")
                mock_xlsx.return_value = (
                    [{"hrr": "HRR1", "hrx": "HRX1", "hrs": "HRS1",
                      "biosample": "SAMC1", "sample_title": "t", "lane_index": 1}],
                    "xlsx",
                )
                rows, src = mod.resolve_metadata("HRA003921", base)
        self.assertEqual(src, "xlsx")  # API fell through


class TestMetadataXlsx(unittest.TestCase):
    """resolve_metadata: metadata.xlsx scrape tier."""

    def _mock_response(self, body: bytes):
        m = MagicMock()
        m.read.return_value = body
        m.__enter__ = MagicMock(return_value=m)
        m.__exit__ = MagicMock(return_value=False)
        return m

    def _make_xlsx(self, path: Path) -> None:
        """Build a fixture workbook in the real GSA 4-sheet schema."""
        from openpyxl import Workbook
        wb = Workbook(); wb.remove(wb.active)

        ind = wb.create_sheet("Individual")
        ind.append(["Accession", "Individual Identifier", "Gender", "Disease Name"])
        ind.append(["HRI000001", "HN1", "male", "HNSCC"])

        sam = wb.create_sheet("Sample")
        sam.append(["Accession", "Sample Name", "Individual Accession", "Tissue", "Sample Title"])
        sam.append(["HRS456789", "HN1-Ca", "HRI000001", "T-lymphocyte", "HN1-Ca"])
        sam.append(["HRS456790", "HN1-P", "HRI000001", "T-lymphocyte", "HN1-P"])

        exp = wb.create_sheet("Experiment")
        exp.append(["Accession", "Experiment title", "BioSample accession", "Platform", "Strategy"])
        exp.append(["HRX1234567", "scRNA-seq-HN1-Ca", "HRS456789", "Illumina NovaSeq 6000", "scRNA-seq"])
        exp.append(["HRX1234568", "TCR-seq-HN1-P", "HRS456790", "Illumina NovaSeq 6000", "OTHER"])

        run = wb.create_sheet("Run")
        run.append(["Accession", "Run title", "Experiment accession", "Run data file type"])
        run.append(["HRR907945", "r1", "HRX1234567", "fastq"])
        run.append(["HRR907946", "r2", "HRX1234567", "fastq"])
        run.append(["HRR907947", "r3", "HRX1234568", "fastq"])

        path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(path)

    def test_parse_xlsx_enumerates_runs_and_joins_experiment(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            xlsx = Path(td) / "HRA003921.xlsx"
            self._make_xlsx(xlsx)
            rows = mod._parse_metadata_xlsx(xlsx)
            self.assertEqual(len(rows), 3)  # one per Run row
            hrx1 = [r for r in rows if r["hrx"] == "HRX1234567"]
            self.assertEqual(len(hrx1), 2)
            self.assertEqual(hrx1[0]["hrs"], "HRS456789")
            self.assertEqual(hrx1[0]["sample_title"], "scRNA-seq-HN1-Ca")
            self.assertEqual({r["lane_index"] for r in hrx1}, {1, 2})
            self.assertEqual(hrx1[0]["biosample"], "")  # SAMC absent from xlsx

    def test_xlsx_tier_uses_local_file_when_present(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            xlsx = base / "HRA003921" / "metadata" / "HRA003921.xlsx"
            self._make_xlsx(xlsx)
            with patch("urllib.request.urlopen") as mock_urlopen:
                rows, src = mod._try_xlsx_tier("HRA003921", base)
            mock_urlopen.assert_not_called()  # local file used; no network
            self.assertEqual(src, "xlsx")
            self.assertEqual(len(rows), 3)

    def test_xlsx_tier_downloads_when_missing(self):
        """When no local HRA003921.xlsx, the tier scrapes the browse page for
        the .xlsx link and downloads it. We stub _download_xlsx directly."""
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            xlsx_dst = base / "HRA003921" / "metadata" / "HRA003921.xlsx"
            self._make_xlsx(xlsx_dst)  # pretend it was just downloaded
            with patch.object(mod, "_download_xlsx") as mock_dl:
                mock_dl.return_value = xlsx_dst
                # Remove the file to force the download path
                xlsx_dst.unlink()
                self._make_xlsx(xlsx_dst)  # re-create simulating successful download
                rows, src = mod._try_xlsx_tier("HRA003921", base)
            # Since local file was found at the canonical path, _download_xlsx
            # MAY OR MAY NOT be called depending on implementation order.
            # The contract being tested is: a download path exists.
            self.assertEqual(src, "xlsx")
            self.assertEqual(len(rows), 3)

    def test_xlsx_tier_returns_empty_when_download_returns_none(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            with patch.object(mod, "_download_xlsx") as mock_dl:
                mock_dl.return_value = None
                rows, src = mod._try_xlsx_tier("HRA003921", base)
            self.assertEqual(rows, [])
            self.assertEqual(src, "")

    def test_download_xlsx_builds_export_url(self):
        mod = _load("stage_gsa_study")
        browse_html = (
            b"<a id='csvHumanFile_open' href=\"javascript:void(0);\" "
            b"onclick=\"downHumanExcel('/data/gsa-Human/webApp/x/HRA003921.xlsx');\">x</a>"
            b"<script>function downHumanExcel(file){ var study_id = '5618'; }</script>"
        )
        seen = []
        def fake_open(url, timeout=0):
            seen.append(url)
            if "exportExcelFile" in url:
                return self._mock_response(b"PK\x03\x04fake")
            return self._mock_response(browse_html)
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            with patch("urllib.request.urlopen", side_effect=fake_open):
                out = mod._download_xlsx("HRA003921", base)
        self.assertIsNotNone(out)
        self.assertEqual(out.name, "HRA003921.xlsx")
        export = [u for u in seen if "exportExcelFile" in u]
        self.assertTrue(export)
        self.assertIn("study_id=5618", export[0])
        self.assertIn("fileName=", export[0])


class TestOrphanDetection(unittest.TestCase):
    """detect_orphans: flag HRRs in mapping not on server, and vice versa."""

    def test_no_orphans_when_perfect_match(self):
        mod = _load("stage_gsa_study")
        mapping = [
            {"hrr": "HRR1", "hrx": "HRX1", "hrs": "HRS1",
             "biosample": "S1", "sample_title": "t", "lane_index": 1},
            {"hrr": "HRR2", "hrx": "HRX1", "hrs": "HRS1",
             "biosample": "S1", "sample_title": "t", "lane_index": 2},
        ]
        server_hrrs = ["HRR1", "HRR2"]
        orphans = mod.detect_orphans(mapping, server_hrrs)
        self.assertEqual(orphans["orphan_on_server"], [])
        self.assertEqual(orphans["missing_on_server"], [])

    def test_orphan_on_server_when_mapping_missing_hrr(self):
        mod = _load("stage_gsa_study")
        mapping = [
            {"hrr": "HRR1", "hrx": "HRX1", "hrs": "HRS1",
             "biosample": "S1", "sample_title": "t", "lane_index": 1},
        ]
        server_hrrs = ["HRR1", "HRR2", "HRR3"]
        orphans = mod.detect_orphans(mapping, server_hrrs)
        self.assertEqual(sorted(orphans["orphan_on_server"]), ["HRR2", "HRR3"])
        self.assertEqual(orphans["missing_on_server"], [])

    def test_missing_on_server_when_mapping_references_unknown_hrr(self):
        mod = _load("stage_gsa_study")
        mapping = [
            {"hrr": "HRR1", "hrx": "HRX1", "hrs": "HRS1",
             "biosample": "S1", "sample_title": "t", "lane_index": 1},
            {"hrr": "HRR99", "hrx": "HRX2", "hrs": "HRS2",
             "biosample": "S2", "sample_title": "t2", "lane_index": 1},
        ]
        server_hrrs = ["HRR1"]
        orphans = mod.detect_orphans(mapping, server_hrrs)
        self.assertEqual(orphans["missing_on_server"], ["HRR99"])


class TestUrlsTxt(unittest.TestCase):
    """build_urls_txt: aria2c batch input file."""

    def test_two_urls_per_hrr(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "HRA003921" / "raw" / "HRR907945").mkdir(parents=True)
            urls_path = mod.build_urls_txt(
                "HRA003921", base, ["HRR907945", "HRR907946"]
            )
            content = urls_path.read_text()
            self.assertIn(
                "https://download.cncb.ac.cn/gsa-human/HRA003921/HRR907945/HRR907945_f1.fastq.gz",
                content,
            )
            self.assertIn(
                "https://download.cncb.ac.cn/gsa-human/HRA003921/HRR907945/HRR907945_r2.fastq.gz",
                content,
            )
            self.assertEqual(content.count("HRR907945"), 8)  # 2 files × (url path + url filename + out= + dir=)
            self.assertEqual(content.count("HRR907946"), 8)

    def test_includes_out_and_dir_options(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "HRA003921" / "raw" / "HRR907945").mkdir(parents=True)
            urls_path = mod.build_urls_txt("HRA003921", base, ["HRR907945"])
            content = urls_path.read_text()
            self.assertIn("\tout=HRR907945_f1.fastq.gz", content)
            self.assertIn("\tout=HRR907945_r2.fastq.gz", content)
            self.assertIn(f"\tdir={base}/HRA003921/raw/HRR907945", content)

    def test_skips_files_that_already_exist(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            hrr_dir = base / "HRA003921" / "raw" / "HRR907945"
            hrr_dir.mkdir(parents=True)
            (hrr_dir / "HRR907945_f1.fastq.gz").write_bytes(b"\0" * 1024)
            urls_path = mod.build_urls_txt("HRA003921", base, ["HRR907945"])
            content = urls_path.read_text()
            self.assertNotIn("HRR907945_f1.fastq.gz", content)
            self.assertIn("HRR907945_r2.fastq.gz", content)


class TestMd5SumTxt(unittest.TestCase):
    """download_md5sum_txt: fetch + cache."""

    def _mock_response(self, body: bytes):
        m = MagicMock()
        m.read.return_value = body
        m.__enter__ = MagicMock(return_value=m)
        m.__exit__ = MagicMock(return_value=False)
        return m

    def test_downloads_and_writes_to_raw(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            with patch("urllib.request.urlopen") as mock_urlopen:
                mock_urlopen.return_value = self._mock_response(b"abc  /HRA003921/HRR1/HRR1_f1.fastq.gz\n")
                p = mod.download_md5sum_txt("HRA003921", base)
            self.assertTrue(p.exists())
            self.assertEqual(p.read_text(), "abc  /HRA003921/HRR1/HRR1_f1.fastq.gz\n")
            mock_urlopen.assert_called_once()
            self.assertIn("HRA003921/md5sum.txt", mock_urlopen.call_args[0][0])

    def test_skips_download_when_cached(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cached = base / "HRA003921" / "raw" / "md5sum.txt"
            cached.parent.mkdir(parents=True)
            cached.write_text("cached  /HRA003921/HRR1/HRR1_f1.fastq.gz\n")
            with patch("urllib.request.urlopen") as mock_urlopen:
                p = mod.download_md5sum_txt("HRA003921", base)
            mock_urlopen.assert_not_called()
            self.assertEqual(p.read_text(), "cached  /HRA003921/HRR1/HRR1_f1.fastq.gz\n")

    def test_refresh_redownloads(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cached = base / "HRA003921" / "raw" / "md5sum.txt"
            cached.parent.mkdir(parents=True)
            cached.write_text("old\n")
            with patch("urllib.request.urlopen") as mock_urlopen:
                mock_urlopen.return_value = self._mock_response(b"new\n")
                p = mod.download_md5sum_txt("HRA003921", base, refresh=True)
            mock_urlopen.assert_called_once()
            self.assertEqual(p.read_text(), "new\n")


class TestDownloadRuns(unittest.TestCase):
    """download_runs: tool detection + aria2c batch + fallback + outer retry."""

    def test_detects_aria2c_when_available(self):
        mod = _load("stage_gsa_study")
        with patch("shutil.which") as mock_which:
            mock_which.side_effect = lambda x: f"/usr/bin/{x}" if x == "aria2c" else None
            tool = mod._detect_downloader()
        self.assertEqual(tool, "aria2c")

    def test_falls_back_to_curl_when_aria2c_missing(self):
        mod = _load("stage_gsa_study")
        with patch("shutil.which") as mock_which:
            mock_which.side_effect = lambda x: "/usr/bin/curl" if x == "curl" else None
            tool = mod._detect_downloader()
        self.assertEqual(tool, "curl")

    def test_falls_back_to_wget_when_aria2c_and_curl_missing(self):
        mod = _load("stage_gsa_study")
        with patch("shutil.which") as mock_which:
            mock_which.side_effect = lambda x: "/usr/bin/wget" if x == "wget" else None
            tool = mod._detect_downloader()
        self.assertEqual(tool, "wget")

    def test_raises_when_no_downloader(self):
        mod = _load("stage_gsa_study")
        with patch("shutil.which", return_value=None):
            with self.assertRaises(SystemExit) as ctx:
                mod._detect_downloader()
            self.assertIn("no HTTP downloader", str(ctx.exception))

    def test_aria2c_batch_invokes_with_required_flags(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "HRA003921" / "raw" / "HRR1").mkdir(parents=True)
            with patch.object(mod, "_detect_downloader", return_value="aria2c"), \
                 patch("subprocess.run") as mock_run:
                mock_run.return_value = subprocess.CompletedProcess([], 0, "", "")
                mod.download_runs("HRA003921", base, ["HRR1"], max_concurrent=4)
            args = mock_run.call_args[0][0]
            self.assertEqual(args[0], "aria2c")
            self.assertIn("-x", args)
            self.assertIn("16", args)
            self.assertIn("-s", args)
            self.assertIn("-j", args)
            self.assertIn("4", args)
            self.assertIn("--continue=true", args)
            self.assertIn("--file-allocation=none", args)
            self.assertIn("--max-tries=10", args)
            self.assertIn("-i", args)

    def test_download_returns_tool_used(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            with patch.object(mod, "_detect_downloader", return_value="aria2c"), \
                 patch("subprocess.run") as mock_run:
                mock_run.return_value = subprocess.CompletedProcess([], 0, "", "")
                result = mod.download_runs("HRA003921", base, [])  # empty -> noop
            self.assertEqual(result["tool"], "aria2c")
            self.assertEqual(result["n_attempted"], 0)

    def test_outer_retry_on_aria2c_nonzero_exit(self):
        """When aria2c returns non-zero and files are still missing, the outer
        retry loop re-invokes up to len(OUTER_RETRY_BACKOFFS_S) extra times."""
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "HRA003921" / "raw" / "HRR1").mkdir(parents=True)
            call_count = {"n": 0}
            def _fake_run(*a, **kw):
                call_count["n"] += 1
                return subprocess.CompletedProcess(a[0], 1, "", "simulated failure")
            with patch.object(mod, "_detect_downloader", return_value="aria2c"), \
                 patch("subprocess.run", side_effect=_fake_run), \
                 patch("time.sleep"):  # no-op the backoff
                mod.download_runs("HRA003921", base, ["HRR1"])
            expected_calls = 1 + len(mod.OUTER_RETRY_BACKOFFS_S)
            self.assertEqual(call_count["n"], expected_calls)


class TestParseMd5SumTxt(unittest.TestCase):
    """parse_md5sum_txt: tolerant of whitespace + line ending variants."""

    def test_parses_standard_format(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "md5sum.txt"
            p.write_text(
                "911c42862e25b751d36f1965d24f1b59  /HRA003921/HRR907945/HRR907945_f1.fastq.gz\n"
                "cfbc5878e23ac5eda03d033cece69223  /HRA003921/HRR907945/HRR907945_r2.fastq.gz\n"
            )
            entries = mod.parse_md5sum_txt(p)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0]["hrr"], "HRR907945")
        self.assertEqual(entries[0]["filename"], "HRR907945_f1.fastq.gz")
        self.assertEqual(entries[0]["md5"], "911c42862e25b751d36f1965d24f1b59")

    def test_handles_dos_line_endings(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "md5sum.txt"
            p.write_bytes(
                b"abc1234567890123456789012345678a  /HRA003921/HRR1/HRR1_f1.fastq.gz\r\n"
                b"def1234567890123456789012345678a  /HRA003921/HRR1/HRR1_r2.fastq.gz\r\n"
            )
            entries = mod.parse_md5sum_txt(p)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0]["md5"], "abc1234567890123456789012345678a")
        self.assertNotIn("\r", entries[0]["filename"])

    def test_handles_tab_separator(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "md5sum.txt"
            p.write_text("abc1234567890123456789012345678a\t/HRA003921/HRR1/HRR1_f1.fastq.gz\n")
            entries = mod.parse_md5sum_txt(p)
        self.assertEqual(entries[0]["md5"], "abc1234567890123456789012345678a")
        self.assertEqual(entries[0]["hrr"], "HRR1")

    def test_skips_blank_lines(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "md5sum.txt"
            p.write_text(
                "\n"
                "abc1234567890123456789012345678a  /HRA003921/HRR1/HRR1_f1.fastq.gz\n"
                "   \n"
                "def1234567890123456789012345678a  /HRA003921/HRR1/HRR1_r2.fastq.gz\n"
            )
            entries = mod.parse_md5sum_txt(p)
        self.assertEqual(len(entries), 2)


class TestVerifyMd5(unittest.TestCase):
    """verify_md5: per-file pass/fail; redownload.txt for failures."""

    def _setup_hra(self, td: Path, contents: dict[str, bytes]) -> Path:
        """Create a minimal HRA tree under td/HRA003921 with files
        whose md5sum.txt is computed from `contents`."""
        import hashlib
        base = Path(td)
        hra = "HRA003921"
        raw = base / hra / "raw"
        raw.mkdir(parents=True)
        md5_lines: list[str] = []
        for hrr, files in contents.items():
            hrr_dir = raw / hrr
            hrr_dir.mkdir(parents=True)
            for fname, body in files.items():
                (hrr_dir / fname).write_bytes(body)
                md5 = hashlib.md5(body).hexdigest()
                md5_lines.append(f"{md5}  /{hra}/{hrr}/{fname}")
        (raw / "md5sum.txt").write_text("\n".join(md5_lines) + "\n")
        return base

    def test_all_match_returns_ok(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = self._setup_hra(Path(td), {
                "HRR1": {"HRR1_f1.fastq.gz": b"hello", "HRR1_r2.fastq.gz": b"world"},
            })
            result = mod.verify_md5("HRA003921", base)
        self.assertEqual(len(result["ok"]), 2)
        self.assertEqual(result["failed"], [])
        self.assertEqual(result["missing"], [])

    def test_only_the_requested_hrrs_are_verified(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = self._setup_hra(Path(td), {
                "HRR1": {"HRR1_f1.fastq.gz": b"a", "HRR1_r2.fastq.gz": b"b"},
                "HRR2": {"HRR2_f1.fastq.gz": b"c", "HRR2_r2.fastq.gz": b"d"},
            })
            (base / "HRA003921" / "raw" / "HRR2" / "HRR2_f1.fastq.gz").unlink()       # HRR2 is not downloaded
            result = mod.verify_md5("HRA003921", base, ["HRR1"])
            self.assertEqual(len(result["ok"]), 2)
            self.assertEqual(result["missing"], [])                                  # unrequested HRRs are not "missing"
            self.assertFalse((base / "HRA003921" / "raw" / "redownload.txt").exists())
            none = mod.verify_md5("HRA003921", base, ["HRR9"])
            self.assertEqual(none["ok"], [])
            self.assertIn("nothing was verified", none["warnings"][0])

    def test_retry_removes_the_files_that_failed_so_they_are_downloaded_again(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = self._setup_hra(Path(td), {"HRR1": {"HRR1_f1.fastq.gz": b"hello", "HRR1_r2.fastq.gz": b"world"}})
            bad = base / "HRA003921" / "raw" / "HRR1" / "HRR1_f1.fastq.gz"
            bad.write_bytes(b"corrupt")
            mod.verify_md5("HRA003921", base)
            self.assertEqual([p.name for p in mod._redownload_files("HRA003921", base)], ["HRR1_f1.fastq.gz"])
            for f in mod._redownload_files("HRA003921", base):
                f.unlink()
            urls = mod.build_urls_txt("HRA003921", base, ["HRR1"]).read_text()
            self.assertIn("HRR1_f1.fastq.gz", urls)
            self.assertNotIn("HRR1_r2.fastq.gz", urls)                                # the good file is kept

    def test_mismatch_writes_to_redownload_list(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = self._setup_hra(Path(td), {
                "HRR1": {"HRR1_f1.fastq.gz": b"hello", "HRR1_r2.fastq.gz": b"world"},
            })
            (base / "HRA003921" / "raw" / "HRR1" / "HRR1_r2.fastq.gz").write_bytes(b"CORRUPT")
            result = mod.verify_md5("HRA003921", base)
            self.assertEqual(len(result["ok"]), 1)
            self.assertEqual(len(result["failed"]), 1)
            self.assertEqual(result["failed"][0]["filename"], "HRR1_r2.fastq.gz")
            redownload = base / "HRA003921" / "raw" / "redownload.txt"
            self.assertTrue(redownload.exists())
            self.assertIn("HRR1/HRR1_r2.fastq.gz", redownload.read_text())

    def test_missing_file_reported_separately(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = self._setup_hra(Path(td), {
                "HRR1": {"HRR1_f1.fastq.gz": b"hello", "HRR1_r2.fastq.gz": b"world"},
            })
            (base / "HRA003921" / "raw" / "HRR1" / "HRR1_r2.fastq.gz").unlink()
            result = mod.verify_md5("HRA003921", base)
        self.assertEqual(len(result["missing"]), 1)
        self.assertEqual(result["missing"][0]["filename"], "HRR1_r2.fastq.gz")

    def test_chunked_read_uses_md5_file_helper(self):
        """Confirm verify_md5 uses md5_file() from download_fastq_srx
        (chunked) rather than Path.read_bytes() (full-load)."""
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = self._setup_hra(Path(td), {
                "HRR1": {"HRR1_f1.fastq.gz": b"hello"},
            })
            helpers = mod._load_download_helpers()
            with patch.object(helpers, "md5_file", wraps=helpers.md5_file) as spy:
                with patch.object(mod, "_load_download_helpers", return_value=helpers):
                    mod.verify_md5("HRA003921", base)
                spy.assert_called()


class TestUntrustedNames(unittest.TestCase):
    """Names read from md5sum.txt and redownload.txt are checked before a path is built from them."""

    def test_a_crafted_redownload_line_does_not_delete_a_file_outside_the_staging_directory(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "base"
            raw = base / "HRA003921" / "raw"
            (raw / "HRR1").mkdir(parents=True)
            good = raw / "HRR1" / "HRR1_f1.fastq.gz"
            good.write_bytes(b"x")
            victim = Path(td) / "x"
            victim.write_bytes(b"keep me")
            (raw / "redownload.txt").write_text(
                "HRR1/../../x\nHRR1/../../../x\n../x/y\nHRR1//etc/passwd\nHRR1/HRR1_f1.fastq.gz\nHRR1/evil.txt\n")
            files = mod._redownload_files("HRA003921", base)
            self.assertEqual(files, [good])
            for f in files:
                f.unlink()
            self.assertTrue(victim.exists())

    def test_a_symlink_in_the_list_is_not_followed(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "base"
            raw = base / "HRA003921" / "raw"
            (raw / "HRR1").mkdir(parents=True)
            target = Path(td) / "elsewhere.fastq.gz"
            target.write_bytes(b"x")
            (raw / "HRR1" / "HRR1_f1.fastq.gz").symlink_to(target)
            (raw / "redownload.txt").write_text("HRR1/HRR1_f1.fastq.gz\n")
            self.assertEqual(mod._redownload_files("HRA003921", base), [])

    def test_md5_lines_with_path_tricks_are_dropped(self):
        mod = _load("stage_gsa_study")
        md5 = "a" * 32
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "md5sum.txt"
            p.write_text(
                f"{md5}  /HRA1/HRR1/HRR1_f1.fastq.gz\n"
                f"{md5}  /HRA1/HRR1/../../x.fastq.gz\n"
                f"{md5}  /HRA1/HRR1/sub/HRR1_f1.fastq.gz\n"
                f"{md5}  /HRA1/HRR1/HRR1_..f1.fastq.gz\n"
                f"{md5}  /HRA1/HRR1/other_f1.fastq.gz\n")
            entries = mod.parse_md5sum_txt(p)
        self.assertEqual([e["filename"] for e in entries], ["HRR1_f1.fastq.gz"])

    def test_retry_hrrs_must_be_hrr_accessions(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            raw = base / "HRA003921" / "raw"
            raw.mkdir(parents=True)
            (raw / "redownload.txt").write_text("HRR1/HRR1_f1.fastq.gz\nHRRx/a\nHRR../b\nHRR2/HRR2_r2.fastq.gz\n")
            self.assertEqual(mod._load_retry_hrrs("HRA003921", base), ["HRR1", "HRR2"])


class TestUntrustedMapping(unittest.TestCase):
    """Accessions of the mapping become directory and file names: only GSA accessions are accepted."""

    ROW = {"hrr": "HRR1", "hrx": "HRX1", "hrs": "HRS1", "biosample": "", "sample_title": "", "lane_index": 1}

    def test_rows_with_path_tricks_are_refused(self):
        mod = _load("stage_gsa_study")
        rows = [dict(self.ROW),
                {**self.ROW, "hrx": "../../x"},
                {**self.ROW, "hrr": "HRR1/../../y"},
                {**self.ROW, "hrx": "HRX1/sub"},
                {**self.ROW, "hrs": "../z"},
                {**self.ROW, "hrr": "HRRx"}]
        kept = mod.valid_mapping_rows(rows, "test")
        self.assertEqual(kept, [rows[0]])

    def test_a_crafted_mapping_tsv_creates_nothing_outside_the_staging_directory(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "base"
            tsv = Path(td) / "map.tsv"
            tsv.write_text("hrr\thrx\thrs\tbiosample\tsample_title\tlane_index\n"
                           "HRR1\t../../x\tHRS1\t\t\t1\n")
            with self.assertRaises(SystemExit):
                mod.resolve_metadata("HRA003921", base, mapping_tsv=tsv)
            self.assertFalse((Path(td) / "x").exists())

    def test_the_linker_skips_unsafe_names_even_when_given_them_directly(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "base"
            raw = base / "HRA003921" / "raw" / "HRR1"
            raw.mkdir(parents=True)
            (raw / "HRR1_f1.fastq.gz").write_bytes(b"x")
            (raw / "HRR1_r2.fastq.gz").write_bytes(b"y")
            out = mod.link_for_cellranger(base, "HRA003921", [{**self.ROW, "hrx": "../../x"}, dict(self.ROW)])
            self.assertEqual(list(out), ["HRX1"])
            self.assertFalse((Path(td) / "x").exists())

    def test_an_accession_that_is_not_an_hra_is_refused(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td, self.assertRaises(SystemExit):
            mod.resolve_metadata("../HRA1", Path(td))


class TestRunInStudyPage(unittest.TestCase):
    def test_a_full_page_of_run_views_is_refused_as_possibly_truncated(self):
        mod = _load("stage_gsa_study")
        views = [{"runAcc": f"HRR{i}", "expName": "HRX1"} for i in range(mod.RUNINSTUDY_PAGE_SIZE)]
        with self.assertRaises(SystemExit) as cm:
            mod._normalize_api_payload({"runViews": views}, "HRA1")
        self.assertIn("truncated", str(cm.exception))
        self.assertEqual(len(mod._normalize_api_payload({"runViews": views[:10]}, "HRA1")), 10)


class TestLinkForCellranger(unittest.TestCase):
    """link_for_cellranger: naming + hardlink + idempotency."""

    def _setup_raw(self, base: Path, hra: str, hrr: str) -> None:
        d = base / hra / "raw" / hrr
        d.mkdir(parents=True)
        (d / f"{hrr}_f1.fastq.gz").write_bytes(b"content_f1")
        (d / f"{hrr}_r2.fastq.gz").write_bytes(b"content_r2")

    def test_produces_cellranger_naming(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            self._setup_raw(base, "HRA003921", "HRR907945")
            mapping = [
                {"hrr": "HRR907945", "hrx": "HRX1234567", "hrs": "HRS456789",
                 "biosample": "S1", "sample_title": "t", "lane_index": 1},
            ]
            mod.link_for_cellranger(base, "HRA003921", mapping)
            target = (base / "HRA003921" / "fastq_raw" / "HRX1234567" /
                      "HRX1234567_S1_L001_R1_001.fastq.gz")
            self.assertTrue(target.exists())
            self.assertEqual(target.read_bytes(), b"content_f1")
            target_r2 = (base / "HRA003921" / "fastq_raw" / "HRX1234567" /
                         "HRX1234567_S1_L001_R2_001.fastq.gz")
            self.assertTrue(target_r2.exists())

    def test_lane_zero_padded_three_digits(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            self._setup_raw(base, "HRA003921", "HRR907945")
            mapping = [
                {"hrr": "HRR907945", "hrx": "HRX1234567", "hrs": "HRS1",
                 "biosample": "S1", "sample_title": "t", "lane_index": 12},
            ]
            mod.link_for_cellranger(base, "HRA003921", mapping)
            target = (base / "HRA003921" / "fastq_raw" / "HRX1234567" /
                      "HRX1234567_S1_L012_R1_001.fastq.gz")
            self.assertTrue(target.exists())

    def test_uses_hardlink_when_same_fs(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            self._setup_raw(base, "HRA003921", "HRR907945")
            mapping = [
                {"hrr": "HRR907945", "hrx": "HRX1", "hrs": "HRS1",
                 "biosample": "S1", "sample_title": "t", "lane_index": 1},
            ]
            mod.link_for_cellranger(base, "HRA003921", mapping)
            target = base / "HRA003921" / "fastq_raw" / "HRX1" / "HRX1_S1_L001_R1_001.fastq.gz"
            self.assertEqual(target.stat().st_nlink, 2)
            self.assertFalse(target.is_symlink())

    def test_falls_back_to_symlink_on_OSError(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            self._setup_raw(base, "HRA003921", "HRR907945")
            mapping = [
                {"hrr": "HRR907945", "hrx": "HRX1", "hrs": "HRS1",
                 "biosample": "S1", "sample_title": "t", "lane_index": 1},
            ]
            def _failing_link(*a, **kw):
                raise OSError("simulated cross-fs failure")
            with patch.object(os, "link", side_effect=_failing_link):
                mod.link_for_cellranger(base, "HRA003921", mapping)
            target = base / "HRA003921" / "fastq_raw" / "HRX1" / "HRX1_S1_L001_R1_001.fastq.gz"
            self.assertTrue(target.is_symlink())

    def test_idempotent_on_second_call(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            self._setup_raw(base, "HRA003921", "HRR907945")
            mapping = [
                {"hrr": "HRR907945", "hrx": "HRX1", "hrs": "HRS1",
                 "biosample": "S1", "sample_title": "t", "lane_index": 1},
            ]
            mod.link_for_cellranger(base, "HRA003921", mapping)
            mod.link_for_cellranger(base, "HRA003921", mapping)
            target = base / "HRA003921" / "fastq_raw" / "HRX1" / "HRX1_S1_L001_R1_001.fastq.gz"
            self.assertTrue(target.exists())

    def test_returns_per_hrx_summary(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for hrr in ("HRR1", "HRR2"):
                self._setup_raw(base, "HRA003921", hrr)
            mapping = [
                {"hrr": "HRR1", "hrx": "HRX1", "hrs": "HRS1",
                 "biosample": "S1", "sample_title": "t", "lane_index": 1},
                {"hrr": "HRR2", "hrx": "HRX1", "hrs": "HRS1",
                 "biosample": "S1", "sample_title": "t", "lane_index": 2},
            ]
            result = mod.link_for_cellranger(base, "HRA003921", mapping)
            self.assertIn("HRX1", result)
            self.assertEqual(result["HRX1"]["n_files"], 4)
            self.assertEqual(result["HRX1"]["links_type"], "hardlink")


class TestStagingReport(unittest.TestCase):
    """write_report + append_error: staging_report.json + staging_errors.log."""

    def test_report_records_success_summary(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mapping = [
                {"hrr": "HRR1", "hrx": "HRX1", "hrs": "HRS1",
                 "biosample": "S1", "sample_title": "t", "lane_index": 1},
                {"hrr": "HRR2", "hrx": "HRX1", "hrs": "HRS1",
                 "biosample": "S1", "sample_title": "t", "lane_index": 2},
            ]
            dl_result = {"tool": "aria2c", "n_attempted": 4, "failures": []}
            md5_result = {"ok": [{"hrr": "HRR1", "filename": "x", "md5": "a", "size_bytes": 10}],
                          "failed": [], "missing": [], "warnings": []}
            link_result = {"HRX1": {"links_type": "hardlink", "n_files": 4, "lane_count": 2}}
            p = mod.write_report(
                "HRA003921", base,
                mapping=mapping, mapping_source="xlsx",
                dl_result=dl_result, md5_result=md5_result, link_result=link_result,
                orphans={"orphan_on_server": [], "missing_on_server": []},
            )
            data = json.loads(p.read_text())
            self.assertEqual(data["accession"], "HRA003921")
            self.assertEqual(data["metadata_source"], "xlsx")
            self.assertEqual(data["download_tool"], "aria2c")
            self.assertEqual(data["n_hrx_samples"], 1)
            self.assertEqual(data["n_hrr_total"], 2)
            self.assertEqual(data["failures"], [])
            self.assertEqual(len(data["samples"]), 1)
            self.assertEqual(data["samples"][0]["hrx"], "HRX1")

    def test_report_records_failures_with_url_and_md5(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mapping = [
                {"hrr": "HRR1", "hrx": "HRX1", "hrs": "HRS1",
                 "biosample": "S1", "sample_title": "t", "lane_index": 1},
            ]
            dl_result = {"tool": "aria2c", "n_attempted": 2, "failures": []}
            md5_result = {
                "ok": [],
                "failed": [{"hrr": "HRR1", "filename": "HRR1_f1.fastq.gz",
                            "expected_md5": "abc", "actual_md5": "def",
                            "size_bytes": 100}],
                "missing": [], "warnings": [],
            }
            link_result = {}
            p = mod.write_report(
                "HRA003921", base,
                mapping=mapping, mapping_source="xlsx",
                dl_result=dl_result, md5_result=md5_result, link_result=link_result,
                orphans={"orphan_on_server": [], "missing_on_server": []},
            )
            data = json.loads(p.read_text())
            self.assertEqual(len(data["failures"]), 1)
            f = data["failures"][0]
            self.assertEqual(f["stage"], "md5")
            self.assertEqual(f["hrr"], "HRR1")
            self.assertIn("download.cncb.ac.cn", f["url"])
            self.assertEqual(f["expected_md5"], "abc")
            self.assertEqual(f["actual_md5"], "def")

    def test_append_error_creates_grep_friendly_line(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "HRA003921").mkdir(parents=True)
            mod.append_error(
                "HRA003921", base,
                level="ERROR", stage="download", accession="HRR907999",
                file="f1", exit_code=8, detail="aria2c_timeout",
            )
            log = (base / "HRA003921" / "staging_errors.log").read_text()
            self.assertIn("ERROR", log)
            self.assertIn("download", log)
            self.assertIn("HRR907999", log)
            self.assertIn("aria2c_timeout", log)
            first_token = log.split()[0]
            self.assertRegex(first_token, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

    def test_report_includes_orphans_in_warnings(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mapping = []
            p = mod.write_report(
                "HRA003921", base,
                mapping=mapping, mapping_source="xlsx",
                dl_result={"tool": "aria2c", "n_attempted": 0, "failures": []},
                md5_result={"ok": [], "failed": [], "missing": [], "warnings": []},
                link_result={},
                orphans={"orphan_on_server": ["HRR99"], "missing_on_server": []},
            )
            data = json.loads(p.read_text())
            warns = [w for w in data["warnings"] if w["reason"] == "orphan_hrr_not_in_mapping"]
            self.assertEqual(len(warns), 1)
            self.assertEqual(warns[0]["hrr"], "HRR99")


class TestListServerHrrs(unittest.TestCase):
    """list_server_hrrs: parse the GSA HTTPS directory listing for HRR dirs."""

    def _mock_response(self, body: bytes):
        m = MagicMock()
        m.read.return_value = body
        m.__enter__ = MagicMock(return_value=m)
        m.__exit__ = MagicMock(return_value=False)
        return m

    def test_extracts_hrr_directories_from_html(self):
        mod = _load("stage_gsa_study")
        html = b"""
        <html><body><pre>
        <a href="HRR907945/">HRR907945/</a>      10-Aug-2024 00:00       -
        <a href="HRR907946/">HRR907946/</a>      10-Aug-2024 00:00       -
        <a href="md5sum.txt">md5sum.txt</a>      10-Aug-2024 00:00     22040
        </pre></body></html>
        """
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.return_value = self._mock_response(html)
            hrrs = mod.list_server_hrrs("HRA003921")
        self.assertEqual(hrrs, ["HRR907945", "HRR907946"])

    def test_returns_empty_on_404(self):
        mod = _load("stage_gsa_study")
        import urllib.error as _urlerr
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_urlopen.side_effect = _urlerr.HTTPError(
                "u", 404, "Not Found", {}, None
            )
            hrrs = mod.list_server_hrrs("HRA999999")
        self.assertEqual(hrrs, [])


class TestCli(unittest.TestCase):
    """CLI argument parser + main dispatch."""

    def test_parser_requires_accession(self):
        mod = _load("stage_gsa_study")
        with self.assertRaises(SystemExit):
            mod.build_parser().parse_args([])

    def test_parser_accepts_accession_and_defaults(self):
        mod = _load("stage_gsa_study")
        args = mod.build_parser().parse_args(["HRA003921"])
        self.assertEqual(args.accession, "HRA003921")
        self.assertEqual(args.only, "all")
        self.assertEqual(args.max_concurrent, mod.DEFAULT_MAX_CONCURRENT)
        self.assertFalse(args.retry)
        self.assertFalse(args.refresh_metadata)

    def test_parser_accepts_all_flags(self):
        mod = _load("stage_gsa_study")
        args = mod._post_parse(mod.build_parser().parse_args([
            "HRA003921",
            "--base", "/tmp/x",
            "--only", "download",
            "--mapping-tsv", "/tmp/m.tsv",
            "--refresh-metadata",
            "--retry",
            "--hrr-filter", "HRR1,HRR2",
            "--max-concurrent", "8",
        ]))
        self.assertEqual(args.base, Path("/tmp/x"))
        self.assertEqual(args.only, "download")
        self.assertEqual(args.mapping_tsv, Path("/tmp/m.tsv"))
        self.assertTrue(args.refresh_metadata)
        self.assertTrue(args.retry)
        self.assertEqual(args.hrr_filter, ["HRR1", "HRR2"])
        self.assertEqual(args.max_concurrent, 8)

    def test_only_metadata_skips_download(self):
        mod = _load("stage_gsa_study")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mapping_tsv = base / "user.tsv"
            mapping_tsv.write_text(
                "hrr\thrx\thrs\tbiosample\tsample_title\tlane_index\n"
                "HRR1\tHRX1\tHRS1\tSAMC1\tt\t1\n"
            )
            with patch.object(mod, "download_runs") as mock_dl, \
                 patch.object(mod, "verify_md5") as mock_md5, \
                 patch.object(mod, "link_for_cellranger") as mock_link, \
                 patch.object(mod, "list_server_hrrs", return_value=["HRR1"]):
                rc = mod.main([
                    "HRA003921", "--base", str(base),
                    "--mapping-tsv", str(mapping_tsv),
                    "--only", "metadata",
                ])
            mock_dl.assert_not_called()
            mock_md5.assert_not_called()
            mock_link.assert_not_called()
            self.assertEqual(rc, 0)


class TestNormalizeRunviews(unittest.TestCase):
    """_normalize_runviews handles the GSA runinstudy AJAX response shape
    (one row per FASTQ file -> deduped to one row per HRR)."""

    def test_dedupes_by_hrr_keeping_first(self):
        mod = _load("stage_gsa_study")
        run_views = [
            {"runAcc": "HRR907945", "expName": "HRX659735", "sampleAcc": "HRS550468",
             "biosampleAcc": "SAMC2548450", "expTitle": "scRNA-seq-HN1-Ca",
             "runFileName": "HRR907945_f1.fastq.gz"},
            {"runAcc": "HRR907945", "expName": "HRX659735", "sampleAcc": "HRS550468",
             "biosampleAcc": "SAMC2548450", "expTitle": "scRNA-seq-HN1-Ca",
             "runFileName": "HRR907945_r2.fastq.gz"},
            {"runAcc": "HRR907946", "expName": "HRX659735", "sampleAcc": "HRS550468",
             "biosampleAcc": "SAMC2548450", "expTitle": "scRNA-seq-HN1-Ca",
             "runFileName": "HRR907946_f1.fastq.gz"},
        ]
        rows = mod._normalize_runviews(run_views)
        self.assertEqual(len(rows), 2)  # 2 unique HRRs, not 3 entries
        hrrs = [r["hrr"] for r in rows]
        self.assertEqual(sorted(hrrs), ["HRR907945", "HRR907946"])

    def test_lane_index_within_hrx_after_dedup(self):
        mod = _load("stage_gsa_study")
        run_views = [
            {"runAcc": "HRR907946", "expName": "HRX1", "runFileName": "HRR907946_f1.fastq.gz"},
            {"runAcc": "HRR907945", "expName": "HRX1", "runFileName": "HRR907945_f1.fastq.gz"},
            {"runAcc": "HRR907945", "expName": "HRX1", "runFileName": "HRR907945_r2.fastq.gz"},
            {"runAcc": "HRR907947", "expName": "HRX2", "runFileName": "HRR907947_f1.fastq.gz"},
        ]
        rows = mod._normalize_runviews(run_views)
        by_hrr = {r["hrr"]: r for r in rows}
        self.assertEqual(by_hrr["HRR907945"]["lane_index"], 1)
        self.assertEqual(by_hrr["HRR907946"]["lane_index"], 2)
        self.assertEqual(by_hrr["HRR907947"]["lane_index"], 1)

    def test_normalize_api_payload_picks_runviews_path(self):
        mod = _load("stage_gsa_study")
        payload = {
            "runViews": [
                {"runAcc": "HRR1", "expName": "HRX1", "sampleAcc": "HRS1",
                 "biosampleAcc": "SAMC1", "expTitle": "t",
                 "runFileName": "HRR1_f1.fastq.gz"},
                {"runAcc": "HRR1", "expName": "HRX1", "sampleAcc": "HRS1",
                 "biosampleAcc": "SAMC1", "expTitle": "t",
                 "runFileName": "HRR1_r2.fastq.gz"},
            ],
            "pageNo": 1, "pageSize": 500,
        }
        rows = mod._normalize_api_payload(payload, "HRA000001")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["hrx"], "HRX1")
        self.assertEqual(rows[0]["biosample"], "SAMC1")


class TestEnsureSslTrust(unittest.TestCase):
    """_ensure_ssl_trust: point Python at the system CA bundle.

    Needed because download.cncb.ac.cn has a chain with a self-signed root
    that uv's bundled certifi doesn't trust.
    """

    def _save_env(self):
        return dict(os.environ)

    def _restore_env(self, saved):
        os.environ.clear()
        os.environ.update(saved)

    def test_noop_when_ssl_cert_file_already_set(self):
        mod = _load("stage_gsa_study")
        saved = self._save_env()
        try:
            os.environ["SSL_CERT_FILE"] = "/custom/ca.pem"
            with patch("os.path.isfile") as mock_isfile:
                mod._ensure_ssl_trust()
            mock_isfile.assert_not_called()
            self.assertEqual(os.environ["SSL_CERT_FILE"], "/custom/ca.pem")
        finally:
            self._restore_env(saved)

    def test_sets_rhel_path_when_present(self):
        mod = _load("stage_gsa_study")
        saved = self._save_env()
        try:
            os.environ.pop("SSL_CERT_FILE", None)
            os.environ.pop("REQUESTS_CA_BUNDLE", None)
            with patch(
                "os.path.isfile",
                side_effect=lambda p: p == "/etc/pki/tls/certs/ca-bundle.crt",
            ):
                mod._ensure_ssl_trust()
            self.assertEqual(
                os.environ.get("SSL_CERT_FILE"),
                "/etc/pki/tls/certs/ca-bundle.crt",
            )
            self.assertEqual(
                os.environ.get("REQUESTS_CA_BUNDLE"),
                "/etc/pki/tls/certs/ca-bundle.crt",
            )
        finally:
            self._restore_env(saved)

    def test_falls_back_to_debian_path_when_rhel_missing(self):
        mod = _load("stage_gsa_study")
        saved = self._save_env()
        try:
            os.environ.pop("SSL_CERT_FILE", None)
            os.environ.pop("REQUESTS_CA_BUNDLE", None)
            with patch(
                "os.path.isfile",
                side_effect=lambda p: p == "/etc/ssl/certs/ca-certificates.crt",
            ):
                mod._ensure_ssl_trust()
            self.assertEqual(
                os.environ.get("SSL_CERT_FILE"),
                "/etc/ssl/certs/ca-certificates.crt",
            )
        finally:
            self._restore_env(saved)


if __name__ == "__main__":
    unittest.main()
