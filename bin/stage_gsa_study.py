#!/usr/bin/env python3
"""
Pre-stage utility for GSA-Human (NGDC) studies.

Downloads all FASTQs for an HRA accession, resolves HRR -> HRX -> HRS mappings
from GSA metadata, MD5-verifies every file, and produces a Cell-Ranger-ready
directory tree that the `fastq` entry point of workflows/upstream.nf can process
unchanged.

See docs/upstream.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

HERE = Path(__file__).resolve().parent  # this script sits next to download_fastq_srx.py in bin/

# ── Defaults & constants ───────────────────────────────────────────────────
DEFAULT_BASE = Path("data/gsa-human-china-hra")  # relative to the launch directory
GSA_DOWNLOAD_ROOT = "https://download.cncb.ac.cn/gsa-human"
GSA_BROWSE_ROOT = "https://ngdc.cncb.ac.cn/gsa-human/browse"

MAPPING_TSV_COLUMNS = ["hrr", "hrx", "hrs", "biosample", "sample_title", "lane_index"]

DEFAULT_MAX_CONCURRENT = 4
ARIA2C_INNER_TRIES = 10
ARIA2C_PER_FILE_CONNECTIONS = 16
OUTER_RETRY_BACKOFFS_S = [30, 120, 600]  # 30s, 2min, 10min

ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime(ISO_FMT)


_DEFAULT_USER_AGENT = "Mozilla/5.0 (compatible; scforge-release/0.1)"


def _ensure_ssl_trust() -> None:
    """Point Python's urllib at the system CA bundle.

    Why: download.cncb.ac.cn presents a chain that includes a self-signed root
    (China NIC) which uv-managed Python's bundled certifi doesn't trust. Setting
    SSL_CERT_FILE to the system bundle fixes this for direct script invocations.

    No-op if SSL_CERT_FILE is already set.
    """
    if os.environ.get("SSL_CERT_FILE"):
        return
    for candidate in (
        "/etc/pki/tls/certs/ca-bundle.crt",       # RHEL / CentOS / ARC
        "/etc/ssl/certs/ca-certificates.crt",     # Debian / Ubuntu
    ):
        if os.path.isfile(candidate):
            os.environ["SSL_CERT_FILE"] = candidate
            os.environ["REQUESTS_CA_BUNDLE"] = candidate
            return


def _install_default_opener() -> None:
    """Install a urllib opener with a browser-like User-Agent.

    Why: ngdc.cncb.ac.cn closes the connection immediately when it sees the
    default 'Python-urllib/X.Y' UA, causing http.client.RemoteDisconnected
    on every browse-page fetch (affects the API + XLSX metadata tiers).
    A benign browser-style UA works through it. Tests that patch
    urllib.request.urlopen are unaffected because the opener layer sits
    below the patched symbol.

    Idempotent.
    """
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", _DEFAULT_USER_AGENT)]
    urllib.request.install_opener(opener)


def _load_download_helpers():
    """Lazy-load helpers from bin/download_fastq_srx.py via importlib."""
    spec = importlib.util.spec_from_file_location(
        "download_fastq_srx",
        HERE / "download_fastq_srx.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gsa_paths(base: Path, hra: str) -> dict[str, Path]:
    """Return all canonical paths for an HRA accession under `base`."""
    root = base / hra
    return {
        "root": root,
        "raw": root / "raw",
        "metadata": root / "metadata",
        "fastq_raw": root / "fastq_raw",
        "report": root / "staging_report.json",
        "errors_log": root / "staging_errors.log",
        "aria2_log": root / "staging_aria2.log",
        "mapping_tsv": root / "metadata" / "hrr_to_hrx_mapping.tsv",
        "md5sum_txt": root / "raw" / "md5sum.txt",
        "redownload_txt": root / "raw" / "redownload.txt",
        "metadata_xlsx": root / "metadata" / f"{hra}.xlsx",
    }


# ── Mapping TSV I/O ────────────────────────────────────────────────────────
def write_mapping(rows: Iterable[dict[str, Any]], path: Path) -> None:
    """Write a HRR->HRX mapping TSV with columns MAPPING_TSV_COLUMNS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh, fieldnames=MAPPING_TSV_COLUMNS, delimiter="\t", extrasaction="ignore"
        )
        w.writeheader()
        for r in rows:
            w.writerow({c: str(r.get(c, "")) for c in MAPPING_TSV_COLUMNS})


_HRA_RE = re.compile(r"^HRA\d+$")
_HRR_RE = re.compile(r"^HRR\d+$")
_HRX_RE = re.compile(r"^HRX\d+$")
_HRS_RE = re.compile(r"^HRS\d+$")


def valid_mapping_rows(rows: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    """The rows whose accessions are what GSA uses (HRR, HRX and, when given, HRS accessions).

    The accessions become directory and file names; a row from a mapping table, an API response or a spreadsheet that
    carries anything else (``../x``, a separator) is refused, with a warning."""
    kept = []
    for r in rows:
        ok = (_HRR_RE.match(str(r.get("hrr", ""))) and _HRX_RE.match(str(r.get("hrx", "")))
              and (not r.get("hrs") or _HRS_RE.match(str(r["hrs"]))))
        if ok:
            kept.append(r)
        else:
            print(f"  WARNING: mapping row refused ({source}): hrr={r.get('hrr')!r} hrx={r.get('hrx')!r} hrs={r.get('hrs')!r}", flush=True)
    return kept


def load_mapping(path: Path) -> list[dict[str, Any]]:
    """Load a mapping TSV. Returns [] if the file is missing. Raises
    ValueError if required columns are absent. Coerces lane_index to int.
    """
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        missing = [c for c in MAPPING_TSV_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(
                f"mapping TSV {path} missing columns: {missing}"
            )
        rows: list[dict[str, Any]] = []
        for r in reader:
            try:
                r["lane_index"] = int(r["lane_index"])
            except (TypeError, ValueError):
                r["lane_index"] = 0
            rows.append(r)
        return rows


# ── Metadata: API probe tier ───────────────────────────────────────────────
# The 'runinstudy' AJAX endpoint backs the GSA browse page's Run tab and
# returns one row per HRR with HRX/HRS/BioSample joined in, as one entry per
# FASTQ file, so a response of RUNINSTUDY_PAGE_SIZE entries may be truncated and is
# refused. The other entries are fallbacks in case GSA renames the endpoint.
RUNINSTUDY_PAGE_SIZE = 500
_API_ENDPOINTS: list[tuple[str, str]] = [
    ("runinstudy",     "https://ngdc.cncb.ac.cn/gsa-human/ajaxb/runinstudy?accession={hra}&pageSize=" + str(RUNINSTUDY_PAGE_SIZE)),
    ("experiment_api", "https://ngdc.cncb.ac.cn/gsa-human/api/experiment?accession={hra}"),
    ("search_api",     "https://ngdc.cncb.ac.cn/search/specific?db=hra&q={hra}&format=json"),
]


def _normalize_runviews(run_views: list[Any]) -> list[dict[str, Any]]:
    """Convert GSA 'runinstudy' runViews entries into mapping rows.

    The endpoint returns one entry per FASTQ file (so each HRR appears
    twice: once for `_f1.fastq.gz`, once for `_r2.fastq.gz`). We dedupe
    by HRR — the first occurrence wins; HRX/HRS/BioSample are identical
    across the duplicates. Then we assign lane_index by sorted HRR
    position within each HRX so the Cell-Ranger-named output uses
    L001, L002, ... in a stable order.
    """
    seen: set[str] = set()
    raw: list[dict[str, Any]] = []
    for rv in run_views:
        if not isinstance(rv, dict):
            continue
        hrr = str(rv.get("runAcc") or "").strip()
        if not hrr.upper().startswith("HRR") or hrr in seen:
            continue
        seen.add(hrr)
        raw.append({
            "hrr": hrr,
            "hrx": str(rv.get("expName") or "").strip(),
            "hrs": str(rv.get("sampleAcc") or "").strip(),
            "biosample": str(rv.get("biosampleAcc") or "").strip(),
            "sample_title": str(rv.get("expTitle") or rv.get("runTitle") or "").strip(),
            "lane_index": 0,
        })
    # Assign lane_index by sorted HRR position within each HRX
    by_hrx: dict[str, list[dict[str, Any]]] = {}
    for r in raw:
        by_hrx.setdefault(r["hrx"], []).append(r)
    for hrx_rows in by_hrx.values():
        hrx_rows.sort(key=lambda r: r["hrr"])
        for i, r in enumerate(hrx_rows, start=1):
            r["lane_index"] = i
    return raw


def _normalize_api_payload(payload: Any, hra: str) -> list[dict[str, Any]]:
    """Convert a heterogeneous API JSON shape into our mapping rows.

    Accepts:
      - {"runViews": [{runAcc, expName, sampleAcc, biosampleAcc, ...}, ...]} (GSA runinstudy)
      - {"experiments": [{hrx, hrs, biosample, sample_title, runs: [...]}, ...]}
      - {"results": [...]} or a bare list
    Returns [] when the shape is unrecognised.
    """
    if isinstance(payload, dict) and isinstance(payload.get("runViews"), list):
        if len(payload["runViews"]) >= RUNINSTUDY_PAGE_SIZE:
            raise SystemExit(f"{hra}: the 'runinstudy' response holds {len(payload['runViews'])} entries, a full page "
                             f"(pageSize={RUNINSTUDY_PAGE_SIZE}; one entry per FASTQ file): the run list may be truncated. "
                             f"Give the run list with --mapping-tsv.")
        return _normalize_runviews(payload["runViews"])
    if isinstance(payload, dict):
        candidates = payload.get("experiments") or payload.get("results") or []
    elif isinstance(payload, list):
        candidates = payload
    else:
        return []
    rows: list[dict[str, Any]] = []
    for exp in candidates:
        if not isinstance(exp, dict):
            continue
        hrx = str(exp.get("hrx") or exp.get("experiment_accession") or "").strip()
        hrs = str(exp.get("hrs") or exp.get("sample_accession") or "").strip()
        biosample = str(exp.get("biosample") or exp.get("biosample_accession") or "").strip()
        title = str(exp.get("sample_title") or exp.get("title") or "").strip()
        runs = exp.get("runs") or exp.get("run_accessions") or []
        if isinstance(runs, str):
            runs = [r.strip() for r in runs.split(",") if r.strip()]
        for i, hrr in enumerate(runs, start=1):
            hrr_s = str(hrr).strip()
            if not hrr_s.upper().startswith("HRR"):
                continue
            rows.append({
                "hrr": hrr_s, "hrx": hrx, "hrs": hrs,
                "biosample": biosample, "sample_title": title,
                "lane_index": i,
            })
    return rows


def _try_api_tier(hra: str) -> tuple[list[dict[str, Any]], str]:
    """Probe each GSA API endpoint; return (rows, source_label) for the
    first one that yields a non-empty mapping. ([], "") if all fail.
    """
    for name, tmpl in _API_ENDPOINTS:
        url = tmpl.format(hra=hra)
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                body = resp.read()
            payload = json.loads(body)
        except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, TimeoutError):
            continue
        rows = _normalize_api_payload(payload, hra)
        if rows:
            return rows, f"api:{name}"
    return [], ""


# ── Metadata: XLSX scrape tier ─────────────────────────────────────────────
# The browse page renders a JS handler, not a static link:
#   onclick="downHumanExcel('/data/.../<HRA>.xlsx');"
#   function downHumanExcel(file){ ...action="/gsa-human/file/exportExcelFile
#       ?fileName="+file+"&study_id="+study_id+"&requestFlag=0"; form.submit(); }
# We scrape the fileName path + study_id and build the export URL directly.
_DOWN_EXCEL_RE = re.compile(r"downHumanExcel\('([^']+)'\)")
_STUDY_ID_RE = re.compile(r"study_id\s*=\s*'(\d+)'")
GSA_EXPORT_EXCEL = "https://ngdc.cncb.ac.cn/gsa-human/file/exportExcelFile"


def _download_xlsx(hra: str, base: Path) -> Optional[Path]:
    """Fetch the GSA browse page, build the exportExcelFile URL from the
    downHumanExcel handler + study_id, and download <HRA>.xlsx. Returns the
    local path or None on any failure.
    """
    paths = _gsa_paths(base, hra)
    paths["metadata"].mkdir(parents=True, exist_ok=True)
    target = paths["metadata_xlsx"]

    browse_url = f"{GSA_BROWSE_ROOT}/{hra}"
    try:
        with urllib.request.urlopen(browse_url, timeout=60) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
        return None

    m = _DOWN_EXCEL_RE.search(html)
    s = _STUDY_ID_RE.search(html)
    if not m or not s:
        return None
    qs = urllib.parse.urlencode(
        {"fileName": m.group(1), "study_id": s.group(1), "requestFlag": "0"})
    xlsx_url = f"{GSA_EXPORT_EXCEL}?{qs}"

    try:
        with urllib.request.urlopen(xlsx_url, timeout=120) as resp:
            target.write_bytes(resp.read())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
        return None
    return target


def _parse_metadata_xlsx(path: Path) -> list[dict[str, Any]]:
    """Parse a GSA submission workbook into HRR-level mapping rows.

    Enumerates the Run sheet (one row per HRR) and joins each run to its
    Experiment (HRX -> HRS, experiment title) via 'Experiment accession'.
    lane_index is assigned per HRX in Run-sheet order. The workbook carries no
    NCBI-style SAMC accession, so 'biosample' is left blank in this tier (the
    API tier remains the SAMC source).
    """
    from openpyxl import load_workbook
    wb = load_workbook(path, data_only=True)

    def _norm(h):
        return re.sub(r"[^a-z0-9]+", " ", str(h).lower()).strip()

    def _sheet_rows(name):
        if name not in wb.sheetnames:
            return []
        ws = wb[name]
        it = ws.iter_rows(values_only=True)
        try:
            header = [_norm(c) for c in next(it)]
        except StopIteration:
            return []
        out = []
        for r in it:
            if r is None:
                continue
            row = {header[i]: ("" if v is None else str(v).strip())
                   for i, v in enumerate(r) if i < len(header) and header[i]}
            if any(row.values()):
                out.append(row)
        return out

    exp_index = {r.get("accession", ""): r
                 for r in _sheet_rows("Experiment") if r.get("accession")}

    lane_counter: dict[str, int] = {}
    mapping: list[dict[str, Any]] = []
    for rr in _sheet_rows("Run"):
        hrr = rr.get("accession", "")
        hrx = rr.get("experiment accession", "")
        if not hrr.upper().startswith("HRR"):
            continue
        er = exp_index.get(hrx, {})
        lane_counter[hrx] = lane_counter.get(hrx, 0) + 1
        mapping.append({
            "hrr": hrr, "hrx": hrx,
            "hrs": er.get("biosample accession", ""),
            "biosample": "",
            "sample_title": er.get("experiment title", ""),
            "lane_index": lane_counter[hrx],
        })
    return mapping


def _try_xlsx_tier(hra: str, base: Path) -> tuple[list[dict[str, Any]], str]:
    """Use a local metadata.xlsx if present, otherwise scrape + download.
    Returns ([], "") on failure.
    """
    paths = _gsa_paths(base, hra)
    xlsx = paths["metadata_xlsx"]
    if not xlsx.exists():
        downloaded = _download_xlsx(hra, base)
        if downloaded is None:
            return [], ""
        xlsx = downloaded
    try:
        rows = _parse_metadata_xlsx(xlsx)
    except Exception:  # noqa: BLE001 - any parse failure -> fall through
        return [], ""
    if not rows:
        return [], ""
    return rows, "xlsx"


# ── Metadata resolution ────────────────────────────────────────────────────
def resolve_metadata(
    hra: str,
    base: Path,
    *,
    refresh: bool = False,
    mapping_tsv: Optional[Path] = None,
) -> tuple[list[dict[str, Any]], str]:
    """Resolve HRR -> HRX -> HRS mapping for an HRA accession.

    Tier order (when refresh or no cache):
      1. user-supplied --mapping-tsv (if given)
      2. GSA JSON API probes
      3. metadata.xlsx scrape

    Returns (rows, source) where source ∈ {"cache", "user_tsv",
    "api:<name>", "xlsx"}.
    """
    paths = _gsa_paths(base, hra)
    cache_path = paths["mapping_tsv"]

    if not _HRA_RE.match(hra):
        raise SystemExit(f"ERROR: {hra!r} is not an HRA accession")

    if not refresh and cache_path.exists():
        rows = valid_mapping_rows(load_mapping(cache_path), "cache")
        if rows:
            return rows, "cache"

    if mapping_tsv is not None:
        rows = valid_mapping_rows(load_mapping(Path(mapping_tsv)), "mapping-tsv")
        if not rows:
            raise SystemExit(
                f"ERROR: --mapping-tsv {mapping_tsv} is empty or missing required columns"
            )
        write_mapping(rows, cache_path)
        return rows, "user_tsv"

    rows, src = _try_api_tier(hra)
    rows = valid_mapping_rows(rows, src or "api")
    if rows:
        write_mapping(rows, cache_path)
        return rows, src

    rows, src = _try_xlsx_tier(hra, base)
    rows = valid_mapping_rows(rows, src or "xlsx")
    if rows:
        write_mapping(rows, cache_path)
        return rows, src

    raise SystemExit(
        f"ERROR: could not resolve metadata for {hra} via API or metadata.xlsx. "
        f"Re-run with --mapping-tsv <path> pointing at a TSV with columns "
        f"{MAPPING_TSV_COLUMNS}"
    )


# ── Cross-check ────────────────────────────────────────────────────────────
def detect_orphans(
    mapping: list[dict[str, Any]],
    server_hrrs: Iterable[str],
) -> dict[str, list[str]]:
    """Identify mismatches between the resolved mapping and the GSA server.

    Returns {
        "orphan_on_server": [hrr...]    # on server but not in mapping
        "missing_on_server": [hrr...]   # in mapping but not on server
    }
    """
    mapped = {r["hrr"] for r in mapping}
    server = set(server_hrrs)
    return {
        "orphan_on_server": sorted(server - mapped),
        "missing_on_server": sorted(mapped - server),
    }


# ── Downloader: aria2c batch input ─────────────────────────────────────────
def build_urls_txt(hra: str, base: Path, hrr_list: list[str]) -> Path:
    """Write an aria2c batch file (urls.txt) for the given HRR list.

    Skips files that already exist on disk (caller will MD5-verify them
    separately). The file lives at <base>/<hra>/raw/urls.txt.
    """
    paths = _gsa_paths(base, hra)
    paths["raw"].mkdir(parents=True, exist_ok=True)
    urls_path = paths["raw"] / "urls.txt"

    lines: list[str] = []
    for hrr in hrr_list:
        if not _HRR_RE.match(str(hrr)):
            continue
        hrr_dir = paths["raw"] / hrr
        hrr_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("f1", "r2"):
            filename = f"{hrr}_{suffix}.fastq.gz"
            target = hrr_dir / filename
            if target.exists() and target.stat().st_size > 0:
                continue
            url = f"{GSA_DOWNLOAD_ROOT}/{hra}/{hrr}/{filename}"
            lines.append(url)
            lines.append(f"\tout={filename}")
            lines.append(f"\tdir={hrr_dir}")

    urls_path.write_text("\n".join(lines) + ("\n" if lines else ""))
    return urls_path


def download_md5sum_txt(hra: str, base: Path, *, refresh: bool = False) -> Path:
    """Fetch <hra>/md5sum.txt from GSA and cache it locally.

    Returns the local path. Raises SystemExit if the fetch fails.
    """
    paths = _gsa_paths(base, hra)
    paths["raw"].mkdir(parents=True, exist_ok=True)
    target = paths["md5sum_txt"]
    if target.exists() and not refresh:
        return target

    url = f"{GSA_DOWNLOAD_ROOT}/{hra}/md5sum.txt"
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            body = resp.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
        raise SystemExit(f"ERROR: could not fetch {url}: {e}")
    target.write_bytes(body)
    return target


# ── Downloader: tool detection + dispatch ──────────────────────────────────
def _detect_downloader() -> str:
    """Return the first available downloader in priority order.

    Raises SystemExit if none are on PATH.
    """
    for tool in ("aria2c", "curl", "wget"):
        if shutil.which(tool):
            return tool
    raise SystemExit(
        "ERROR: no HTTP downloader found on PATH (need aria2c, curl, or wget).\n"
        "Install one of:\n"
        "  pixi global install aria2     # recommended\n"
        "  conda install -c conda-forge aria2\n"
        "  module load aria2             # cluster-dependent"
    )


def _run_aria2c_batch(urls_txt: Path, log_path: Path, max_concurrent: int) -> int:
    """Invoke aria2c in batch mode. Returns the exit code."""
    if urls_txt.stat().st_size == 0:
        return 0  # nothing to download
    cmd = [
        "aria2c",
        "-x", str(ARIA2C_PER_FILE_CONNECTIONS),
        "-s", str(ARIA2C_PER_FILE_CONNECTIONS),
        "-j", str(max_concurrent),
        "--continue=true",
        "--retry-wait=5",
        f"--max-tries={ARIA2C_INNER_TRIES}",
        "--file-allocation=none",
        "--allow-overwrite=false",
        "--auto-file-renaming=false",
        "--console-log-level=warn",
        "--summary-interval=30",
        "--log", str(log_path),
        "--log-level=info",
        "-i", str(urls_txt),
    ]
    print(f"  invoking aria2c with {urls_txt} ...", flush=True)
    res = subprocess.run(cmd, capture_output=False, check=False)
    return res.returncode


def _run_per_file_fallback(
    hra: str, base: Path, hrr_list: list[str], tool: str,
) -> dict[str, Any]:
    """Single-file curl/wget fallback. Runs per-HRR in a thread pool."""
    helpers = _load_download_helpers()
    paths = _gsa_paths(base, hra)
    failures: list[dict[str, Any]] = []

    def _download_one(url: str, target_dir: Path, filename: str) -> dict[str, Any]:
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / filename
        if target.exists() and target.stat().st_size > 0:
            return {"file": filename, "status": "skip_existing"}
        # Reuse download_with_aria2 which auto-falls through to curl/wget
        ok, msg = helpers.download_with_aria2(url, target_dir, "", threads=4)
        return {"file": filename, "status": "ok" if ok else "failed", "detail": msg}

    jobs = []
    for hrr in hrr_list:
        hrr_dir = paths["raw"] / hrr
        for suffix in ("f1", "r2"):
            filename = f"{hrr}_{suffix}.fastq.gz"
            url = f"{GSA_DOWNLOAD_ROOT}/{hra}/{hrr}/{filename}"
            jobs.append((url, hrr_dir, filename, hrr))

    with ThreadPoolExecutor(max_workers=DEFAULT_MAX_CONCURRENT) as ex:
        futures = {ex.submit(_download_one, u, d, f): h for u, d, f, h in jobs}
        for fut in as_completed(futures):
            res = fut.result()
            if res["status"] == "failed":
                failures.append({"hrr": futures[fut], **res})
    return {"tool": tool, "n_attempted": len(jobs), "failures": failures}


def download_runs(
    hra: str,
    base: Path,
    hrr_list: list[str],
    *,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT,
) -> dict[str, Any]:
    """Download FASTQs for the given HRRs. Returns
    {tool, n_attempted, failures: [{hrr, file, status, detail?}]}.
    """
    tool = _detect_downloader()
    paths = _gsa_paths(base, hra)
    paths["raw"].mkdir(parents=True, exist_ok=True)

    if tool == "aria2c":
        # Initial urls.txt + count of unique file URLs (URL lines do not start with \t)
        urls_txt = build_urls_txt(hra, base, hrr_list)
        n_entries = sum(1 for ln in urls_txt.read_text().splitlines() if ln and not ln.startswith("\t"))
        rc = 0
        # Outer retry loop: aria2c's --max-tries=10 handles per-file transient failures
        # within one invocation; OUTER_RETRY_BACKOFFS_S handles the rare case of the
        # whole batch crashing (OOM, network reset, etc.). Each iteration rebuilds
        # urls.txt — files already on disk are automatically skipped.
        attempts = [0] + OUTER_RETRY_BACKOFFS_S
        for attempt, backoff in enumerate(attempts):
            if backoff > 0:
                print(f"  outer retry {attempt}/{len(OUTER_RETRY_BACKOFFS_S)}: sleeping {backoff}s ...", flush=True)
                time.sleep(backoff)
            urls_txt = build_urls_txt(hra, base, hrr_list)  # rebuild; auto-skips finished files
            if urls_txt.stat().st_size == 0:
                rc = 0
                break  # nothing left to download
            rc = _run_aria2c_batch(urls_txt, paths["aria2_log"], max_concurrent)
            if rc == 0:
                break
        # Post-hoc: for every requested HRR file, check existence; record failures
        failures: list[dict[str, Any]] = []
        for hrr in hrr_list:
            for suffix in ("f1", "r2"):
                fp = paths["raw"] / hrr / f"{hrr}_{suffix}.fastq.gz"
                if not fp.exists() or fp.stat().st_size == 0:
                    failures.append({
                        "hrr": hrr, "file": fp.name,
                        "status": "failed",
                        "detail": f"missing_after_aria2c_exit={rc}",
                    })
        return {"tool": tool, "n_attempted": n_entries, "failures": failures}

    return _run_per_file_fallback(hra, base, hrr_list, tool)


# ── MD5 verification ───────────────────────────────────────────────────────
_FASTQ_NAME_RE = re.compile(r"^HRR\d+_[^/\\]+\.f(ast)?q\.gz$")


def safe_raw_path(raw: Path, hrr: str, filename: str) -> Optional[Path]:
    """``raw/<hrr>/<filename>`` when both names are what GSA uses (an HRR accession and a bare FASTQ file name) and the
    path stays inside ``raw/<hrr>``; None otherwise. Names come from downloaded or recorded lists, so they are not trusted."""
    if not _HRR_RE.match(hrr) or not _FASTQ_NAME_RE.match(filename) or ".." in filename:
        return None
    base = (raw / hrr).resolve()
    target = (base / filename)
    resolved = target.resolve()
    if resolved.parent != base:
        return None
    return target


_MD5_LINE_RE = re.compile(
    r"^(?P<md5>[0-9a-fA-F]{32})\s+/(?P<hra>HRA\d+)/(?P<hrr>HRR\d+)/(?P<filename>.+\.fastq\.gz)\s*$"
)


def parse_md5sum_txt(path: Path) -> list[dict[str, str]]:
    """Parse a GSA md5sum.txt into entries.

    Each entry: {md5, hra, hrr, filename}.
    Tolerates DOS line endings (\\r\\n) and tab separators between md5 and
    path. Blank lines and lines that don't match the format are skipped.
    """
    entries: list[dict[str, str]] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _MD5_LINE_RE.match(line)
        if m and _HRR_RE.match(m.group("hrr")) and _FASTQ_NAME_RE.match(m.group("filename").strip()) \
                and ".." not in m.group("filename"):
            entries.append({
                "md5": m.group("md5").lower(),
                "hra": m.group("hra"),
                "hrr": m.group("hrr"),
                "filename": m.group("filename").strip(),
            })
    return entries


def verify_md5(hra: str, base: Path, hrr_list: Optional[list[str]] = None) -> dict[str, Any]:
    """Verify the files of raw/<HRR>/ against md5sum.txt (only the HRRs of ``hrr_list`` when it is given).

    Returns {ok, failed, missing, warnings}, where each list contains
    {hrr, filename, expected_md5, actual_md5?}. Also writes
    raw/redownload.txt with HRR/filename lines for failed+missing.
    """
    helpers = _load_download_helpers()
    paths = _gsa_paths(base, hra)
    entries = parse_md5sum_txt(paths["md5sum_txt"])
    if hrr_list is not None:
        wanted = set(hrr_list)
        entries = [e for e in entries if e["hrr"] in wanted]

    ok: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []

    for e in entries:
        target = paths["raw"] / e["hrr"] / e["filename"]
        if not target.exists() or target.stat().st_size == 0:
            missing.append({
                "hrr": e["hrr"], "filename": e["filename"],
                "expected_md5": e["md5"],
            })
            continue
        actual = helpers.md5_file(target)
        if actual.lower() == e["md5"].lower():
            ok.append({
                "hrr": e["hrr"], "filename": e["filename"],
                "md5": actual.lower(),
                "size_bytes": target.stat().st_size,
            })
        else:
            failed.append({
                "hrr": e["hrr"], "filename": e["filename"],
                "expected_md5": e["md5"],
                "actual_md5": actual.lower(),
                "size_bytes": target.stat().st_size,
            })

    warnings: list[str] = []
    if hrr_list is not None and not entries:
        warnings.append("no md5sum.txt entry matches the requested HRRs: nothing was verified")

    redownload = paths["redownload_txt"]
    bad = failed + missing
    if bad:
        redownload.write_text(
            "\n".join(f"{r['hrr']}/{r['filename']}" for r in bad) + "\n"
        )
    elif redownload.exists():
        redownload.unlink()

    return {"ok": ok, "failed": failed, "missing": missing, "warnings": warnings}


# ── Linker ─────────────────────────────────────────────────────────────────
def _link_one(src: Path, dst: Path) -> str:
    """Hardlink src->dst, falling back to symlink on OSError.

    Returns "hardlink" or "symlink". Idempotent: if dst already exists
    and points to src's inode (hardlink) or path (symlink), does nothing.
    """
    if dst.exists() or dst.is_symlink():
        try:
            if dst.is_symlink() and Path(os.readlink(dst)) == src:
                return "symlink"
            if dst.stat().st_ino == src.stat().st_ino:
                return "hardlink"
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        os.symlink(src, dst)
        return "symlink"


def link_for_cellranger(
    base: Path, hra: str, mapping: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Produce Cell-Ranger-named hardlinks in <base>/<hra>/fastq_raw/<HRX>/.

    Each mapping row produces two hardlinks:
      raw/<HRR>/<HRR>_f1.fastq.gz -> fastq_raw/<HRX>/<HRX>_S1_L<lane:03>_R1_001.fastq.gz
      raw/<HRR>/<HRR>_r2.fastq.gz -> fastq_raw/<HRX>/<HRX>_S1_L<lane:03>_R2_001.fastq.gz

    Returns {hrx: {links_type, n_files, lane_count}}.
    """
    paths = _gsa_paths(base, hra)
    paths["fastq_raw"].mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict[str, Any]] = {}
    for row in mapping:
        hrr = row["hrr"]
        hrx = row["hrx"]
        if not (_HRR_RE.match(str(hrr)) and _HRX_RE.match(str(hrx))):
            continue                                     # names become paths: only GSA accessions are linked
        lane_index = int(row["lane_index"])
        hrx_dir = paths["fastq_raw"] / hrx
        if hrx_dir.is_symlink() or hrx_dir.resolve().parent != paths["fastq_raw"].resolve():
            continue                                     # the directory must be a real one inside fastq_raw
        hrx_dir.mkdir(parents=True, exist_ok=True)
        for src_suffix, dst_read in (("f1", "R1"), ("r2", "R2")):
            src = paths["raw"] / hrr / f"{hrr}_{src_suffix}.fastq.gz"
            dst = hrx_dir / f"{hrx}_S1_L{lane_index:03d}_{dst_read}_001.fastq.gz"
            if not src.exists() or src.is_symlink():
                continue
            link_type = _link_one(src, dst)
            s = summary.setdefault(hrx, {"links_type": link_type, "n_files": 0, "lanes": set()})
            s["n_files"] += 1
            s["lanes"].add(lane_index)
            if link_type == "symlink" and s["links_type"] == "hardlink":
                s["links_type"] = "mixed"

    for hrx, s in summary.items():
        s["lane_count"] = len(s.pop("lanes"))
    return summary


# ── Reporter ───────────────────────────────────────────────────────────────
def append_error(
    hra: str, base: Path, *,
    level: str, stage: str, accession: str,
    file: str = "-", exit_code: Optional[int] = None, detail: str = "",
) -> None:
    """Append a grep-friendly line to staging_errors.log."""
    paths = _gsa_paths(base, hra)
    paths["root"].mkdir(parents=True, exist_ok=True)
    line = (
        f"{now_iso()}  {level:5}  {stage:10}  {accession:11}  "
        f"{file:6}  exit={exit_code if exit_code is not None else '-'}  {detail}\n"
    )
    with paths["errors_log"].open("a", encoding="utf-8") as fh:
        fh.write(line)


def write_report(
    hra: str, base: Path, *,
    mapping: list[dict[str, Any]],
    mapping_source: str,
    dl_result: dict[str, Any],
    md5_result: dict[str, Any],
    link_result: dict[str, dict[str, Any]],
    orphans: dict[str, list[str]],
) -> Path:
    """Write <root>/staging_report.json. Returns the path."""
    paths = _gsa_paths(base, hra)
    paths["root"].mkdir(parents=True, exist_ok=True)

    # Build per-HRX sample blocks
    samples_by_hrx: dict[str, dict[str, Any]] = {}
    for row in mapping:
        hrx = row["hrx"]
        s = samples_by_hrx.setdefault(hrx, {
            "hrx": hrx, "hrs": row["hrs"], "biosample": row["biosample"],
            "sample_title": row["sample_title"],
            "hrrs": [], "n_lanes": 0, "total_bytes": 0,
            "fastq_raw_subdir": hrx,
            "links_type": link_result.get(hrx, {}).get("links_type", "none"),
            "all_files_ok": True,
        })
        s["hrrs"].append(row["hrr"])
        s["n_lanes"] = len(s["hrrs"])

    # Aggregate bytes from md5 ok entries
    by_hrr_bytes: dict[str, int] = {}
    for r in md5_result.get("ok", []):
        by_hrr_bytes[r["hrr"]] = by_hrr_bytes.get(r["hrr"], 0) + int(r.get("size_bytes", 0))
    hrr_to_hrx = {r["hrr"]: r["hrx"] for r in mapping}
    for hrr, b in by_hrr_bytes.items():
        hrx = hrr_to_hrx.get(hrr)
        if hrx and hrx in samples_by_hrx:
            samples_by_hrx[hrx]["total_bytes"] += b

    # Build failures block (md5 + download + missing)
    failures: list[dict[str, Any]] = []
    for f in md5_result.get("failed", []):
        hrx = hrr_to_hrx.get(f["hrr"], "")
        url = f"{GSA_DOWNLOAD_ROOT}/{hra}/{f['hrr']}/{f['filename']}"
        failures.append({
            "hrr": f["hrr"], "hrx": hrx, "stage": "md5",
            "file": f["filename"],
            "expected_md5": f.get("expected_md5"),
            "actual_md5": f.get("actual_md5"),
            "size_bytes": f.get("size_bytes"),
            "url": url,
            "first_seen": now_iso(),
            "last_seen": now_iso(),
            "remediation_hint": "transient: re-run with --retry; persistent: report to GSA helpdesk",
        })
    for f in md5_result.get("missing", []):
        hrx = hrr_to_hrx.get(f["hrr"], "")
        url = f"{GSA_DOWNLOAD_ROOT}/{hra}/{f['hrr']}/{f['filename']}"
        failures.append({
            "hrr": f["hrr"], "hrx": hrx, "stage": "missing",
            "file": f["filename"],
            "expected_md5": f.get("expected_md5"),
            "url": url,
            "first_seen": now_iso(),
            "last_seen": now_iso(),
            "remediation_hint": "re-run with --retry; if persistent, file may have been removed from GSA",
        })
    for f in dl_result.get("failures", []):
        hrx = hrr_to_hrx.get(f["hrr"], "")
        url = f"{GSA_DOWNLOAD_ROOT}/{hra}/{f['hrr']}/{f['file']}"
        failures.append({
            "hrr": f["hrr"], "hrx": hrx, "stage": "download",
            "file": f["file"],
            "url": url,
            "detail": f.get("detail", ""),
            "first_seen": now_iso(),
            "last_seen": now_iso(),
            "remediation_hint": "transient: re-run with --retry",
        })

    # Mark failed samples
    failed_hrrs = {f["hrr"] for f in failures}
    for hrx, s in samples_by_hrx.items():
        if any(h in failed_hrrs for h in s["hrrs"]):
            s["all_files_ok"] = False

    # Warnings: orphan HRRs
    warnings_list: list[dict[str, Any]] = []
    for hrr in orphans.get("orphan_on_server", []):
        warnings_list.append({
            "hrr": hrr, "stage": "metadata",
            "reason": "orphan_hrr_not_in_mapping",
        })
    for hrr in orphans.get("missing_on_server", []):
        warnings_list.append({
            "hrr": hrr, "stage": "metadata",
            "reason": "mapping_hrr_missing_on_server",
        })

    fastq_raw_dir = str(paths["fastq_raw"])
    output_dir_hint = f"results/{hra}_<TIMESTAMP>"
    report = {
        "accession": hra,
        "staged_at": now_iso(),
        "metadata_source": mapping_source,
        "download_tool": dl_result.get("tool", "unknown"),
        "n_hrr_total": len({r["hrr"] for r in mapping}),
        "n_hrr_ok": len({r["hrr"] for r in md5_result.get("ok", [])}),
        "n_hrr_failed": len({f["hrr"] for f in failures}),
        "n_hrx_samples": len(samples_by_hrx),
        "fastq_raw_dir": fastq_raw_dir,
        "next_command": (
            f"nextflow run workflows/upstream.nf --start_step fastq "
            f"--fastq_input_dir {fastq_raw_dir} --outdir {output_dir_hint}"
        ),
        "samples": list(samples_by_hrx.values()),
        "failures": failures,
        "warnings": warnings_list,
    }
    paths["report"].write_text(json.dumps(report, indent=2))
    return paths["report"]


# ── Server discovery ───────────────────────────────────────────────────────
_HRR_DIR_RE = re.compile(r'href=["\'](HRR\d+)/["\']', re.IGNORECASE)


def list_server_hrrs(hra: str) -> list[str]:
    """Return sorted HRR accessions found in the GSA directory listing.

    Returns [] on any network error or 404.
    """
    url = f"{GSA_DOWNLOAD_ROOT}/{hra}/"
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
        return []
    seen = sorted(set(_HRR_DIR_RE.findall(html)))
    return seen


# ── CLI ────────────────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage a GSA-Human study (HRA*) for the scforge-release upstream workflow.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("accession", help="HRA accession, e.g. HRA003921")
    p.add_argument("--base", type=Path, default=DEFAULT_BASE,
                   help=f"GSA-Human archive root (default: {DEFAULT_BASE})")
    p.add_argument("--only", choices=["all", "metadata", "download", "verify", "link", "report"],
                   default="all", help="Run only one stage (default: all)")
    p.add_argument("--mapping-tsv", type=Path, default=None,
                   help="User-supplied HRR->HRX mapping TSV (bypasses GSA metadata resolution)")
    p.add_argument("--refresh-metadata", action="store_true",
                   help="Re-resolve metadata even if hrr_to_hrx_mapping.tsv is cached")
    p.add_argument("--retry", action="store_true",
                   help="Re-run download+verify limited to raw/redownload.txt entries")
    p.add_argument("--hrr-filter", default="",
                   help="Comma-separated HRR accessions to restrict processing to "
                        "(useful for smoke tests)")
    p.add_argument("--max-concurrent", type=int, default=DEFAULT_MAX_CONCURRENT,
                   help=f"aria2c -j value, parallel files (default: {DEFAULT_MAX_CONCURRENT})")
    return p


def _post_parse(args: argparse.Namespace) -> argparse.Namespace:
    if isinstance(args.hrr_filter, str):
        args.hrr_filter = [x.strip() for x in args.hrr_filter.split(",") if x.strip()]
    return args


def _load_retry_hrrs(hra: str, base: Path) -> list[str]:
    """Read raw/redownload.txt to get HRRs needing retry (deduped)."""
    paths = _gsa_paths(base, hra)
    if not paths["redownload_txt"].exists():
        return []
    hrrs: list[str] = []
    for ln in paths["redownload_txt"].read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        hrr = ln.split("/")[0]
        if _HRR_RE.match(hrr) and hrr not in hrrs:
            hrrs.append(hrr)
    return hrrs


def _redownload_files(hra: str, base: Path) -> list[Path]:
    """The files listed in raw/redownload.txt (``HRR/filename`` lines) that exist on disk."""
    paths = _gsa_paths(base, hra)
    if not paths["redownload_txt"].exists():
        return []
    out: list[Path] = []
    for ln in paths["redownload_txt"].read_text().splitlines():
        ln = ln.strip()
        if "/" not in ln:
            continue
        hrr, filename = ln.split("/", 1)
        f = safe_raw_path(paths["raw"], hrr, filename)
        if f is not None and f.is_file() and not f.is_symlink():
            out.append(f)
    return out


def print_banner(hra: str, base: Path, report_path: Path) -> None:
    """Write the SLURM stdout summary banner."""
    if not report_path.exists():
        return
    data = json.loads(report_path.read_text())
    print()
    print("==================================================================")
    print(f"STAGING SUMMARY — {hra} — {data.get('staged_at', '?')}")
    print("==================================================================")
    print(f"Total HRRs:         {data.get('n_hrr_total', 0)}")
    print(f"Succeeded:          {data.get('n_hrr_ok', 0)}  ✓")
    by_stage: dict[str, int] = {}
    for f in data.get("failures", []):
        by_stage[f["stage"]] = by_stage.get(f["stage"], 0) + 1
    for stage in ("download", "md5", "missing"):
        print(f"Failed ({stage.upper()}):  {by_stage.get(stage, 0)}")
    if data.get("failures"):
        print("\nFailures (see staging_errors.log + staging_report.json):")
        for f in data["failures"]:
            print(f"  ✗ {f['hrr']:11}  {f['stage']:8}  {f.get('file', '-')}")
        print("\nRe-run to retry failures only:")
        print(f"  stage_gsa_study.py {hra} --retry")
    print("\nNext step (proceed with successful samples):")
    print("  nextflow run workflows/upstream.nf --start_step fastq \\")
    print(f"    --fastq_input_dir {data.get('fastq_raw_dir', '')} \\")
    print(f"    --outdir results/{hra}_$(date +%Y%m%d_%H%M%S)")
    print("==================================================================")


def main(argv: Optional[list[str]] = None) -> int:
    _ensure_ssl_trust()
    _install_default_opener()
    args = _post_parse(build_parser().parse_args(argv))
    hra = args.accession
    base = args.base

    # Step: metadata
    mapping, mapping_source = resolve_metadata(
        hra, base,
        refresh=args.refresh_metadata,
        mapping_tsv=args.mapping_tsv,
    )
    print(f"  metadata: {len(mapping)} mapping rows (source={mapping_source})", flush=True)

    if args.only == "metadata":
        return 0

    # Discover HRRs on server; cross-check with mapping
    server_hrrs = list_server_hrrs(hra)
    orphans = detect_orphans(mapping, server_hrrs)
    if orphans["orphan_on_server"]:
        for h in orphans["orphan_on_server"]:
            append_error(hra, base, level="WARN", stage="metadata",
                         accession=h, detail="orphan_hrr_not_in_mapping")
    if orphans["missing_on_server"]:
        for h in orphans["missing_on_server"]:
            append_error(hra, base, level="ERROR", stage="metadata",
                         accession=h, detail="mapping_hrr_missing_on_server")

    # Determine which HRRs to process
    if args.retry:
        hrr_list = _load_retry_hrrs(hra, base)
        print(f"  retry: {len(hrr_list)} HRRs from redownload.txt", flush=True)
    else:
        hrr_list = [r["hrr"] for r in mapping if r["hrr"] in set(server_hrrs)]
        seen: set[str] = set()
        hrr_list = [h for h in hrr_list if not (h in seen or seen.add(h))]
    if args.hrr_filter:
        keep = set(args.hrr_filter)
        hrr_list = [h for h in hrr_list if h in keep]
    print(f"  processing: {len(hrr_list)} HRRs", flush=True)

    # md5sum.txt (independent of download tool)
    download_md5sum_txt(hra, base)

    # Step: download. A retry starts from a clean slate for the files that failed (a corrupt file on disk would be skipped as present).
    if args.retry:
        for name in _redownload_files(hra, base):
            name.unlink()
    dl_result: dict[str, Any] = {"tool": "skipped", "n_attempted": 0, "failures": []}
    if args.only in ("all", "download"):
        dl_result = download_runs(hra, base, hrr_list, max_concurrent=args.max_concurrent)
        for f in dl_result.get("failures", []):
            append_error(
                hra, base, level="ERROR", stage="download",
                accession=f["hrr"], file=f.get("file", "-"),
                detail=str(f.get("detail", ""))[:200],
            )
    if args.only == "download":
        return 0 if not dl_result.get("failures") else 1

    # Step: verify
    md5_result: dict[str, Any] = {"ok": [], "failed": [], "missing": [], "warnings": []}
    if args.only in ("all", "verify"):
        md5_result = verify_md5(hra, base, hrr_list)
        for f in md5_result["failed"]:
            append_error(
                hra, base, level="ERROR", stage="md5",
                accession=f["hrr"], file=f["filename"],
                detail=f"expected={f['expected_md5']} got={f['actual_md5']}",
            )
        for f in md5_result["missing"]:
            append_error(
                hra, base, level="ERROR", stage="missing",
                accession=f["hrr"], file=f["filename"],
                detail="file_missing_after_download",
            )
    if args.only == "verify":
        return 0 if not (md5_result["failed"] or md5_result["missing"]) else 1

    # Step: link
    link_result: dict[str, dict[str, Any]] = {}
    if args.only in ("all", "link"):
        if args.only == "all":
            bad_hrrs = {r["hrr"] for r in md5_result["failed"] + md5_result["missing"]}
            ok_hrrs = {r["hrr"] for r in md5_result["ok"]} - bad_hrrs       # an HRR is linked only when every one of its files passed
            link_mapping = [r for r in mapping if r["hrr"] in ok_hrrs]
            for w in md5_result["warnings"]:
                print(f"  WARNING: {w}", flush=True)
        else:
            link_mapping = mapping
        link_result = link_for_cellranger(base, hra, link_mapping)
    if args.only == "link":
        return 0

    # Step: report (always runs when --only in {"all", "report"})
    if args.only in ("all", "report"):
        report_path = write_report(
            hra, base,
            mapping=mapping, mapping_source=mapping_source,
            dl_result=dl_result, md5_result=md5_result, link_result=link_result,
            orphans=orphans,
        )
        print_banner(hra, base, report_path)

    failed_count = (len(md5_result.get("failed", [])) + len(md5_result.get("missing", [])) + len(dl_result.get("failures", []))
                    + len(md5_result.get("warnings", [])))
    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
