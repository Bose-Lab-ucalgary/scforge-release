#!/usr/bin/env python3
"""
Build a master metadata sheet for all downloaded SRRs.

Sources (in priority order for each field):
  1. Existing SRA CSV files (geo_ids / geo_ids2)
  2. GSM SOFT files (characteristics_ch1 parsed as key:value pairs)
  3. NCBI efetch XML for SRRs not covered by any local CSV
"""

import csv
import json
import os
import re
import stat
import sys
import tempfile
import time
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

# ── Default paths ─────────────────────────────────────────────────────────
# Local GEO SRA-run CSVs / SOFT files are optional (--meta-root); without them every
# ID is looked up at NCBI.
_DEFAULT_OUT_DIR      = Path(".")


# ── Cache handling ─────────────────────────────────────────────────────────
# The caches (NCBI answers, GSM->GSE map, downloaded SOFT files) steer the metadata that is
# built, so they must not live in a shared directory nor be taken from another user.
class CacheError(RuntimeError):
    """A cache location that cannot be trusted."""


def default_cache_dir() -> Path:
    """Per-user cache directory (`$XDG_CACHE_HOME/scforge`, else `~/.cache/scforge`)."""
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "scforge"


def _check_owner(path: Path, st) -> None:
    if st.st_uid != os.getuid():
        raise CacheError(f"{path} is not owned by the current user (uid {st.st_uid}); refusing to use it")


def prepare_cache_dir(path: Path) -> Path:
    """Create the cache directory with mode 0700; refuse a symlink or a directory owned by someone else."""
    path = Path(path)
    if path.is_symlink():
        raise CacheError(f"{path} is a symlink; refusing to use it as a cache directory")
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    st = path.lstat()
    _check_owner(path, st)
    if st.st_mode & 0o077:
        os.chmod(path, 0o700)
    return path


def safe_cache_file(path: Path) -> bool:
    """True if `path` exists and is a regular file of ours; False if absent; CacheError otherwise."""
    path = Path(path)
    if not os.path.lexists(path):
        return False
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise CacheError(f"{path} is a symlink; refusing to load it as a cache file")
    _check_owner(path, st)
    if not stat.S_ISREG(st.st_mode):
        raise CacheError(f"{path} is not a regular file; refusing to load it")
    return True


def write_json_cache(path: Path, data) -> None:
    """Write via a private temp file and rename, so a planted symlink at `path` is replaced, never followed."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        if os.path.lexists(tmp):
            os.unlink(tmp)
        raise

# ── NCBI efetch helpers ────────────────────────────────────────────────────
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

def _parse_runinfo_xml(xml_text: bytes, cache: dict, batch: list[str]) -> bool:
    """
    Parse <SraRunInfo><Row>…</Row></SraRunInfo> format returned by NCBI efetch
    runinfo XML and populate cache entries keyed by SRR accession. An id the response
    does not list is cached as ``{}`` (not at NCBI). Returns False, with the cache
    untouched, when the response cannot be parsed: a failed fetch is not cached.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return False

    # Each <Row> child element contains text-node fields (not attributes)
    for row_el in root.iter("Row"):
        acc = (row_el.findtext("Run") or "").strip()
        if not re.match(r"[SED]RR\d+$", acc):
            continue
        row: dict = {
            "Run":              acc,
            "ReleaseDate":      row_el.findtext("ReleaseDate", ""),
            "LoadDate":         row_el.findtext("LoadDate", ""),
            "spots":            row_el.findtext("spots", ""),
            "bases":            row_el.findtext("bases", ""),
            "avgLength":        row_el.findtext("avgLength", ""),
            "size_MB":          row_el.findtext("size_MB", ""),
            "Experiment":       row_el.findtext("Experiment", ""),
            "LibraryStrategy":  row_el.findtext("LibraryStrategy", ""),
            "LibrarySelection": row_el.findtext("LibrarySelection", ""),
            "LibrarySource":    row_el.findtext("LibrarySource", ""),
            "LibraryLayout":    row_el.findtext("LibraryLayout", ""),
            "Platform":         row_el.findtext("Platform", ""),
            "Model":            row_el.findtext("Model", ""),
            "SRAStudy":         row_el.findtext("SRAStudy", ""),
            "BioProject":       row_el.findtext("BioProject", ""),
            "Sample":           row_el.findtext("Sample", ""),
            "BioSample":        row_el.findtext("BioSample", ""),
            "SampleName":       row_el.findtext("SampleName", ""),
            "ScientificName":   row_el.findtext("ScientificName", ""),
        }
        cache[acc] = row

    for s in batch:
        cache.setdefault(s, {})
    return True


def ncbi_fetch_srr_metadata(srr_ids: list[str], cache: dict) -> dict[str, dict]:
    """
    Fetch SRA RunInfo XML directly by SRR accession (no esearch step needed).
    Batches of 50 keep the GET URL within limits.
    """
    to_fetch = [s for s in srr_ids if s not in cache]
    print(f"  Fetching {len(to_fetch)} SRRs from NCBI (already cached: {len(srr_ids)-len(to_fetch)})")

    BATCH = 50
    failed: set[str] = set()
    total = (len(to_fetch) + BATCH - 1) // BATCH
    for i in range(0, len(to_fetch), BATCH):
        batch = to_fetch[i:i+BATCH]
        print(f"    batch {i//BATCH+1}/{total} ({len(batch)} SRRs) …", end=" ", flush=True)
        fetch_url = (f"{EUTILS}/efetch.fcgi?db=sra&id="
                     + ",".join(batch) + "&rettype=runinfo&retmode=xml")
        try:
            with urllib.request.urlopen(fetch_url, timeout=120) as r:
                xml_text = r.read()
            before = len(cache)
            if _parse_runinfo_xml(xml_text, cache, batch):
                print(f"ok (+{len(cache)-before} rows)")
            else:
                print("ERROR: unparseable response", file=sys.stderr)
                failed.update(batch)
        except Exception as e:
            print(f"ERROR: {e}", file=sys.stderr)
            failed.update(batch)
        time.sleep(0.35)

    # an id whose fetch failed stays out of the cache, so the next run asks NCBI again
    for s in to_fetch:
        if s not in failed:
            cache.setdefault(s, {})

    return cache


# ── GSM SOFT parser ────────────────────────────────────────────────────────
def parse_soft_gsm(soft_path: Path) -> dict[str, dict]:
    """
    Returns {gsm_id: {characteristics…, title, source_name, series_id}}.
    Also collects Series title from any embedded ^SERIES block.
    """
    samples: dict[str, dict] = {}
    cur_gsm = None
    cur_data: dict = {}
    series_map: dict[str, str] = {}  # series_id -> title (from GSE soft files)

    with open(soft_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith("^SAMPLE"):
                if cur_gsm:
                    samples[cur_gsm] = cur_data
                cur_gsm = line.split("=", 1)[1].strip()
                cur_data = {}
            elif line.startswith("!Sample_title"):
                cur_data["sample_title"] = line.split("=", 1)[1].strip()
            elif line.startswith("!Sample_source_name_ch1"):
                cur_data["source_name"] = line.split("=", 1)[1].strip()
            elif line.startswith("!Sample_series_id"):
                cur_data["series_id"] = line.split("=", 1)[1].strip()
            elif line.startswith("!Sample_relation"):
                val = line.split("=", 1)[1].strip()
                if "BioProject" in val:
                    cur_data.setdefault("BioProject", re.search(r'PRJNA\d+', val) and
                                        re.search(r'PRJNA\d+', val).group())
                if "SRA" in val:
                    m = re.search(r'SRX\d+', val)
                    if m:
                        cur_data["Experiment"] = m.group()
            elif line.startswith("!Sample_characteristics_ch1"):
                val = line.split("=", 1)[1].strip()
                if ":" in val:
                    k, v = val.split(":", 1)
                    cur_data[k.strip().lower().replace(" ", "_")] = v.strip()
                else:
                    cur_data.setdefault("characteristics_other", []).append(val)

    if cur_gsm:
        samples[cur_gsm] = cur_data

    return samples


def parse_soft_gse_title(soft_path: Path) -> str:
    with open(soft_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!Series_title"):
                return line.split("=", 1)[1].strip()
    return ""


def parse_soft_family_titles(soft_path: Path) -> dict[str, str]:
    """Extract {gse: title} from a family SOFT file (contains ^SERIES blocks)."""
    titles: dict[str, str] = {}
    cur_series = None
    with open(soft_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith("^SERIES"):
                cur_series = line.split("=", 1)[1].strip()
            elif line.startswith("!Series_title") and cur_series:
                titles[cur_series] = line.split("=", 1)[1].strip()
                cur_series = None
    return titles


# ── CSV loader ─────────────────────────────────────────────────────────────
def load_sra_csvs(geo_dirs: list[Path]) -> tuple[dict[str, dict], dict[str, str]]:
    """
    Returns:
      srr_to_row: {srr: {csv fields…}}
      gsm_to_gse: {gsm: gse}  (derived from SampleName column)
    """
    srr_to_row: dict[str, dict] = {}
    gse_files_seen: set[str] = set()

    for geo_dir in geo_dirs:
        for csv_path in sorted(geo_dir.glob("*_SRA.csv")):
            gse = csv_path.stem.replace("_SRA", "")
            with open(csv_path, newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    srr = row.get("Run", "").strip()
                    if srr and srr not in srr_to_row:
                        row["GEO_Dataset"] = gse
                        srr_to_row[srr] = dict(row)

    return srr_to_row


def load_all_gsm_soft(geo_dirs: list[Path]) -> tuple[dict[str, dict], dict[str, str], dict[str, str]]:
    """
    Returns:
      gsm_meta:  {gsm: characteristics_dict}
      gsm_to_gse: {gsm: gse}
      gse_titles: {gse: title}
    """
    gsm_meta: dict[str, dict] = {}
    gsm_to_gse: dict[str, str] = {}
    gse_titles: dict[str, str] = {}

    for geo_dir in geo_dirs:
        for gse_soft in sorted(geo_dir.glob("*_GSE.soft")):
            gse = gse_soft.stem.replace("_GSE", "")
            gse_titles[gse] = parse_soft_gse_title(gse_soft)

        for gsm_soft in sorted(geo_dir.glob("*_GSM.soft")):
            gse = gsm_soft.stem.replace("_GSM", "")
            # Family SOFT files contain both series and sample sections
            family_titles = parse_soft_family_titles(gsm_soft)
            for g, title in family_titles.items():
                gse_titles.setdefault(g, title)
            # Prefer series extracted from the file over the stem-derived name
            if family_titles:
                gse = next(iter(family_titles))
            parsed = parse_soft_gsm(gsm_soft)
            for gsm, meta in parsed.items():
                if gsm not in gsm_meta:
                    gsm_meta[gsm] = meta
                    gsm_to_gse[gsm] = gse

    return gsm_meta, gsm_to_gse, gse_titles


# ── SRX → GSM mapping from SRA CSV SampleName field ───────────────────────
def build_srx_to_gsm(srr_to_row: dict[str, dict]) -> dict[str, str]:
    srx_to_gsm: dict[str, str] = {}
    for row in srr_to_row.values():
        srx = row.get("Experiment", "")
        gsm = row.get("SampleName", "")
        if srx and gsm and gsm.startswith("GSM"):
            srx_to_gsm[srx] = gsm
    return srx_to_gsm


# ── Master merge ───────────────────────────────────────────────────────────
CHAR_COLS = [
    "tissue", "tiisue", "subsite", "hpv_status", "hpv_status",
    "disease_stage", "disease_state", "patient_id", "sorting",
    "treatment", "stage", "grade", "site_of_origin", "cell_type",
    "cell_line", "primary_site", "lymph_node_involved",
    "source_name", "sample_title",
]
# deduplicated characteristic columns in output
CHAR_OUT = [
    "tissue", "hpv_status", "disease_stage", "disease_state",
    "subsite", "patient_id", "sorting", "treatment",
    "stage", "grade", "site_of_origin", "cell_type", "cell_line",
    "primary_site", "lymph_node_involved", "source_name", "sample_title",
]

OUTPUT_COLS = [
    "SRR", "GEO_Dataset", "GEO_Series_Title",
    "SRAStudy", "BioProject", "Experiment",
    "BioSample", "SampleName", "Sample",
    "Platform", "Model",
    "LibraryStrategy", "LibrarySelection", "LibrarySource", "LibraryLayout",
    "spots", "bases", "size_MB", "avgLength", "ReleaseDate",
    "ScientificName",
    # biological characteristics
    "tissue", "hpv_status", "disease_stage", "disease_state",
    "subsite", "patient_id", "sorting", "treatment",
    "stage", "grade", "site_of_origin", "cell_type", "cell_line",
    "primary_site", "lymph_node_involved",
    "source_name", "sample_title",
]


def build_master(
    downloaded: list[str],
    sra_rows: dict[str, dict],
    gsm_meta: dict[str, dict],
    gsm_to_gse: dict[str, str],
    gse_titles: dict[str, str],
    ncbi_cache: dict[str, dict],
) -> list[dict]:

    srx_to_gsm = build_srx_to_gsm(sra_rows)

    master = []
    for srr in downloaded:
        out: dict = {c: "" for c in OUTPUT_COLS}
        out["SRR"] = srr

        # ── SRA CSV data ──
        csv_row = sra_rows.get(srr, {})
        if not csv_row:
            csv_row = ncbi_cache.get(srr, {})

        out["GEO_Dataset"] = csv_row.get("GEO_Dataset", "")
        out["SRAStudy"]    = csv_row.get("SRAStudy", "")
        out["BioProject"]  = csv_row.get("BioProject", "")
        out["Experiment"]  = csv_row.get("Experiment", "")
        out["BioSample"]   = csv_row.get("BioSample", "")
        out["SampleName"]  = csv_row.get("SampleName", "")
        out["Sample"]      = csv_row.get("Sample", "")
        out["Platform"]    = csv_row.get("Platform", "")
        out["Model"]       = csv_row.get("Model", "")
        out["LibraryStrategy"]  = csv_row.get("LibraryStrategy", "")
        out["LibrarySelection"] = csv_row.get("LibrarySelection", "")
        out["LibrarySource"]    = csv_row.get("LibrarySource", "")
        out["LibraryLayout"]    = csv_row.get("LibraryLayout", "")
        out["spots"]       = csv_row.get("spots", "")
        out["bases"]       = csv_row.get("bases", "")
        out["size_MB"]     = csv_row.get("size_MB", "")
        out["avgLength"]   = csv_row.get("avgLength", "")
        out["ReleaseDate"] = csv_row.get("ReleaseDate", "")
        out["ScientificName"] = csv_row.get("ScientificName", "")

        # ── GSM / characteristics ──
        gsm = out["SampleName"] if out["SampleName"].startswith("GSM") else ""
        if not gsm:
            srx = out["Experiment"]
            gsm = srx_to_gsm.get(srx, "")
        # For NCBI-fetched rows the SampleName IS the GSM; backfill GEO_Dataset
        if gsm and not out["GEO_Dataset"]:
            out["GEO_Dataset"] = gsm_to_gse.get(gsm, "")

        if gsm and gsm in gsm_meta:
            meta = gsm_meta[gsm]
            # tissue: prefer "tissue" key, fall back to the "tiisue" spelling
            out["tissue"] = meta.get("tissue") or meta.get("tiisue") or ""
            for col in CHAR_OUT:
                if col not in ("tissue",) and meta.get(col):
                    out[col] = meta[col]
            # Normalize alternative keys → standard columns
            if not out["patient_id"]:
                out["patient_id"] = (meta.get("subject_id") or
                                     meta.get("individual") or "")
            if not out["hpv_status"]:
                out["hpv_status"] = (meta.get("hpv_state") or
                                     meta.get("hpv_status") or "")
            if not out["stage"]:
                out["stage"] = (meta.get("tumor_stage") or
                                meta.get("disease_stage") or "")
            if not out["tissue"] and meta.get("tissue_type"):
                out["tissue"] = meta["tissue_type"]
            # fill source_name and sample_title from SOFT if not in CSV
            if not out["source_name"]:
                out["source_name"] = meta.get("source_name", "")
            if not out["sample_title"]:
                out["sample_title"] = meta.get("sample_title", "")
            # backfill GEO_Dataset from gsm_to_gse if missing
            if not out["GEO_Dataset"]:
                out["GEO_Dataset"] = gsm_to_gse.get(gsm, "")

        # ── GEO Series title ──
        gse = out["GEO_Dataset"]
        out["GEO_Series_Title"] = gse_titles.get(gse, "")

        master.append(out)

    return master


# ── SRX groups JSON ───────────────────────────────────────────────────────
def build_srx_groups_json(master: list[dict]) -> list[dict]:
    """
    Build a list of {tracking_id, srrs, gsm, gse} dicts grouped by SRX.
    SRRs with no Experiment value use the SRR itself as tracking_id.
    """
    groups: dict[str, dict] = {}
    for row in master:
        srx = row.get("Experiment") or row["SRR"]
        if srx not in groups:
            groups[srx] = {
                "tracking_id": srx,
                "srrs": [],
                "gsm": row.get("SampleName", ""),
                "gse": row.get("GEO_Dataset", ""),
            }
        groups[srx]["srrs"].append(row["SRR"])
    # Sort SRR lists for deterministic lane assignment
    for g in groups.values():
        g["srrs"].sort()
    return list(groups.values())


# ── Main ───────────────────────────────────────────────────────────────────
def _parse_args():
    import argparse
    ap = argparse.ArgumentParser(
        description="Build SRR master metadata sheet and SRX groups JSON."
    )
    ap.add_argument(
        "--srr-ids", default="",
        help="Comma-separated SRR/SRX IDs to process (overrides SRA dir scan)."
    )
    ap.add_argument(
        "--srr-ids-file", default="",
        help="File with one SRR/SRX ID per line (overrides SRA dir scan)."
    )
    ap.add_argument(
        "--sra-dir", default="",
        help="Directory of *.sra files to scan when no IDs are given."
    )
    ap.add_argument(
        "--meta-root", default="",
        help="Optional directory holding geo_ids/ and geo_ids2/ (GEO *_SRA.csv, *_GSE.soft); "
             "without it every ID is looked up at NCBI."
    )
    ap.add_argument(
        "--out-csv", default="",
        help="Output CSV path (default: ./srr_master_metadata.csv)."
    )
    ap.add_argument(
        "--out-groups-json", default="",
        help="Output SRX groups JSON path (default: <out_csv_dir>/srx_groups.json)."
    )
    ap.add_argument(
        "--cache-dir", default="",
        help="Private directory for ncbi_fetch_cache.json, gsm_to_gse.json and new_soft_files/ "
             "(default: ~/.cache/scforge, mode 0700; never a shared directory)."
    )
    return ap.parse_args()


def main():
    args = _parse_args()

    # Resolve paths from args or defaults
    try:
        cache_dir = prepare_cache_dir(Path(args.cache_dir) if args.cache_dir else default_cache_dir())
        # Fail before any work if a cache file we would read cannot be trusted.
        have_cache = safe_cache_file(cache_dir / "ncbi_fetch_cache.json")
        have_gsm_gse = safe_cache_file(cache_dir / "gsm_to_gse.json")
        new_soft_dir = cache_dir / "new_soft_files"
        if new_soft_dir.exists() or new_soft_dir.is_symlink():
            if new_soft_dir.is_symlink() or new_soft_dir.lstat().st_uid != os.getuid():
                raise CacheError(f"{new_soft_dir} is a symlink or not owned by the current user; refusing to use it")
    except CacheError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
    CACHE_JSON   = cache_dir / "ncbi_fetch_cache.json"
    GSM_GSE_JSON = cache_dir / "gsm_to_gse.json"

    geo_dirs     = ([Path(args.meta_root) / "geo_ids", Path(args.meta_root) / "geo_ids2"]
                    if args.meta_root else [])

    out_csv = Path(args.out_csv) if args.out_csv else (_DEFAULT_OUT_DIR / "srr_master_metadata.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    out_groups = Path(args.out_groups_json) if args.out_groups_json else (out_csv.parent / "srx_groups.json")

    # 1. Collect SRR IDs to process
    downloaded: list[str] = []

    if args.srr_ids_file:
        p = Path(args.srr_ids_file)
        if p.exists():
            downloaded = [l.strip() for l in p.read_text().splitlines() if l.strip()]
            print(f"  {len(downloaded)} IDs from --srr-ids-file")
        else:
            print(f"WARNING: --srr-ids-file not found: {p}", file=sys.stderr)
    elif args.srr_ids:
        downloaded = [x.strip() for x in args.srr_ids.split(",") if x.strip()]
        print(f"  {len(downloaded)} IDs from --srr-ids")

    # Default: scan SRA directory (original behaviour)
    if not downloaded:
        if not args.sra_dir:
            print("No IDs given: pass --srr-ids, --srr-ids-file or --sra-dir.", file=sys.stderr)
            sys.exit(1)
        print("Scanning SRA directory…")
        sra_dir = Path(args.sra_dir)
        downloaded = sorted(
            p.stem for p in sra_dir.glob("*.sra")
            if p.suffix == ".sra" and p.stem.startswith("SRR")
        )
        print(f"  {len(downloaded)} SRR files found")

    if not downloaded:
        print("No SRR IDs to process.", file=sys.stderr)
        sys.exit(1)

    # 2. Load existing SRA CSVs
    print("Loading SRA CSV files…")
    sra_rows = load_sra_csvs(geo_dirs)
    print(f"  {len(sra_rows)} SRR rows loaded from CSVs")

    # 3. Load GSM SOFT metadata
    print("Parsing GSM SOFT files…")
    soft_dirs = list(geo_dirs)
    if new_soft_dir.exists():
        soft_dirs.append(new_soft_dir)
    gsm_meta, gsm_to_gse, gse_titles = load_all_gsm_soft(soft_dirs)
    print(f"  {len(gsm_meta)} GSM samples loaded")
    print(f"  GEO datasets: {sorted(gse_titles.keys())}")

    if have_gsm_gse:
        with open(GSM_GSE_JSON) as fh:
            extra_gsm_gse: dict[str, str] = json.load(fh)
        added = 0
        for gsm, gse in extra_gsm_gse.items():
            if gse and gsm not in gsm_to_gse:
                gsm_to_gse[gsm] = gse
                added += 1
        print(f"  +{added} GSM→GSE mappings from external lookup")

    # 4. Identify SRRs missing from any CSV
    missing = [s for s in downloaded if s not in sra_rows]
    print(f"\n{len(missing)} SRRs not in any local CSV — will fetch from NCBI")

    # 5. Load / populate NCBI cache
    ncbi_cache: dict[str, dict] = {}
    if have_cache:
        with open(CACHE_JSON) as fh:
            ncbi_cache = json.load(fh)
        print(f"  Loaded {len(ncbi_cache)} entries from local cache")

    if missing:
        ncbi_cache = ncbi_fetch_srr_metadata(missing, ncbi_cache)
        write_json_cache(CACHE_JSON, ncbi_cache)
        print(f"  Cache saved ({len(ncbi_cache)} entries)")

    # 6. Build master table
    print("\nBuilding master metadata table…")
    master = build_master(downloaded, sra_rows, gsm_meta, gsm_to_gse, gse_titles, ncbi_cache)

    # 7. Write CSV
    print(f"Writing {out_csv} …")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(master)

    # 8. Write SRX groups JSON
    groups = build_srx_groups_json(master)
    print(f"Writing {out_groups} ({len(groups)} SRX groups)…")
    with open(out_groups, "w", encoding="utf-8") as fh:
        json.dump(groups, fh, indent=2)

    # 9. Summary
    from collections import Counter
    gse_counts = Counter(r["GEO_Dataset"] for r in master)
    print("\n── Summary ───────────────────────────────")
    print(f"  Total SRRs in sheet : {len(master)}")
    print(f"  SRX groups          : {len(groups)}")
    print(f"  GEO datasets covered: {len(gse_counts)}")
    for gse, cnt in sorted(gse_counts.items()):
        title = gse_titles.get(gse, "")[:60]
        print(f"    {gse or '(unknown)':12s}  {cnt:4d} SRRs  {title}")
    no_gse = sum(1 for r in master if not r["GEO_Dataset"])
    print(f"  No GEO dataset assigned: {no_gse}")
    print(f"\nOutput CSV  : {out_csv}")
    print(f"Output JSON : {out_groups}")


if __name__ == "__main__":
    main()
