#!/usr/bin/env python3
"""
Resolve a single study accession (GSE / SRP / PRJNA / PRJEB) to a list of SRA runs,
apply an inclusive single-cell filter, and attach ENA FASTQ URLs per run.

Filter policy (inclusion-biased; never miss a real single-cell run):
  1. sc-keyword in any title field           -> include  (force-include; overrides exclusions)
  2. ATAC-Seq with sc/multiome hint          -> include  (sc_atac_override)
  3. strategy in exclude list, no sc hint    -> exclude
  4. strategy missing/empty                  -> include  (uncertain -> include)
  5. strategy in include list                -> include
  6. strategy unknown (neither list)         -> include  (default-include)

Outputs:
  --out-tsv     : per-run TSV (one row per SRR; ALL rows including excluded for audit)
  --out-report  : JSON summary (counts, excluded reasons)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from typing import Any, Iterable

# Exit code used when resolution returns zero rows AND no per-step success indicator
# is set. Non-zero so Nextflow's errorStrategy 'retry' on RESOLVE_STUDY can kick in
# against transient network/rate-limit failures rather than silently propagating an
# empty study downstream.
EXIT_RESOLVER_EMPTY = 3

ENA_FILEREPORT = "https://www.ebi.ac.uk/ena/portal/api/filereport"
ENA_FIELDS = "run_accession,experiment_accession,sample_accession,study_accession,fastq_ftp,fastq_md5,fastq_bytes,library_strategy,library_source,library_selection,library_name,instrument_platform,instrument_model,experiment_title,study_title,sample_title,read_count,base_count"


# ── Filter ─────────────────────────────────────────────────────────────────
def _norm(s: Any) -> str:
    if s is None:
        return ""
    return str(s).strip()


def _build_keyword_regex(csv_keywords: str) -> re.Pattern:
    raw = [k.strip() for k in (csv_keywords or "").split(",") if k.strip()]
    if not raw:
        return re.compile(r"$^")  # never matches
    parts = []
    for kw in raw:
        kw_lc = kw.lower()
        if re.fullmatch(r"[a-z0-9]+", kw_lc):
            parts.append(rf"\b{re.escape(kw_lc)}\b")
        else:
            parts.append(re.escape(kw_lc))
    return re.compile("|".join(parts), re.IGNORECASE)


_ATAC_SC_RE = re.compile(r"scatac|single[\s\-]?cell[\s\-]?atac|multiome|10x.*atac", re.IGNORECASE)


def classify(
    row: dict[str, Any],
    include_strategies: set[str],
    exclude_strategies: set[str],
    sc_keyword_re: re.Pattern,
) -> tuple[str, str]:
    """Return ('include'|'exclude', reason)."""
    strategy = _norm(row.get("library_strategy"))
    text = " ".join(
        _norm(row.get(f))
        for f in ("study_title", "experiment_title", "sample_title", "library_name")
    ).lower()

    m = sc_keyword_re.search(text)
    if m:
        return "include", f"sc_keyword:{m.group(0)}"

    if strategy.lower() == "atac-seq" and _ATAC_SC_RE.search(text):
        return "include", "sc_atac_override"

    if strategy and strategy in exclude_strategies:
        return "exclude", f"excluded_strategy:{strategy}"

    if not strategy or strategy in ("-", "None", "NA", "N/A"):
        return "include", "strategy_unspecified"

    if strategy in include_strategies:
        return "include", f"included_strategy:{strategy}"

    return "include", "strategy_unknown_default_include"


# ── ENA filereport ─────────────────────────────────────────────────────────
def fetch_ena_filereport(accession: str, retries: int = 3) -> list[dict[str, str]]:
    """
    Query the ENA filereport API for a study/run/experiment accession.
    Returns a list of dicts (one per run). Empty list on persistent failure.
    """
    params = {
        "accession": accession,
        "result": "read_run",
        "fields": ENA_FIELDS,
        "format": "tsv",
    }
    url = f"{ENA_FILEREPORT}?{urllib.parse.urlencode(params)}"
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                text = resp.read().decode("utf-8", errors="replace")
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if not lines:
                return []
            header = lines[0].split("\t")
            rows: list[dict[str, str]] = []
            for ln in lines[1:]:
                vals = ln.split("\t")
                if len(vals) < len(header):
                    vals = vals + [""] * (len(header) - len(vals))
                rows.append({header[i]: vals[i] for i in range(len(header))})
            return rows
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2 * (attempt + 1))
    print(f"  ENA filereport failed for {accession}: {last_err}", file=sys.stderr)
    return []


# ── pysradb resolution ─────────────────────────────────────────────────────
def gse_to_srp(study_id: str) -> str | None:
    """Map GEO series -> SRA study via pysradb (lazy import)."""
    try:
        from pysradb import SRAweb  # type: ignore
    except ImportError:
        print("ERROR: pysradb is required for GSE resolution. Install with `pip install pysradb`.", file=sys.stderr)
        return None
    db = SRAweb()
    try:
        df = db.gse_to_srp(study_id)
    except Exception as e:  # noqa: BLE001
        print(f"  gse_to_srp({study_id}) failed: {e}", file=sys.stderr)
        return None
    if df is None or df.empty:
        return None
    for col in ("study_accession", "SRA_study", "srp"):
        if col in df.columns:
            val = str(df[col].iloc[0]).strip()
            if val:
                return val
    return None


def resolve_study(study_id: str) -> list[dict[str, str]]:
    """
    Resolve a study accession to run-level rows enriched with ENA FASTQ URLs.

    Strategy:
      - For GSE: pysradb -> SRP, then ENA filereport(SRP).
      - For SRP/PRJ*: ENA filereport(study_id) directly.
      - ENA is authoritative for FASTQ URLs; if the filereport returns rows we
        use them. If ENA returns nothing but pysradb has metadata, fall back
        to pysradb rows with empty fastq_ftp (DOWNLOAD_FASTQ then takes the
        SRA fallback path per run).
    """
    sid = study_id.strip()
    target = sid
    if sid.upper().startswith("GSE"):
        srp = gse_to_srp(sid)
        if srp:
            target = srp
        else:
            print(f"  WARNING: could not map {sid} -> SRP via pysradb; querying ENA with {sid} directly", file=sys.stderr)

    ena_rows = fetch_ena_filereport(target)
    if ena_rows:
        # Stamp the original requested study ID for traceability
        for r in ena_rows:
            r.setdefault("requested_study_id", sid)
        return ena_rows

    # Fallback: try pysradb sra_metadata directly.
    # NCBI throttles aggressively when many RESOLVE_STUDY tasks land at once,
    # so jitter and retry with exponential backoff on rate-limit errors.
    try:
        from pysradb import SRAweb  # type: ignore
        # Randomized initial jitter to stagger parallel callers
        time.sleep(random.uniform(0.5, 5.0))
        db = SRAweb()
        df = None
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                df = db.sra_metadata(target, detailed=True)
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                msg = str(e).lower()
                if "rate limit" in msg or "too many requests" in msg or "429" in msg:
                    # Long backoff specifically for rate limits: 30s, 60s, 120s
                    backoff = 30 * (2 ** attempt) + random.uniform(0, 5)
                    print(
                        f"  pysradb rate-limited on {target} (attempt {attempt + 1}/3); "
                        f"sleeping {backoff:.1f}s",
                        file=sys.stderr,
                    )
                    time.sleep(backoff)
                else:
                    # Non-rate-limit error: short backoff
                    time.sleep(2 * (attempt + 1))
        if df is None:
            print(f"  pysradb sra_metadata({target}) failed: {last_err}", file=sys.stderr)
            return []
        if df.empty:
            return []
        rows: list[dict[str, str]] = []
        # pysradb column names vary; normalize a subset to ENA-equivalent keys
        col_map = {
            "run_accession": ["run_accession", "Run", "run_alias"],
            "experiment_accession": ["experiment_accession", "Experiment"],
            "sample_accession": ["sample_accession", "Sample", "biosample"],
            "study_accession": ["study_accession", "SRAStudy", "study_alias"],
            "library_strategy": ["library_strategy"],
            "library_source": ["library_source"],
            "library_selection": ["library_selection"],
            "library_name": ["library_name"],
            "instrument_platform": ["instrument", "platform"],
            "instrument_model": ["instrument_model", "Model"],
            "experiment_title": ["experiment_title"],
            "study_title": ["study_title"],
            "sample_title": ["sample_title"],
            "read_count": ["spots", "read_count"],
            "base_count": ["bases", "base_count"],
        }
        for _, src_row in df.iterrows():
            out: dict[str, str] = {"fastq_ftp": "", "fastq_md5": "", "fastq_bytes": ""}
            for canon, candidates in col_map.items():
                for c in candidates:
                    if c in df.columns:
                        val = src_row.get(c, "")
                        if val is not None and str(val) and str(val).lower() != "nan":
                            out[canon] = str(val).strip()
                            break
                out.setdefault(canon, "")
            out["requested_study_id"] = sid
            rows.append(out)
        return rows
    except ImportError:
        print("ERROR: pysradb required for SRA fallback resolution", file=sys.stderr)
        return []


# ── Main ───────────────────────────────────────────────────────────────────
TSV_COLUMNS = [
    "requested_study_id",
    "study_accession",
    "experiment_accession",
    "sample_accession",
    "run_accession",
    "library_strategy",
    "library_source",
    "library_selection",
    "library_name",
    "instrument_platform",
    "instrument_model",
    "experiment_title",
    "study_title",
    "sample_title",
    "read_count",
    "base_count",
    "fastq_ftp",
    "fastq_md5",
    "fastq_bytes",
    "filter_decision",
    "filter_reason",
]


def write_tsv(rows: Iterable[dict[str, str]], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TSV_COLUMNS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in TSV_COLUMNS})


def write_report(study_id: str, rows: list[dict[str, str]], path: str) -> None:
    included = [r for r in rows if r.get("filter_decision") == "include"]
    excluded = [r for r in rows if r.get("filter_decision") == "exclude"]
    reason_counts: dict[str, int] = {}
    for r in rows:
        reason_counts[r.get("filter_reason", "")] = reason_counts.get(r.get("filter_reason", ""), 0) + 1
    n_ena = sum(1 for r in included if r.get("fastq_ftp"))
    n_sra_fallback = sum(1 for r in included if not r.get("fastq_ftp"))
    n_srx = len({r.get("experiment_accession", "") for r in included if r.get("experiment_accession")})
    report = {
        "study_id": study_id,
        "total_runs": len(rows),
        "included_count": len(included),
        "excluded_count": len(excluded),
        "included_srx_count": n_srx,
        "ena_fastq_available_count": n_ena,
        "sra_fallback_required_count": n_sra_fallback,
        "filter_reason_counts": reason_counts,
        "excluded_runs": [
            {"run": r.get("run_accession"), "reason": r.get("filter_reason")}
            for r in excluded
        ],
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)


def parse_csv_set(s: str) -> set[str]:
    return {x.strip() for x in (s or "").split(",") if x.strip()}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-id", required=True, help="GSE / SRP / PRJNA / PRJEB accession")
    p.add_argument("--out-tsv", required=True)
    p.add_argument("--out-report", required=True)
    p.add_argument("--include-strategies", required=True,
                   help="Comma-separated library_strategy values to include")
    p.add_argument("--exclude-strategies", required=True,
                   help="Comma-separated library_strategy values to exclude")
    p.add_argument("--sc-keywords", required=True,
                   help="Comma-separated keywords that force-include if found in titles")
    p.add_argument("--cache-dir", default="", help="Optional cache dir (reserved; not yet used)")
    p.add_argument(
        "--allow-empty",
        action="store_true",
        help="Exit 0 even when the resolver returns zero rows (default: exit "
             f"{EXIT_RESOLVER_EMPTY}, so Nextflow retries can recover transient "
             "network/rate-limit failures).",
    )
    args = p.parse_args(argv)

    include_set = parse_csv_set(args.include_strategies)
    exclude_set = parse_csv_set(args.exclude_strategies)
    sc_re = _build_keyword_regex(args.sc_keywords)

    print(f"Resolving study: {args.study_id}", flush=True)
    rows = resolve_study(args.study_id)

    # Classify each row (no-op if rows is empty)
    for r in rows:
        decision, reason = classify(r, include_set, exclude_set, sc_re)
        r["filter_decision"] = decision
        r["filter_reason"] = reason

    # Always write outputs so downstream Nextflow channels see the declared files,
    # even when we will exit non-zero (helps debugging on the failed work dir).
    write_tsv(rows, args.out_tsv)
    write_report(args.study_id, rows, args.out_report)

    n_total = len(rows)
    n_inc = sum(1 for r in rows if r["filter_decision"] == "include")
    print(f"  {args.study_id}: {n_inc}/{n_total} runs included after filter", flush=True)

    if not rows:
        print(
            f"ERROR: no runs resolved for {args.study_id} "
            "(both ENA filereport and pysradb returned no data — likely a transient "
            "network or rate-limit issue)",
            file=sys.stderr,
        )
        return 0 if args.allow_empty else EXIT_RESOLVER_EMPTY
    return 0


if __name__ == "__main__":
    sys.exit(main())
