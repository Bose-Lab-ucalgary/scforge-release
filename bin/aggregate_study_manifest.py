#!/usr/bin/env python3
"""
Aggregate per-study run TSVs from resolve_study.py into:
  - study_srr_manifest.tsv : per-run rows for all studies (incl. excluded for audit)
  - study_srx_manifest.tsv : per-SRX rows (included only)
  - study_srx_records.json : list of records, one per SRX, with all SRRs + URLs
                             (consumed directly by DOWNLOAD_FASTQ)
  - study_resolution_report.json : aggregated counts + per-study summaries

Exits with code 2 if --fail-on-empty and any study is empty. Two distinct cases
are reported separately in the aggregated report:
  - resolver_empty_studies : total_runs == 0 (ENA + pysradb both returned no data;
                             typically transient network or rate-limit failures)
  - filter_empty_studies   : total_runs > 0 but included_count == 0 (resolver got
                             rows, but the single-cell filter excluded all of them)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Must stay in sync with resolve_study.TSV_COLUMNS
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


def read_tsv(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def expand_paths(patterns: list[str]) -> list[str]:
    out: list[str] = []
    for p in patterns:
        if any(ch in p for ch in "*?["):
            out.extend(sorted(glob.glob(p)))
        else:
            out.append(p)
    return [x for x in out if Path(x).is_file()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-tsvs", nargs="+", required=True, help="Per-study TSVs (resolve_study.py outputs)")
    ap.add_argument("--in-reports", nargs="+", required=True, help="Per-study JSON reports")
    ap.add_argument("--out-srr-manifest", required=True)
    ap.add_argument("--out-srx-manifest", required=True)
    ap.add_argument("--out-records-json", required=True)
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--fail-on-empty", action="store_true",
                    help="Exit 2 if any requested study yielded zero included runs")
    args = ap.parse_args(argv)

    tsvs = expand_paths(args.in_tsvs)
    reports = expand_paths(args.in_reports)

    # ── Load per-study reports ─────────────────────────────────────────────
    # Distinguish two failure modes:
    #   - resolver_empty: total_runs == 0 (ENA + pysradb both returned nothing;
    #     usually a transient network/rate-limit issue worth retrying)
    #   - filter_empty:   total_runs > 0 but included_count == 0 (resolver got
    #     data but every run was filtered out as non-single-cell)
    per_study: list[dict[str, Any]] = []
    resolver_empty: list[str] = []
    filter_empty: list[str] = []
    for p in reports:
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        per_study.append(d)
        sid = d.get("study_id", Path(p).stem)
        total = d.get("total_runs", 0)
        included = d.get("included_count", 0)
        if total == 0:
            resolver_empty.append(sid)
        elif included == 0:
            filter_empty.append(sid)
    empty_studies = resolver_empty + filter_empty

    # ── Load all run rows ──────────────────────────────────────────────────
    all_rows: list[dict[str, str]] = []
    for p in tsvs:
        all_rows.extend(read_tsv(p))

    # Dedupe by run_accession; keep first occurrence, record duplicates
    seen: dict[str, dict[str, str]] = {}
    dup_studies: dict[str, list[str]] = defaultdict(list)
    for r in all_rows:
        run = (r.get("run_accession") or "").strip()
        if not run:
            continue
        if run in seen:
            other = seen[run].get("requested_study_id", "")
            this = r.get("requested_study_id", "")
            if this and other and this != other and this not in dup_studies[run]:
                dup_studies[run].append(this)
            continue
        seen[run] = r

    rows_unique = list(seen.values())

    # Write per-SRR manifest (all runs, including excluded, for audit)
    with open(args.out_srr_manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TSV_COLUMNS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows_unique:
            w.writerow({c: r.get(c, "") for c in TSV_COLUMNS})

    # ── Group included rows by SRX ─────────────────────────────────────────
    included = [r for r in rows_unique if r.get("filter_decision") == "include"]
    srx_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in included:
        srx = (r.get("experiment_accession") or "").strip() or r.get("run_accession", "")
        srx_groups[srx].append(r)

    # SRX manifest (one row per SRX, summary)
    srx_columns = [
        "experiment_accession",
        "requested_study_id",
        "study_accession",
        "sample_accession",
        "run_accessions",
        "n_runs",
        "library_strategy",
        "library_source",
        "instrument_platform",
        "instrument_model",
        "study_title",
        "sample_title",
        "ena_fastq_available",
        "sra_fallback_required",
    ]
    with open(args.out_srx_manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=srx_columns, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for srx, runs in sorted(srx_groups.items()):
            first = runs[0]
            run_ids = sorted({r.get("run_accession", "") for r in runs if r.get("run_accession")})
            ena_ok = all(bool(r.get("fastq_ftp")) for r in runs)
            sra_fallback = any(not r.get("fastq_ftp") for r in runs)
            w.writerow({
                "experiment_accession": srx,
                "requested_study_id": first.get("requested_study_id", ""),
                "study_accession": first.get("study_accession", ""),
                "sample_accession": first.get("sample_accession", ""),
                "run_accessions": "|".join(run_ids),
                "n_runs": str(len(run_ids)),
                "library_strategy": first.get("library_strategy", ""),
                "library_source": first.get("library_source", ""),
                "instrument_platform": first.get("instrument_platform", ""),
                "instrument_model": first.get("instrument_model", ""),
                "study_title": first.get("study_title", ""),
                "sample_title": first.get("sample_title", ""),
                "ena_fastq_available": "true" if ena_ok else "false",
                "sra_fallback_required": "true" if sra_fallback else "false",
            })

    # ── SRX records JSON (consumed by DOWNLOAD_FASTQ; one record per SRX) ──
    srx_records: list[dict[str, Any]] = []
    for srx, runs in sorted(srx_groups.items()):
        first = runs[0]
        runs_payload = []
        for r in sorted(runs, key=lambda x: x.get("run_accession", "")):
            urls = [u for u in (r.get("fastq_ftp") or "").split(";") if u.strip()]
            md5s = [u for u in (r.get("fastq_md5") or "").split(";") if u.strip()]
            sizes = [u for u in (r.get("fastq_bytes") or "").split(";") if u.strip()]
            runs_payload.append({
                "run_accession": r.get("run_accession", ""),
                "fastq_urls": urls,
                "fastq_md5": md5s,
                "fastq_bytes": sizes,
            })
        srx_records.append({
            "experiment_accession": srx,
            "requested_study_id": first.get("requested_study_id", ""),
            "study_accession": first.get("study_accession", ""),
            "sample_accession": first.get("sample_accession", ""),
            "library_strategy": first.get("library_strategy", ""),
            "instrument_platform": first.get("instrument_platform", ""),
            "study_title": first.get("study_title", ""),
            "sample_title": first.get("sample_title", ""),
            "runs": runs_payload,
        })

    with open(args.out_records_json, "w", encoding="utf-8") as fh:
        json.dump(srx_records, fh, indent=2)

    # ── Aggregate report ───────────────────────────────────────────────────
    total_runs = sum(s.get("total_runs", 0) for s in per_study)
    included_count = len(included)
    excluded_count = sum(1 for r in rows_unique if r.get("filter_decision") == "exclude")
    ena_avail = sum(1 for r in included if r.get("fastq_ftp"))
    sra_fallback_runs = sum(1 for r in included if not r.get("fastq_ftp"))
    report = {
        "study_count": len(per_study),
        "studies": per_study,
        "total_runs_across_studies": total_runs,
        "included_run_count": included_count,
        "excluded_run_count": excluded_count,
        "included_srx_count": len(srx_groups),
        "ena_fastq_available_count": ena_avail,
        "sra_fallback_required_count": sra_fallback_runs,
        "cross_study_duplicate_srrs": {k: v for k, v in dup_studies.items()},
        "empty_studies": empty_studies,
        "resolver_empty_studies": resolver_empty,
        "filter_empty_studies": filter_empty,
    }
    with open(args.out_report, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(
        f"Aggregated: studies={len(per_study)}, runs_total={total_runs}, "
        f"included={included_count}, excluded={excluded_count}, "
        f"srx={len(srx_groups)}, ena_ok={ena_avail}, sra_fallback={sra_fallback_runs}",
        flush=True,
    )
    if dup_studies:
        print(f"WARNING: {len(dup_studies)} SRRs appear in multiple studies", file=sys.stderr)
    if empty_studies and args.fail_on_empty:
        msgs = []
        if resolver_empty:
            msgs.append(
                f"resolver returned zero rows for {len(resolver_empty)} study(ies) "
                f"(likely transient network/rate-limit failure): {','.join(resolver_empty)}"
            )
        if filter_empty:
            msgs.append(
                f"single-cell filter excluded every run for {len(filter_empty)} "
                f"study(ies): {','.join(filter_empty)}"
            )
        print("ERROR: " + " | ".join(msgs), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
