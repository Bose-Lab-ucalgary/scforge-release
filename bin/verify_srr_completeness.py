#!/usr/bin/env python3
"""
Verify that a prepared Cell Ranger FASTQ directory contains exactly the SRRs
expected for a given SRX sample, according to srx_groups.json.

Outputs a JSON report per sample:
  {
    "sample_id": "SRX...",
    "expected_srrs": [...],
    "observed_lanes": N,
    "verify_pass": true/false/null,
    "verify_type": "full" | "lane_count" | "no_metadata",
    "missing_srrs": [...],
    "extra_srrs": [...],
    "notes": "..."
  }

verify_type:
  full        – filenames contain SRR prefixes; exact set comparison possible
  lane_count  – filenames lack SRR prefix; compared expected vs observed lane count
  no_metadata – no expected SRR list; report is informational only
"""

import argparse
import json
import re
import sys
from pathlib import Path


_RE_LANE = re.compile(r"_S\d+_L(\d{3})_(?:R[12]|I[12])_\d+\.fastq(?:\.gz)?$", re.I)
_RE_SRR  = re.compile(r"^(SRR\d+)")


def scan_fastq_dir(fastq_dir: Path) -> dict:
    """
    Scan a prepared FASTQ directory.
    Returns {srr_set, lane_set, all_names}.
    """
    srr_set: set[str] = set()
    lane_set: set[int] = set()
    all_names: list[str] = []

    for f in fastq_dir.iterdir():
        if not f.is_file():
            continue
        name = f.name
        if not re.search(r"\.fastq(\.gz)?$", name, re.I):
            continue
        all_names.append(name)
        m_lane = _RE_LANE.search(name)
        if m_lane:
            lane_set.add(int(m_lane.group(1)))
        m_srr = _RE_SRR.match(name)
        if m_srr:
            srr_set.add(m_srr.group(1))

    return {"srr_set": srr_set, "lane_set": lane_set, "all_names": all_names}


def verify_sample(sample_id: str, fastq_dir: Path, expected_srrs: list[str]) -> dict:
    report: dict = {
        "sample_id": sample_id,
        "expected_srrs": sorted(expected_srrs) if expected_srrs else [],
        "observed_lanes": 0,
        "verify_pass": None,
        "verify_type": "no_metadata",
        "missing_srrs": [],
        "extra_srrs": [],
        "notes": "",
    }

    if not fastq_dir.exists():
        report["notes"] = f"FASTQ directory not found: {fastq_dir}"
        report["verify_pass"] = False
        return report

    scan = scan_fastq_dir(fastq_dir)
    report["observed_lanes"] = len(scan["lane_set"])

    if not expected_srrs:
        report["verify_type"] = "no_metadata"
        report["notes"] = "No expected SRR list available; cannot verify completeness."
        return report

    expected_set = set(expected_srrs)

    if scan["srr_set"]:
        # Full verification: filenames contain SRR prefixes
        report["verify_type"] = "full"
        missing = sorted(expected_set - scan["srr_set"])
        extra   = sorted(scan["srr_set"] - expected_set)
        report["missing_srrs"] = missing
        report["extra_srrs"]   = extra
        report["verify_pass"]  = (len(missing) == 0)
        if missing:
            report["notes"] = f"Missing SRRs: {missing}"
        elif extra:
            report["notes"] = f"Extra SRRs observed (not in expected set): {extra}"
        else:
            report["notes"] = "All expected SRRs present."
    else:
        # Lane-count verification: compare expected SRR count vs observed lanes
        report["verify_type"] = "lane_count"
        n_expected = len(expected_set)
        n_observed = len(scan["lane_set"])
        report["verify_pass"] = (n_observed == n_expected)
        report["notes"] = (
            f"No SRR prefixes in filenames; compared lane count. "
            f"Expected {n_expected} lanes (one per SRR), observed {n_observed}."
        )

    return report


def load_groups_json(path: Path) -> dict[str, list[str]]:
    """Returns {tracking_id → [srr, ...]} from srx_groups.json."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {g["tracking_id"]: g.get("srrs", []) for g in data}


def main():
    ap = argparse.ArgumentParser(
        description="Verify prepared FASTQ directories against expected SRR lists."
    )
    ap.add_argument("--sample-id", required=True,
                    help="Sample ID (SRX or fallback ID).")
    ap.add_argument("--fastq-dir", required=True,
                    help="Path to prepared FASTQ directory for this sample.")
    ap.add_argument("--groups-json", default="",
                    help="Path to srx_groups.json produced by build_srr_metadata.py.")
    ap.add_argument("--expected-srrs", default="",
                    help="Comma-separated expected SRR list (overrides groups-json).")
    ap.add_argument("--report", default="verify_report.json",
                    help="Output JSON report path.")
    args = ap.parse_args()

    # Resolve expected SRRs
    if args.expected_srrs:
        expected = [s.strip() for s in args.expected_srrs.split(",") if s.strip()]
    elif args.groups_json:
        groups = load_groups_json(Path(args.groups_json))
        expected = groups.get(args.sample_id, [])
    else:
        expected = []

    report = verify_sample(
        sample_id=args.sample_id,
        fastq_dir=Path(args.fastq_dir),
        expected_srrs=expected,
    )

    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    status = "PASS" if report["verify_pass"] else ("FAIL" if report["verify_pass"] is False else "N/A")
    print(f"[verify] {args.sample_id}: {status} | type={report['verify_type']} | "
          f"lanes={report['observed_lanes']} | {report['notes']}")

    if report["verify_pass"] is False:
        sys.exit(1)


if __name__ == "__main__":
    main()
