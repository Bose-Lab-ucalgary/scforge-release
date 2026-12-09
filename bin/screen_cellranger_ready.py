#!/usr/bin/env python3
"""
Screen a Cell Ranger-ready sample directory before launching cellranger count.

This script always writes a JSON report and exits 0 so workflow control can
decide whether to skip or process the sample.
"""

import argparse
import gzip
import json
import re
from pathlib import Path
from statistics import median
from typing import List, Optional


# SRA (SRR/SRX/SRS) + GSA-Human (HRR/HRX/HRS) accession naming.
SAMPLE_PATTERN = re.compile(r"^(SR[RXS]|HR[RXS])\d+.*$")


def _glob_fastqs(sample_dir: Path, token: str) -> List[Path]:
    files = list(sample_dir.glob(f"*_{token}_*.fastq.gz"))
    if not files:
        files = list(sample_dir.glob(f"*{token}*.fastq.gz"))
    return sorted(files)


def _median_read_length(fastq_path: Path, sample_size: int = 1000) -> Optional[float]:
    try:
        opener = gzip.open if str(fastq_path).endswith(".gz") else open
        mode = "rt" if str(fastq_path).endswith(".gz") else "r"
        lengths = []
        with opener(fastq_path, mode) as handle:
            for _ in range(sample_size):
                header = handle.readline()
                if not header:
                    break
                seq = handle.readline().strip()
                handle.readline()
                handle.readline()
                if seq:
                    lengths.append(len(seq))
        if not lengths:
            return None
        return float(median(lengths))
    except Exception:
        return None


def _load_preparation_report(sample_dir: Path) -> Optional[dict]:
    prep_path = sample_dir / "preparation_report.json"
    if not prep_path.exists():
        return None
    try:
        with open(prep_path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Screen Cell Ranger-ready input")
    parser.add_argument("--sample-id", required=True, help="Sample identifier")
    parser.add_argument("--fastq-dir", required=True, help="Cell Ranger-ready sample directory")
    parser.add_argument("--report", default="screen_report.json", help="Output JSON report path")
    parser.add_argument("--valid-r1-min", type=int, default=24, help="Minimum expected R1 length")
    parser.add_argument("--valid-r1-max", type=int, default=35, help="Maximum expected R1 length")
    parser.add_argument("--require-r2", action="store_true", help="Require R2 to pass screening")
    args = parser.parse_args()

    sample_id = args.sample_id
    sample_dir = Path(args.fastq_dir)

    try:
        reasons = []
        warnings = []

        sample_pattern_ok = bool(SAMPLE_PATTERN.match(sample_id))
        if not sample_pattern_ok:
            reasons.append("sample_id does not match expected SRR/SRX/SRS pattern")

        if not sample_dir.exists() or not sample_dir.is_dir():
            reasons.append("sample directory does not exist or is not a directory")
            report = {
                "sample_id": sample_id,
                "sample_dir": str(sample_dir),
                "pass": False,
                "reason": "; ".join(reasons),
                "reasons": reasons,
                "warnings": warnings,
                "checks": {
                    "sample_id_pattern_ok": sample_pattern_ok,
                    "dir_exists": False,
                    "r1_count": 0,
                    "r2_count": 0,
                    "r1_median_length_bp": None,
                    "prep_report_present": False,
                    "prep_is_10x_compatible": None,
                    "require_r2": args.require_r2,
                    "valid_r1_range_bp": [args.valid_r1_min, args.valid_r1_max],
                },
            }
            with open(args.report, "w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
            return 0

        r1_files = _glob_fastqs(sample_dir, "R1")
        r2_files = _glob_fastqs(sample_dir, "R2")

        if not r1_files:
            reasons.append("no R1 FASTQ found")
        if args.require_r2 and not r2_files:
            reasons.append("R2 FASTQ is required but missing")

        prep = _load_preparation_report(sample_dir)
        prep_compat = None
        prep_present = prep is not None
        if prep:
            prep_compat = prep.get("validation", {}).get("is_10x_compatible")
            if prep_compat is False:
                reasons.append("preparation_report marks sample as not 10x-compatible")
            prep_errors = prep.get("errors", [])
            if prep_errors:
                reasons.append(f"preparation_report errors present ({len(prep_errors)})")

        r1_median = _median_read_length(r1_files[0]) if r1_files else None
        if r1_median is None:
            warnings.append("could not estimate R1 read length")
        elif r1_median < args.valid_r1_min or r1_median > args.valid_r1_max:
            # When prepare_cellranger has already classified this sample as
            # 10x-compatible via the entropy discriminator (long-R1 v3 / v2
            # with a structural region after pos 26), the length gate is a
            # warning rather than a rejection. The entropy verdict is a
            # stronger signal than the length heuristic.
            msg = (
                f"R1 median length {r1_median:.1f} outside "
                f"[{args.valid_r1_min},{args.valid_r1_max}]"
            )
            if prep_compat is True:
                warnings.append(msg + " (overridden by prep entropy verdict)")
            else:
                reasons.append(msg)

        passed = len(reasons) == 0
        report = {
            "sample_id": sample_id,
            "sample_dir": str(sample_dir),
            "pass": passed,
            "reason": "ok" if passed else "; ".join(reasons),
            "reasons": reasons,
            "warnings": warnings,
            "checks": {
                "sample_id_pattern_ok": sample_pattern_ok,
                "dir_exists": True,
                "r1_count": len(r1_files),
                "r2_count": len(r2_files),
                "r1_median_length_bp": r1_median,
                "prep_report_present": prep_present,
                "prep_is_10x_compatible": prep_compat,
                "require_r2": args.require_r2,
                "valid_r1_range_bp": [args.valid_r1_min, args.valid_r1_max],
            },
        }
    except Exception as exc:
        report = {
            "sample_id": sample_id,
            "sample_dir": str(sample_dir),
            "pass": False,
            "reason": f"screening_exception: {exc}",
            "reasons": [f"screening_exception: {exc}"],
            "warnings": [],
            "checks": {
                "sample_id_pattern_ok": bool(SAMPLE_PATTERN.match(sample_id)),
                "dir_exists": sample_dir.exists() and sample_dir.is_dir(),
                "r1_count": 0,
                "r2_count": 0,
                "r1_median_length_bp": None,
                "prep_report_present": False,
                "prep_is_10x_compatible": None,
                "require_r2": args.require_r2,
                "valid_r1_range_bp": [args.valid_r1_min, args.valid_r1_max],
            },
        }

    with open(args.report, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
