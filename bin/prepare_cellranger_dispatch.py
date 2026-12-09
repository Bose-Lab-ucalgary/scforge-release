#!/usr/bin/env python3
"""
Dispatch wrapper around prepare_cellranger.py for multi-SRR-per-SRX samples.

Groups input FASTQs by SRR prefix (lexicographic sort → deterministic lane order).
Calls prepare_cellranger.py once per SRR group with the appropriate --lane number,
writing all outputs to the same sample_id/ directory.

If no SRR prefixes are found in filenames, falls back to calling
prepare_cellranger.py once for all files (single-lane).
"""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


_RE_SRR = re.compile(r"^(SRR\d+)")

# Already-Cell-Ranger-named files: {sample}_S<n>_L<nnn>_(R1|R2|I1|I2)_001.fastq.gz
_RE_CR_NAME = re.compile(r"_S\d+_L\d{3}_(R[12]|I[12])_001\.fastq\.gz$")
_RE_CR_LANE = re.compile(r"_(S\d+_L\d{3})_(R[12]|I[12])_001\.fastq\.gz$")


def is_cellranger_named(path: str) -> bool:
    """True if the filename already follows Cell Ranger naming convention."""
    return bool(_RE_CR_NAME.search(Path(path).name))


def all_cellranger_named(fastq_paths: list[str]) -> bool:
    """True iff every input is Cell Ranger-named (and there is at least one)."""
    return len(fastq_paths) > 0 and all(is_cellranger_named(p) for p in fastq_paths)


def _group_by_cr_lane(fastq_paths: list[str]) -> dict[str, list[str]]:
    """Group Cell Ranger-named files by their S<n>_L<nnn> lane key."""
    groups: dict[str, list[str]] = defaultdict(list)
    for p in fastq_paths:
        m = _RE_CR_LANE.search(Path(p).name)
        key = m.group(1) if m else ""
        groups[key].append(p)
    return dict(groups)


def run_passthrough(fastq_paths: list[str], sample: str, outdir: str,
                    assume_10x: bool, report_name: str = "preparation_report.json",
                    valid_r1_min: int = 24, valid_r1_max: int = 35) -> dict:
    """Symlink already-Cell-Ranger-named files through unchanged.

    Cell Ranger merges L00N lanes natively when --sample matches, so every
    lane is preserved by simply linking each file into ``outdir`` under its
    original name. The 10x/bulk verdict is either trusted from a configured
    chemistry override (``assume_10x=True``) or, absent an override, derived
    from the per-lane entropy classifier aggregated across *all* lanes (a
    sample passes if its best lane shows clear 10x structure) — never from a
    single arbitrary lane.
    """
    os.makedirs(outdir, exist_ok=True)
    for src in fastq_paths:
        dest = os.path.join(outdir, Path(src).name)
        if os.path.islink(dest) or os.path.exists(dest):
            os.unlink(dest)
        os.symlink(os.path.abspath(src), dest)

    is_10x, is_bulk, r1_len, r2_len, warnings = _passthrough_verdict(
        fastq_paths, assume_10x, valid_r1_min, valid_r1_max
    )
    report = {
        "sample_id": sample,
        "success": True,
        "lanes": len(_group_by_cr_lane(fastq_paths)),
        "passthrough": True,
        "output_files": {Path(p).name: {"destination": os.path.join(outdir, Path(p).name)}
                         for p in fastq_paths},
        "errors": [],
        "warnings": warnings,
        "validation": {
            "r1_length_bp": r1_len,
            "r2_length_bp": r2_len,
            "i1_length_bp": None,
            "is_10x_compatible": is_10x,
            "swapped_r1_r2": False,
            "is_bulk_rnaseq": is_bulk,
            "validation_warnings": warnings,
        },
    }
    Path(outdir, report_name).write_text(json.dumps(report, indent=2))
    return report


def _passthrough_verdict(fastq_paths: list[str], assume_10x: bool,
                         valid_r1_min: int, valid_r1_max: int):
    """Return (is_10x, is_bulk, r1_len, r2_len, warnings) for pass-through."""
    if assume_10x:
        return True, False, None, None, [
            "assume-10x: trusting chemistry override; entropy veto skipped"
        ]
    # Fallback: classify each lane, pass if ANY lane shows clear 10x structure.
    from prepare_cellranger import classify_fastq_files  # local import: heavy
    lane_groups = _group_by_cr_lane(fastq_paths)
    any_10x = False
    any_bulk = False
    r1_len = r2_len = None
    warnings: list[str] = []
    for _, files in sorted(lane_groups.items()):
        c = classify_fastq_files(sorted(files), valid_r1_min, valid_r1_max)
        any_10x = any_10x or bool(c.get("validation_passed"))
        any_bulk = any_bulk or bool(c.get("is_bulk_rnaseq"))
        if r1_len is None:
            r1_len = c.get("read_lengths", {}).get("R1")
            r2_len = c.get("read_lengths", {}).get("R2")
        warnings.extend(c.get("warnings", []) or [])
    return any_10x, (any_bulk and not any_10x), r1_len, r2_len, warnings


def group_by_srr(fastq_paths: list[str]) -> dict[str, list[str]]:
    """Group file paths by SRR prefix from filename. '' key = no SRR prefix."""
    groups: dict[str, list[str]] = defaultdict(list)
    for p in fastq_paths:
        fname = Path(p).name
        m = _RE_SRR.match(fname)
        key = m.group(1) if m else ""
        groups[key].append(p)
    return dict(groups)


def build_cmd(script: str, fastqs: list[str], sample: str, outdir: str,
              lane: int, common_flags: list[str], srr_list: str = "") -> list[str]:
    cmd = [sys.executable, script] + fastqs + [
        "--sample", sample,
        "--outdir", outdir,
        "--report", f"preparation_report_L{lane:03d}.json",
        "--lane", str(lane),
    ]
    if srr_list:
        cmd += ["--srr-list", srr_list]
    cmd += common_flags
    return cmd


def build_common_flags(*, valid_r1_min: int, valid_r1_max: int,
                       symlink: bool, no_auto_correct: bool,
                       strict_10x: bool, require_r2: bool,
                       barcode_whitelist_dir: str = "",
                       rescue_min_match: float = 0.15,
                       rescue_sample_reads: int = 1000) -> list[str]:
    common = ["--valid-r1-min", str(valid_r1_min), "--valid-r1-max", str(valid_r1_max)]
    if symlink: common.append("--symlink")
    if no_auto_correct: common.append("--no-auto-correct")
    if strict_10x: common.append("--strict-10x")
    if require_r2: common.append("--require-r2")
    if barcode_whitelist_dir:
        common += ["--barcode-whitelist-dir", barcode_whitelist_dir,
                   "--rescue-min-match", str(rescue_min_match),
                   "--rescue-sample-reads", str(rescue_sample_reads)]
    return common


def merge_reports(reports: list[dict]) -> dict:
    """Merge per-lane preparation reports into a single summary.

    Aggregates the per-lane ``validation`` block conservatively:
      * ``is_10x_compatible``: True iff ALL lanes are True (any False or
        unknown demotes the sample so the screen step does not promote a
        partially-bad sample to CellRanger).
      * ``is_bulk_rnaseq``: True if ANY lane is True.
      * ``swapped_r1_r2``: True if ANY lane is True.
      * length fields: taken from the first lane that reports them
        (lanes from the same SRX share the same R1/R2 length).
      * ``validation_warnings``: concatenated unique values, preserving
        order.
    """
    if not reports:
        return {"success": True, "lanes": 0}
    merged: dict = {
        "sample_id": reports[0].get("sample_id", "") if reports else "",
        "success": all(r.get("success", False) for r in reports),
        "lanes": len(reports),
        "output_files": {},
        "errors": [],
        "warnings": [],
    }
    for r in reports:
        merged["output_files"].update(r.get("output_files", {}))
        merged["errors"].extend(r.get("errors", []))
        merged["warnings"].extend(r.get("warnings", []))

    validations = [r.get("validation") for r in reports if r.get("validation")]
    if validations:
        def _first(key):
            for v in validations:
                if v.get(key) is not None:
                    return v[key]
            return None
        warns: list[str] = []
        for v in validations:
            for w in v.get("validation_warnings", []) or []:
                if w not in warns:
                    warns.append(w)
        merged["validation"] = {
            "r1_length_bp": _first("r1_length_bp"),
            "r2_length_bp": _first("r2_length_bp"),
            "i1_length_bp": _first("i1_length_bp"),
            "is_10x_compatible": all(bool(v.get("is_10x_compatible")) for v in validations),
            "is_bulk_rnaseq": any(bool(v.get("is_bulk_rnaseq")) for v in validations),
            "swapped_r1_r2": any(bool(v.get("swapped_r1_r2")) for v in validations),
            "validation_warnings": warns,
        }
    return merged


def main():
    ap = argparse.ArgumentParser(
        description="Dispatch prepare_cellranger.py per SRR group with lane numbers."
    )
    ap.add_argument("fastq_files", nargs="+", help="Input FASTQ file paths.")
    ap.add_argument("--sample", "-s", required=True, help="SRX/sample ID for output naming.")
    ap.add_argument("--outdir", "-o", default=".", help="Output directory.")
    ap.add_argument("--report", "-r", default="preparation_report.json")
    ap.add_argument("--symlink", action="store_true")
    ap.add_argument("--valid-r1-min", type=int, default=24)
    ap.add_argument("--valid-r1-max", type=int, default=35)
    ap.add_argument("--no-auto-correct", action="store_true")
    ap.add_argument("--strict-10x", action="store_true")
    ap.add_argument("--require-r2", action="store_true")
    ap.add_argument(
        "--assume-10x", action="store_true",
        help="Trust that the sample is 10x single-cell (e.g. it has a "
             "chemistry override); skip the entropy bulk-veto in pass-through.",
    )
    ap.add_argument("--barcode-whitelist-dir", default="",
                    help="Dir with 10x barcode whitelists; enables whitelist rescue in prep.")
    ap.add_argument("--rescue-min-match", type=float, default=0.15,
                    help="Min first-16bp whitelist match fraction to rescue (default 0.15).")
    ap.add_argument("--rescue-sample-reads", type=int, default=1000,
                    help="Reads sampled per file for the whitelist match (default 1000).")
    args = ap.parse_args()

    # Rescue requested but nothing to rescue with: stop loudly (exit 78) instead of
    # silently running without it.
    if args.barcode_whitelist_dir:
        import barcode_whitelist as _bw
        try:
            _bw.require_whitelists(args.barcode_whitelist_dir)
        except _bw.WhitelistDirError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(_bw.EXIT_WHITELIST_MISSING)

    # Pass-through: inputs already in Cell Ranger naming convention
    # ({sample}_S<n>_L<nnn>_R<n>_001.fastq.gz). Symlink every lane through
    # unchanged so Cell Ranger merges them natively.
    if all_cellranger_named(args.fastq_files):
        # Whitelist rescue applies only to the normal per-SRR prep path; CR-named
        # pass-through inputs are symlinked unchanged, so rescue flags don't apply here.
        run_passthrough(
            args.fastq_files,
            sample=args.sample,
            outdir=args.outdir,
            assume_10x=args.assume_10x,
            report_name=args.report,
            valid_r1_min=args.valid_r1_min,
            valid_r1_max=args.valid_r1_max,
        )
        return

    script = str(Path(__file__).parent / "prepare_cellranger.py")
    os.makedirs(args.outdir, exist_ok=True)

    # Build common flags list (excluding per-lane flags)
    common = build_common_flags(
        valid_r1_min=args.valid_r1_min, valid_r1_max=args.valid_r1_max,
        symlink=args.symlink, no_auto_correct=args.no_auto_correct,
        strict_10x=args.strict_10x, require_r2=args.require_r2,
        barcode_whitelist_dir=args.barcode_whitelist_dir,
        rescue_min_match=args.rescue_min_match,
        rescue_sample_reads=args.rescue_sample_reads)

    # Group input FASTQs by SRR prefix
    groups = group_by_srr(args.fastq_files)
    srr_keys = sorted(k for k in groups if k)  # sorted SRRs → deterministic lane order
    no_srr   = groups.get("", [])

    reports: list[dict] = []
    # Defer non-zero exit until AFTER the merged report is written, so a vetoed
    # sample's drop reason is preserved (loud, not silent). errorStrategy 'ignore'
    # in workflows/upstream.nf skips the sample, and the published
    # preparation_report.json records *why*.
    failed_rc = 0

    if len(srr_keys) <= 1:
        # Single SRR or no SRR prefixes: call once at lane 1
        all_files = list(args.fastq_files)
        srr_str = srr_keys[0] if srr_keys else ""
        cmd = build_cmd(script, all_files, args.sample, args.outdir, 1, common, srr_str)
        result = subprocess.run(cmd)
        try:
            rpt_path = Path(args.outdir) / "preparation_report_L001.json"
            if rpt_path.exists():
                reports.append(json.loads(rpt_path.read_text()))
        except Exception:
            pass
        if result.returncode != 0:
            failed_rc = result.returncode
    else:
        # Multi-SRR: one prepare call per SRR with distinct lane numbers
        print(f"[dispatch] {len(srr_keys)} SRR groups for {args.sample}: {srr_keys}")
        for lane_idx, srr in enumerate(srr_keys, start=1):
            files = sorted(groups[srr])
            print(f"  lane {lane_idx}: {srr} ({len(files)} files)")
            cmd = build_cmd(script, files, args.sample, args.outdir, lane_idx, common, srr)
            result = subprocess.run(cmd)
            try:
                rpt_path = Path(args.outdir) / f"preparation_report_L{lane_idx:03d}.json"
                if rpt_path.exists():
                    reports.append(json.loads(rpt_path.read_text()))
            except Exception:
                pass
            if result.returncode != 0:
                print(f"  ERROR: prepare_cellranger.py failed for {srr} (lane {lane_idx})",
                      file=sys.stderr)
                failed_rc = result.returncode
                break  # stop processing lanes, but fall through to write the report

        # Handle any files with no SRR prefix (append as extra lane)
        # Note: the preparation_report_L<N>.json of this extra lane is
        # not read back into `reports`, so merge_reports does not include its
        # validation verdict.
        if no_srr and not failed_rc:
            lane_idx = len(srr_keys) + 1
            cmd = build_cmd(script, sorted(no_srr), args.sample, args.outdir, lane_idx, common)
            subprocess.run(cmd)

    # Write merged report ALWAYS — including on veto/failure — so the drop reason
    # is never lost.
    merged = merge_reports(reports)
    if failed_rc and merged.get("success", True):
        # Subprocess failed but left no usable per-lane report — synthesise a
        # minimal failure record so the drop is still loud, not silent.
        merged["success"] = False
        merged.setdefault("errors", []).append(
            f"prepare_cellranger.py exited {failed_rc} for {args.sample}; "
            f"no per-lane report recovered")
    Path(args.outdir, args.report).write_text(json.dumps(merged, indent=2))

    if failed_rc:
        sys.exit(failed_rc)
    if not merged.get("success", True):
        sys.exit(1)


if __name__ == "__main__":
    main()
