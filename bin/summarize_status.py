#!/usr/bin/env python3
"""Fold the per-sample status events of workflows/upstream.nf into sample_status.tsv.

Each event line is `sample_id<TAB>key<TAB>value`. Keys: prepared, screen_pass, screen_reason,
chemistry_skip, cellranger_started, cellranger_success, verify_pass, verify_type, missing_srrs,
extra_srrs, tracking_id, srrs, gsm, gse, expected_srrs. A sample is listed once it has an event.

Written to run on any Python 3.6 or newer (no annotations, no __future__ import): the completion handler of nextflow.config runs
it with --python_bin, and that may be the system Python of a cluster node.

failure_class: screen_failed (screen verdict false, or missing while screening is on),
feature_or_vdj_library (chemistry override `skip`), runtime_failed (Cell Ranger started, no result),
not_submitted (passed but never reached Cell Ranger although it was requested), else none.
"""
import argparse
import sys
from pathlib import Path

COLUMNS = ["sample_id", "prepared", "screen_pass", "screen_reason", "cellranger_started", "cellranger_success",
           "failure_class", "tracking_id", "srrs", "gsm", "gse", "expected_srrs", "verify_pass", "verify_type",
           "missing_srrs", "extra_srrs"]
PASSTHROUGH = ["tracking_id", "srrs", "gsm", "gse", "expected_srrs", "verify_pass", "verify_type",
               "missing_srrs", "extra_srrs"]


def _b(value):
    return value.strip().lower() == "true"


def read_events(path):
    samples = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 2)
        if len(parts) < 2:
            continue
        sid, key = parts[0], parts[1]
        samples.setdefault(sid, {})[key] = parts[2] if len(parts) > 2 else ""
    return samples


def summarize(samples, cellranger_requested, screen_enabled):
    rows = []
    for sid in sorted(samples):
        ev = samples[sid]
        screen_pass = _b(ev["screen_pass"]) if "screen_pass" in ev else None
        screen_reason = ev.get("screen_reason", "")
        if _b(ev.get("chemistry_skip", "false")):
            screen_pass, screen_reason = False, "chemistry_override_skip"
        if screen_pass is None:
            if cellranger_requested:
                screen_pass, screen_reason = (not screen_enabled), "screen_status_missing"
            else:
                screen_pass, screen_reason = True, "cellranger_not_requested"
        started = _b(ev.get("cellranger_started", "false"))
        success = _b(ev.get("cellranger_success", "false"))
        if not screen_pass:
            failure = "feature_or_vdj_library" if screen_reason == "chemistry_override_skip" else "screen_failed"
        elif started and not success:
            failure = "runtime_failed"
        elif success:
            failure = "none"
        elif cellranger_requested:
            failure = "not_submitted"
        else:
            failure = "none"
        row = {
            "sample_id": sid,
            "prepared": str(_b(ev.get("prepared", "false"))).lower(),
            "screen_pass": str(screen_pass).lower(),
            "screen_reason": (screen_reason or "ok").replace("\t", " ").replace("\n", " "),
            "cellranger_started": str(started).lower(),
            "cellranger_success": str(success).lower(),
            "failure_class": failure,
        }
        for key in PASSTHROUGH:
            row[key] = ev.get(key, "")
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cellranger-requested", required=True, choices=["true", "false"])
    ap.add_argument("--screen-enabled", required=True, choices=["true", "false"])
    args = ap.parse_args(argv)
    rows = summarize(read_events(args.events), args.cellranger_requested == "true", args.screen_enabled == "true")
    with args.out.open("w") as fh:
        fh.write("\t".join(COLUMNS) + "\n")
        for r in rows:
            fh.write("\t".join(r[c] for c in COLUMNS) + "\n")
    print(f"{len(rows)} samples -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
