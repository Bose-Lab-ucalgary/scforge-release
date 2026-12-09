"""Unit tests for bin/summarize_status.py (events of workflows/upstream.nf -> sample_status.tsv)."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "bin" / "summarize_status.py"
COLUMNS = ["sample_id", "prepared", "screen_pass", "screen_reason", "cellranger_started", "cellranger_success",
           "failure_class", "tracking_id", "srrs", "gsm", "gse", "expected_srrs", "verify_pass", "verify_type",
           "missing_srrs", "extra_srrs"]


def _run(tmp: Path, events: list[str], requested="true", screen="true"):
    ev = tmp / "events.tsv"
    ev.write_text("".join(e + "\n" for e in events))
    out = tmp / "sample_status.tsv"
    proc = subprocess.run([sys.executable, str(SCRIPT), "--events", str(ev), "--out", str(out),
                           "--cellranger-requested", requested, "--screen-enabled", screen],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    with open(out, newline="") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        assert rd.fieldnames == COLUMNS
        return {r["sample_id"]: r for r in rd}


def test_success_failure_skip_and_screen_failures(tmp_path):
    rows = _run(tmp_path, [
        "OK\tprepared\ttrue", "OK\tscreen_pass\ttrue", "OK\tscreen_reason\tok", "OK\tcellranger_started\ttrue",
        "OK\tcellranger_success\ttrue",
        "BAD\tprepared\ttrue", "BAD\tscreen_pass\ttrue", "BAD\tscreen_reason\tok", "BAD\tcellranger_started\ttrue",
        "SKIP\tprepared\ttrue", "SKIP\tscreen_pass\ttrue", "SKIP\tscreen_reason\tok", "SKIP\tchemistry_skip\ttrue",
        "SCR\tprepared\ttrue", "SCR\tscreen_pass\tfalse", "SCR\tscreen_reason\tR1 median length 150.0 outside [24,35]",
        "NOSCREEN\tprepared\ttrue",
    ])
    assert rows["OK"]["failure_class"] == "none" and rows["OK"]["cellranger_success"] == "true"
    assert rows["BAD"]["failure_class"] == "runtime_failed" and rows["BAD"]["cellranger_success"] == "false"
    assert (rows["SKIP"]["failure_class"], rows["SKIP"]["screen_pass"], rows["SKIP"]["screen_reason"]) == (
        "feature_or_vdj_library", "false", "chemistry_override_skip")
    assert rows["SCR"]["failure_class"] == "screen_failed" and "150.0" in rows["SCR"]["screen_reason"]
    # screening is on but no verdict arrived
    assert (rows["NOSCREEN"]["screen_pass"], rows["NOSCREEN"]["screen_reason"], rows["NOSCREEN"]["failure_class"]) == (
        "false", "screen_status_missing", "screen_failed")
    assert list(rows) == sorted(rows)


def test_defaults_when_screening_is_off_or_cellranger_not_requested(tmp_path):
    rows = _run(tmp_path, ["A\tprepared\ttrue"], requested="true", screen="false")
    assert (rows["A"]["screen_pass"], rows["A"]["screen_reason"], rows["A"]["failure_class"]) == (
        "true", "screen_status_missing", "not_submitted")
    rows = _run(tmp_path, ["A\tprepared\ttrue"], requested="false", screen="true")
    assert (rows["A"]["screen_pass"], rows["A"]["screen_reason"], rows["A"]["failure_class"]) == (
        "true", "cellranger_not_requested", "none")


def test_metadata_and_verify_fields_are_carried(tmp_path):
    rows = _run(tmp_path, [
        "SRX1\ttracking_id\tSRX1", "SRX1\tsrrs\tSRR1|SRR2", "SRX1\tgsm\tGSM1", "SRX1\tgse\tGSE1",
        "SRX1\texpected_srrs\tSRR1|SRR2", "SRX1\tverify_pass\ttrue", "SRX1\tverify_type\texact",
        "SRX1\tmissing_srrs\t", "SRX1\textra_srrs\tSRR9",
    ])
    r = rows["SRX1"]
    assert (r["tracking_id"], r["srrs"], r["gsm"], r["gse"], r["verify_pass"], r["verify_type"], r["extra_srrs"]) == (
        "SRX1", "SRR1|SRR2", "GSM1", "GSE1", "true", "exact", "SRR9")


def test_empty_events_give_header_only(tmp_path):
    assert _run(tmp_path, []) == {}


def test_status_writer_source_runs_on_python_3_6():
    """The completion handler runs it with --python_bin, which can be a cluster node's system Python 3.6."""
    import ast
    import re
    from pathlib import Path

    src = (Path(__file__).resolve().parents[2] / "bin" / "summarize_status.py").read_text()
    tree = ast.parse(src, feature_version=(3, 6))
    assert not any(isinstance(n, ast.ImportFrom) and n.module == "__future__" for n in ast.walk(tree)), "__future__ annotations is 3.7+"
    for n in ast.walk(tree):                                  # annotations are evaluated on 3.6: no builtin generics, no `X | Y`
        ann = [n.returns] + [a.annotation for a in n.args.args] if isinstance(n, ast.FunctionDef) else []
        ann += [n.annotation] if isinstance(n, ast.AnnAssign) else []
        for a in ann:
            assert a is None or isinstance(a, (ast.Name, ast.Constant, ast.Attribute)), ast.dump(a)
    assert not re.search(r"capture_output|:=|removeprefix|removesuffix", src)
