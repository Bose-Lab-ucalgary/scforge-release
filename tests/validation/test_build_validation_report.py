"""validation/build_validation_report.py: the report is generated from the JSON summaries of the other validation steps.

Pinned: every gate verdict, count and explanation follows the JSON (no typed PASS / FAIL, no typed counts); a step
that has not run is shown as "not run", never replaced by another number; the label-dependent summaries must all
come from one metadata table (path + sha256 are compared); the report is written to <out-dir>/validation/.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "validation" / "build_validation_report.py"
SHA = "ab12cd34ef56" * 5 + "abcd"          # 64 hex characters
OUT = "out"
TYPED_TEXT_ABSENT = ["gate FAILS", "gate still FAILS", "0 false-positive", "prefilters low-UMI", "85.7", "43.7"]


def concordance(**kw):
    d = {"n_atlas_samples": 50, "n_labeled_samples": 40, "chosen_gate": "any", "chosen_gate_specificity": 0.912,
         "chosen_gate_sensitivity": 0.701, "chosen_gate_concordance_pct": 71.3, "spec_threshold": 0.95,
         "chosen_gate_false_positives": 3,
         "chosen_gate_false_positive_samples": ["S_A", "S_B", "S_C"],
         "hpv_status_source": "/x/master.tsv", "hpv_status_source_sha256": SHA, "GATE_PASS": False}
    d.update(kw)
    return d


def percell(**kw):
    d = {"rule": "RULE-TEXT", "n_cells": 1000, "n_infected_cells": 321, "n_samples": 50, "n_samples_passing_gate": 7,
         "clinical_negative_false_positive_infected_cells": 17, "clinical_negative_fp_samples": ["S_A", "S_B"],
         "clinical_negative_fp_cells_by_sample": {"S_A": 12, "S_B": 5},
         "hpv_status_source": "/x/master.tsv", "hpv_status_source_sha256": SHA, "GATE_PASS": False}
    d.update(kw)
    return d


def gsa(**kw):
    d = {"accession": "HRAX", "n_samples": 13, "n_discordant_neg_but_hpv16": 2, "discordant_samples": ["S_A", "S_Z"],
         "n_samples_without_verdict": 0, "verdict_counts": {"DISCORDANT_pos_label_no_expr": 5},
         "hpv_status_source": "/x/master.tsv", "hpv_status_source_sha256": SHA, "GATE_PASS": True}
    d.update(kw)
    return d


def tme(**kw):
    d = {"n_pos": 11, "n_neg": 29, "L1_significant_fdr05": ["Myeloid"], "L1_compartments_tested": ["Myeloid", "B_cell"],
         "hpv_status_source": "/x/master.tsv", "hpv_status_source_sha256": SHA, "GATE_PASS": True}
    d.update(kw)
    return d


def chemistry(**kw):
    d = {"per_chemistry_class_sensitivity": {"3prime": 0.5, "5prime": 0.8},
         "per_kit_counts": {"3prime_v2": [4, 8], "5prime": [8, 10]}, "metadata_sha256": SHA,
         "metadata_table": "/x/master.tsv", "GATE_PASS": True}
    d.update(kw)
    return d


STRAIN = {"present_in_atlas": ["HPV16", "HPV33"], "must_be_absent": ["HPV18"], "absence_violations": [],
          "metadata_evidence_only": ["HPV52"], "GATE_PASS": True}


def put(root: Path, name: str, content):
    d = root / OUT / "validation" / "stats"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(content))


def build(root: Path, *args, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("HNSCOPE_")}
    e["PYTHONPATH"] = str(SCRIPT.parents[1])
    e.update(env)
    r = subprocess.run([sys.executable, str(SCRIPT), "--out-dir", str(root / OUT), *args], cwd=root, capture_output=True, text=True, env=e)
    assert r.returncode == 0 and "BUILD_REPORT_DONE" in r.stdout, r.stderr[-1500:]
    return r


def full_set(root: Path, **over):
    kinds = {"v3_concordance_summary.json": concordance(), "v3_percell_summary.json": percell(),
             "v3_gsa_summary.json": gsa(), "v3_tme_summary.json": tme(), "v3_chemistry_summary.json": chemistry()}
    kinds.update(over)
    for n, c in kinds.items():
        put(root, n, c)
    put(root, "v3_strain_summary.json", STRAIN)


def report(root: Path) -> str:
    return (root / OUT / "validation" / "validation_summary.md").read_text()


def test_every_gate_statement_follows_the_summaries(tmp_path):
    full_set(tmp_path)
    build(tmp_path)
    t = report(tmp_path)
    assert "71.3% concordance at the any gate over 40 author-labelled atlas samples" in t
    assert "specificity 0.912" in t and "3 false positives" in t
    assert "FAIL (specificity 0.912 < 0.95)" in t
    assert "321 infected cells in 7 of 50 samples (RULE-TEXT)" in t
    assert "17 infected cells fall in author-negative samples (S_A 12, S_B 5)" in t
    assert "FAIL (17 cells in author-negative samples; criterion 0)" in t
    assert "2 author-negative samples with HPV16 expression of 13 (S_A, S_Z); 5 author-positive without captured expression; 0 without a verdict" in t
    assert "1/2 L1 compartments differ HPV+/− (FDR<0.05): Myeloid; 11 positive vs 29 negative" in t
    assert "3prime 50.0% (4/8), 5prime 80.0% (8/10)" in t
    assert "present in the atlas: HPV16, HPV33; absent (0 measured UMI): HPV18" in t
    for typed in TYPED_TEXT_ABSENT:
        assert typed not in t, typed
    # every section of the report is still emitted, in order, and the flags carry the generated HPV statements
    heads = [ln for ln in t.splitlines() if ln.startswith("## ")]
    assert [h.split(" ")[1] for h in heads] == ["1.", "2.", "3.", "Cross-checks"], heads
    flags = t[t.index("## Cross-checks"):]
    assert "HPV sample concordance **71.3%**" in flags and "GSA HRA003921 recheck gate **PASS**" in flags
    assert "17 of them fall in author-negative samples (S_A 12, S_B 5), so the per-cell gate is FAIL" in flags
    # the gate column carries each verdict; no free-text paragraph follows the tables
    assert "Gates not met" not in t and "Methods notes" not in t and "false positives at every gate" not in t
    # the sha of the label source is stated once, for all five summaries
    assert "sha256 `ab12cd34ef56…`" in t and "identical for the 5 label-dependent summaries" in t


@pytest.mark.parametrize("flag,word", [(True, "PASS"), (False, "FAIL")])
def test_the_gsa_verdict_is_not_typed(tmp_path, flag, word):
    full_set(tmp_path, **{"v3_gsa_summary.json": gsa(GATE_PASS=flag)})
    build(tmp_path)
    t = report(tmp_path)
    row = next(ln for ln in t.splitlines() if ln.startswith("| GSA HRA003921 recheck"))
    assert f"| {word} |" in row
    assert f"GSA HRA003921 recheck gate **{word}**" in t
    assert "gate FAILS" not in t and "gate still FAILS" not in t


def test_all_gates_passing_reports_zero_false_positives(tmp_path):
    full_set(tmp_path, **{"v3_concordance_summary.json": concordance(GATE_PASS=True, chosen_gate_specificity=0.97),
                          "v3_percell_summary.json": percell(GATE_PASS=True, clinical_negative_false_positive_infected_cells=0,
                                                             clinical_negative_fp_cells_by_sample={})})
    build(tmp_path)
    t = report(tmp_path)
    assert "Gates not met" not in t and "scored against the author-reported labels" not in t
    assert "0 infected cells fall in author-negative samples" in t


def test_a_missing_summary_is_reported_as_not_run_not_replaced(tmp_path):
    full_set(tmp_path)
    (tmp_path / OUT / "validation" / "stats" / "v3_concordance_summary.json").unlink()
    build(tmp_path)
    t = report(tmp_path)
    row = next(ln for ln in t.splitlines() if ln.startswith("| Sample concordance"))
    assert "not run" in row and "n/a" in row and "absent" in row
    assert "HPV sample concordance: not run (no summary)." in t


def test_the_strain_row_and_cross_check_follow_the_strain_summary(tmp_path):
    full_set(tmp_path)
    build(tmp_path)
    t = report(tmp_path)
    row = next(ln for ln in t.splitlines() if ln.startswith("| Strain absence"))
    assert "| PASS |" in row and "present" in row
    assert "Strains with measured viral UMI: HPV16, HPV33; absent (0 measured UMI): HPV18" in t
    assert "(HPV52)" in t                                       # the metadata-only flag is not counted as presence


def test_summaries_computed_on_different_metadata_are_flagged(tmp_path):
    full_set(tmp_path, **{"v3_gsa_summary.json": gsa(hpv_status_source_sha256="f" * 64)})
    build(tmp_path)
    t = report(tmp_path)
    assert "WARNING — the label-dependent HPV summaries were not computed on one metadata table" in t
    assert "v3_gsa_summary.json: ffffffffffff" in t and "v3_tme_summary.json: ab12cd34ef56" in t


def test_report_goes_under_out_dir_validation_and_nothing_else_is_written(tmp_path):
    full_set(tmp_path)
    before = {p for p in (tmp_path / OUT).rglob("*")}
    build(tmp_path)
    new = {p.relative_to(tmp_path / OUT).as_posix() for p in (tmp_path / OUT).rglob("*") if p not in before}
    assert new == {"validation/validation_summary.md"}


def test_out_dir_comes_from_the_environment_or_the_option_and_is_required(tmp_path):
    full_set(tmp_path)
    e = {k: v for k, v in os.environ.items() if not k.startswith("HNSCOPE_")}
    e["PYTHONPATH"] = str(SCRIPT.parents[1])
    r = subprocess.run([sys.executable, str(SCRIPT)], cwd=tmp_path, capture_output=True, text=True, env=e)
    assert r.returncode != 0 and "HNSCOPE_OUT_DIR" in r.stderr and "Traceback" not in r.stderr
    r = subprocess.run([sys.executable, str(SCRIPT)], cwd=tmp_path, capture_output=True, text=True,
                       env=dict(e, HNSCOPE_OUT_DIR=str(tmp_path / OUT)))
    assert r.returncode == 0 and "BUILD_REPORT_DONE" in r.stdout


