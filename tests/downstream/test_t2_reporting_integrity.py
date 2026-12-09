"""reporting integrity: per-sample stats must not clobber, and the
attrition builder must account for fully-dropped (0-cell post-QC) samples.

Both behaviors are exercised as fast unit tests (synthetic dirs + pure functions);
NO heavy scanpy/popV/scib runs.

Run: .venv/bin/python -m pytest tests/downstream/test_t2_reporting_integrity.py -q
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")
ad = pytest.importorskip("anndata")
sparse = pytest.importorskip("scipy.sparse")

REPO = Path(__file__).resolve().parents[2]
DS = REPO / "bin"
sys.path.insert(0, str(DS))


def _load(mod_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(mod_name, DS / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# (1) Per-sample stats writers must produce sample-NAMESPACED filenames so two
#     samples publishing into the same shared stats/ dir do NOT clobber. Naming
#     convention is `<name>__<sample_id>`.
# ---------------------------------------------------------------------------

def _tiny_qc_adata(sample_id, n=40):
    rng = np.random.default_rng(0)
    X = sparse.csr_matrix(rng.poisson(1.0, size=(n, 6)).astype("float32"))
    a = ad.AnnData(X=X)
    a.var_names = ["MT-A", "RPL1", "HBB", "MALAT1", "G1", "G2"]
    a.obs_names = [f"{sample_id}_{i}" for i in range(n)]
    return a


def _run_qc_stage(qc_mod, sample_id, results_dir, monkeypatch, tmp_path):
    """Drive 01 main() for one sample writing into the SHARED results_dir."""
    cr_dir = tmp_path / f"cr_{sample_id}"  # loader is monkeypatched, dir unused
    cr_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(qc_mod, "load_cellranger_matrix",
                        lambda *a, **k: _tiny_qc_adata(sample_id))
    argv = ["01", "--sample-id", sample_id, "--cellranger-dir", str(cr_dir),
            "--output", str(results_dir / f"{sample_id}_qc.h5ad"),
            "--results-dir", str(results_dir),
            "--max-mito", "100", "--min-genes", "0", "--min-counts", "0"]
    monkeypatch.setattr(sys, "argv", argv)
    qc_mod.main()


def test_qc_per_sample_stats_are_sample_namespaced_no_clobber(tmp_path, monkeypatch):
    qc = _load("qc_stage", "01_load_and_qc.py")
    results = tmp_path / "01_qc"
    # Two samples publish into the SAME shared stats dir (mimics publishDir copy).
    _run_qc_stage(qc, "SAMPA", results, monkeypatch, tmp_path)
    _run_qc_stage(qc, "SAMPB", results, monkeypatch, tmp_path)
    stats = results / "stats"
    files = {p.name for p in stats.glob("*.csv")}
    # Each sample must have its own per-sample summary file (no overwrite).
    assert "qc_per_sample_summary__SAMPA.csv" in files
    assert "qc_per_sample_summary__SAMPB.csv" in files
    # The shared (clobbering) filename is not written.
    assert "qc_per_sample_summary.csv" not in files
    # Sanity: each namespaced file describes exactly its own sample.
    a = pd.read_csv(stats / "qc_per_sample_summary__SAMPA.csv")
    b = pd.read_csv(stats / "qc_per_sample_summary__SAMPB.csv")
    assert list(a["sample_id"]) == ["SAMPA"]
    assert list(b["sample_id"]) == ["SAMPB"]


# ---------------------------------------------------------------------------
# (2) Attrition builder must report fully-dropped samples (0 cells post-QC):
#     count + ids. A dropped sample has *_qc.pre_qc.h5ad but no *_qc.h5ad.
# ---------------------------------------------------------------------------

def _write_qc_h5(path, n, raw):
    a = ad.AnnData(X=sparse.csr_matrix(np.ones((max(n, 1), 2), dtype="float32")))
    if n == 0:  # represent an empty object faithfully where needed
        a = ad.AnnData(X=sparse.csr_matrix((0, 2), dtype="float32"))
    a.uns["cellranger_metrics"] = {"Estimated Number of Cells": raw}
    path.parent.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(path)


def test_attrition_collector_records_fully_dropped_samples(tmp_path):
    rep = _load("rep_drop", "10_compile_report.py")
    qc = tmp_path / "01_qc"
    # Kept sample: canonical post-QC output present.
    _write_qc_h5(qc / "KEEP" / "KEEP_qc.h5ad", 80, 100)
    # Dropped sample: ONLY the pre_qc checkpoint, no post-QC output.
    _write_qc_h5(qc / "DROP" / "DROP_qc.pre_qc.h5ad", 200, 200)

    counts = rep._collect_per_sample_counts(tmp_path)
    # Dropped sample is tracked separately with its raw input count.
    assert "DROP" in counts["dropped"]
    assert counts["dropped"]["DROP"] == 200
    # Kept sample is NOT marked dropped.
    assert "KEEP" not in counts["dropped"]
    # Dropped sample contributes 0 to post-QC, but its raw IS counted as input.
    assert counts["qc"].get("DROP", 0) == 0
    assert counts["raw"].get("DROP") == 200


def test_dropped_samples_record_lists_ids_and_count(tmp_path):
    rep = _load("rep_drop2", "10_compile_report.py")
    record = rep.dropped_samples_record({"DROP": 200, "DROP2": 50})
    assert len(record) == 2
    assert set(record["sample_id"]) == {"DROP", "DROP2"}
    assert int(record.loc[record["sample_id"] == "DROP", "raw_cells"].iloc[0]) == 200


def test_run_provenance_skips_the_workflow_engine_scratch_directory(tmp_path):
    """Per-task scratch directories (work/, dot directories) hold re-run copies of the stage files; only the stage
    directories themselves are collected into run_parameters.json."""
    import json
    rep = _load("rep_prov", "10_compile_report.py")
    for stage, sub in (("01_qc", "stats"), ("work/ab/cdef", "stats"), (".nextflow", "stats")):
        d = tmp_path / stage / sub
        d.mkdir(parents=True)
        (d / "qc_run_info__S1.json").write_text(json.dumps({"sample_id": "S1"}))
    got = rep.collect_run_provenance(tmp_path)
    assert list(got) == ["01_qc"]
    assert got["01_qc"]["provenance_files"] == ["01_qc/stats/qc_run_info__S1.json"]
