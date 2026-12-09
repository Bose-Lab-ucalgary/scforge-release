"""The validation scripts that have no test of their own, run on a tiny synthetic atlas.

Each script is run as a command (the way the launcher runs it) with the atlas and the output directory as options and
the metadata directory from the environment; the outputs are checked against a hand count.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from release_support import write_release_tables

REPO = Path(__file__).resolve().parents[2]
VAL = REPO / "validation"

# sample -> (study, hpv_status, kit, viral UMIs of its cells, dominant type, hpv_types string, saturation)
SAMPLES = {
    "S1": ("GSE1", "Positive", "3prime_v3", [4, 3, 0, 0], "HPV16", "HPV16:7", "55.0%"),
    "S2": ("GSE1", "Negative", "5prime", [0, 0, 0, 0], "-", "-", "30.0%"),
    "S3": ("GSE2", "Positive", "3prime_v2", [0, 0, 0, 0], "-", "-", "85.0%"),
    "S4": ("GSE2", "Positive", "5prime", [2, 2, 5, 0], "HPV16", "HPV16:9;HPV33:0", "62.5%"),
}
COARSE = ["T_cell", "Myeloid", "Epithelial", "T_cell"]          # per cell position within a sample
CELLS = 4


def _atlas(path: Path) -> Path:
    rows = []
    for s, (study, _, _, umis, dom, types, sat) in SAMPLES.items():
        for i in range(CELLS):
            rows.append({"sample_id": s, "study_accession": study, "geo_series": study, "consensus_coarse": COARSE[i],
                         "marker_coarse": COARSE[i] if i != 3 else "Myeloid",
                         "celltypist_coarse": COARSE[i] if i < 2 else "Unknown",
                         "celltypist_HNSCC_predicted_labels": COARSE[i], "popv_coarse": "Unknown",
                         "hpv_total_umis": float(sum(umis)), "hpv_pos_cells": float(sum(1 for u in umis if u)),
                         "pct_hpv_cells": 100.0 * sum(1 for u in umis if u) / CELLS,
                         "hpv_dominant_type": dom, "hpv_expression_evidence": "HPV52" if s == "S3" else "-",
                         "hpv_types": types, "sequencing_saturation": sat, "n_genes_by_counts": 900.0 + 10 * i})
    obs = pd.DataFrame(rows)
    obs.index = [f"{r.sample_id}_c{i}" for i, r in enumerate(obs.itertuples())]
    for c in ("sample_id", "study_accession", "geo_series", "consensus_coarse", "marker_coarse", "celltypist_coarse",
              "celltypist_HNSCC_predicted_labels", "popv_coarse", "hpv_dominant_type", "hpv_expression_evidence", "hpv_types"):
        obs[c] = obs[c].astype("category")
    n = len(obs)
    X = sp.csr_matrix(np.ones((n, 3), dtype=np.float32))
    ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=["G0", "G1", "HPV16_E6"])).write_h5ad(path)
    return path


def _master(directory: Path) -> Path:
    return write_release_tables(directory, pd.DataFrame({"sample_id": list(SAMPLES), "hpv_status": [v[1] for v in SAMPLES.values()],
                                                          "chemistry_kit": [v[2] for v in SAMPLES.values()]}))


@pytest.fixture
def world(tmp_path):
    return dict(atlas=_atlas(tmp_path / "atlas.h5ad"), meta=_master(tmp_path / "meta"), out=tmp_path / "out", tmp=tmp_path)


def run(script: str, world, *extra, meta=True, ok=(0,)):
    env = {k: v for k, v in os.environ.items() if not k.startswith("HNSCOPE_")}
    env["PYTHONPATH"] = str(REPO)
    if meta:
        env["HNSCOPE_METADATA_DIR"] = str(world["meta"])
    r = subprocess.run([sys.executable, str(VAL / f"{script}.py"), "--atlas", str(world["atlas"]), "--out-dir", str(world["out"]), *extra],
                       capture_output=True, text=True, env=env)
    assert r.returncode in ok, r.stdout[-800:] + r.stderr[-1500:]
    assert "Traceback" not in r.stderr, r.stderr[-1500:]
    return r


def stats(world) -> Path:
    return world["out"] / "validation" / "stats"


def test_consensus_tiers_count_the_votes_of_the_three_voters(world):
    run("v1_consensus_tiers", world)
    summ = json.loads((stats(world) / "consensus_tiers_summary.json").read_text())
    # per sample: cell 0 = (T,T,T) high; cell 1 = (M,M,M) high; cell 2 = (E, unknown, E) -> 2 votes medium;
    # cell 3 = marker Myeloid, immune Unknown, hnscc T_cell -> 1 vote each -> modal count 1 -> low
    assert summ["tier_counts"] == {"high": 8, "medium": 4, "low": 4}
    assert summ["n_cells"] == 16 and summ["popv_excluded_degenerate"] is True
    per = pd.read_csv(stats(world) / "consensus_tiers_per_compartment.csv").set_index("compartment")
    assert per.loc["Epithelial", "n_cells"] == 4 and per.loc["Epithelial", "pct_high_3of3"] == 0.0
    obs = pd.read_parquet(stats(world) / "consensus3_obs.parquet")
    assert len(obs) == 16 and set(obs.columns) == {"consensus3_label", "consensus3_conf", "consensus3_nagree"}


def test_per_study_proportions_have_wilson_intervals_and_the_robustness_table(world):
    run("v2_per_study", world, ok=(0, 1))
    prop = pd.read_csv(stats(world) / "per_study_compartment_proportions.csv")
    row = prop[(prop.study_accession == "GSE1") & (prop.compartment == "T_cell")].iloc[0]
    assert row.n_cells_study == 8 and row.n_cells_compartment == 4 and row.proportion == 0.5   # S1 and S2: T_cell at positions 0 and 3
    assert row.wilson_lo < 0.5 < row.wilson_hi
    rob = pd.read_csv(stats(world) / "compartment_study_robustness.csv").set_index("compartment")
    assert rob.loc["T_cell", "n_studies_present_ge_1pct"] == 2 and rob.loc["T_cell", "n_studies_total"] == 2
    assert bool(rob.loc["T_cell", "is_major"])


def test_strain_audit_reports_measured_umi_not_metadata_flags(world):
    r = run("v3_strain_pc", world, ok=(0, 1))
    pres = pd.read_csv(stats(world) / "v3_strain_presence.tsv", sep="\t").set_index("strain")
    assert pres.loc["HPV16", "total_umis"] == 7 + 9 and pres.loc["HPV16", "n_samples_any_umi"] == 2
    assert not bool(pres.loc["HPV33", "present_in_atlas"])            # "HPV33:0": listed, but zero reads
    assert bool(pres.loc["HPV52", "metadata_evidence_only"]) and not bool(pres.loc["HPV52", "present_in_atlas"])
    summ = json.loads((stats(world) / "v3_strain_summary.json").read_text())
    assert summ["must_be_absent"] == ["HPV18", "HPV31", "HPV52", "HPV58"]
    assert summ["absence_violations"] == [] and summ["metadata_evidence_only"] == ["HPV52"] and summ["GATE_PASS"] is True
    assert r.returncode == 0


def test_chemistry_sensitivity_counts_detected_positive_samples_per_kit(world):
    run("v3_chemistry", world)
    st = stats(world)
    summ = json.loads((st / "v3_chemistry_summary.json").read_text())
    # clinically positive: S1 (3prime_v3, detected), S3 (3prime_v2, not), S4 (5prime, detected)
    assert summ["n_clinical_positive"] == 3 and summ["n_hpv_detected_among_clinical_positive"] == 2
    assert summ["per_kit_counts"] == {"3prime_v2": [0, 1], "3prime_v3": [1, 1], "5prime": [1, 1]}
    assert summ["per_chemistry_class_sensitivity"] == {"3prime": 0.5, "5prime": 1.0}
    per = pd.read_csv(st / "v3_chemistry_per_sample.tsv", sep="\t").set_index("sample_id")
    assert per.loc["S3", "saturation_bin"] == "70-85" and per.loc["S2", "chem_class"] == "5prime"
    assert summ["metadata_table"] == str(world["meta"] / "metadata_master_full.tsv")


def test_chemistry_refuses_a_master_without_chemistry_kit(world):
    for name in ("metadata_master_full.tsv", "metadata.tsv"):
        m = world["meta"] / name
        pd.read_csv(m, sep="\t").drop(columns="chemistry_kit").to_csv(m, sep="\t", index=False)
    r = subprocess.run([sys.executable, str(VAL / "v3_chemistry.py"), "--atlas", str(world["atlas"]), "--out-dir", str(world["out"])],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO), "HNSCOPE_METADATA_DIR": str(world["meta"])})
    assert r.returncode != 0 and "chemistry_kit" in r.stderr and not world["out"].exists()


# ------------------------------------------------------------------ Numbat panel consumers
def _panel(world):
    """hpv_percell_obs.parquet + two numbat_out files (S1, S4) with known calls."""
    obs = ad.read_h5ad(world["atlas"], backed="r").obs
    per = pd.DataFrame({"cell_id": obs.index.astype(str), "sample_id": obs.sample_id.astype(str).to_numpy()})
    umis = []
    for s in SAMPLES:
        umis += SAMPLES[s][3]
    per["hpv_umi_percell"] = umis
    per["hpv_cell_infected"] = [u >= 2 for u in umis]
    st = stats(world)
    st.mkdir(parents=True, exist_ok=True)
    per.to_parquet(st / "hpv_percell_obs.parquet")
    nd = world["out"] / "validation" / "numbat_out"
    nd.mkdir(parents=True, exist_ok=True)
    calls = {"S1": ["malignant", "malignant", "normal_epithelial", "T_cell"], "S4": ["malignant", "normal_epithelial", "malignant", "Myeloid"]}
    for s, mc in calls.items():
        idx = [f"{s}_c{i}" for i in range(CELLS)]
        full = per.index[per.sample_id == s]
        o = pd.DataFrame({"sample_id": pd.Categorical([s] * CELLS), "malignant_call": pd.Categorical(mc)},
                         index=per.cell_id[per.sample_id == s].to_numpy())
        ad.AnnData(X=sp.csr_matrix((CELLS, 2), dtype=np.float32), obs=o).write_h5ad(nd / f"{s}.cnv.h5ad")
    return per


def test_tropism_crosses_numbat_calls_with_per_cell_hpv(world):
    _panel(world)
    r = subprocess.run([sys.executable, str(VAL / "v3_tropism.py"), "--out-dir", str(world["out"])],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO)})
    assert "Traceback" not in r.stderr, r.stderr[-1500:]
    summ = json.loads((stats(world) / "v3_tropism_summary.json").read_text())
    assert r.returncode == (0 if summ["GATE_PASS"] else 1)             # the gate is the exit status; the outputs are written either way
    # panel cells: S1 UMIs [4,3,0,0] calls [mal, mal, norm, T]; S4 UMIs [2,2,5,0] calls [mal, norm, mal, Mye]
    assert summ["n_numbat_cells"] == 8 and summ["n_joined"] == 8
    # infected (>=2 UMI): S1 mal x2; S4 mal, norm, mal  -> 5 infected, 4 of them malignant
    assert summ["n_infected_cells_in_panel"] == 5
    assert summ["infected_cell_counts_by_group"] == {"malignant": 4, "normal_epithelial": 1}
    assert summ["pct_infected_epithelial_that_are_malignant"] == 80.0
    assert "interpretation" not in summ
    by = pd.read_csv(stats(world) / "v3_tropism_by_group.tsv", sep="\t").set_index("group")
    assert by.loc["malignant", "n_cells"] == 4 and by.loc["malignant", "n_infected"] == 4
    assert by.loc["immune_stroma", "n_infected"] == 0


def test_tropism_names_the_missing_step(world):
    r = subprocess.run([sys.executable, str(VAL / "v3_tropism.py"), "--out-dir", str(world["out"])],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO)})
    assert r.returncode != 0 and "v3_percell_tag.py" in r.stderr and "Traceback" not in r.stderr


def test_append_writes_seven_obs_columns_in_place_and_leaves_x_alone(world):
    per = _panel(world)
    st = stats(world)
    n = len(per)
    cons = ad.read_h5ad(world["atlas"], backed="r").obs.consensus_coarse.astype(str).to_numpy()
    pd.DataFrame({"consensus3_label": cons, "consensus3_conf": ["high"] * n, "consensus3_nagree": [3] * n}).to_parquet(st / "consensus3_obs.parquet")
    pd.DataFrame({"l2_subtype": ["NA"] * n, "l2_compartment": cons}).to_parquet(st / "l2_subtype.parquet")
    before = ad.read_h5ad(world["atlas"])
    x_before = before.X.toarray().copy()
    r = subprocess.run([sys.executable, str(VAL / "append_validation_obs.py"), "--atlas", str(world["atlas"]), "--out-dir", str(world["out"])],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO)})
    assert r.returncode == 0 and "APPEND_VALIDATION_OBS_DONE" in r.stdout, r.stdout[-800:] + r.stderr[-1500:]
    after = ad.read_h5ad(world["atlas"])
    for c in ("consensus3_label", "consensus3_conf", "consensus3_nagree", "l2_subtype", "l2_compartment", "hpv_cell_infected", "malignant_call"):
        assert c in after.obs.columns, c
    assert (after.X.toarray() == x_before).all()
    assert int(after.obs.hpv_cell_infected.sum()) == int(per.hpv_cell_infected.sum())
    mc = after.obs.malignant_call.astype(str)
    assert (mc != "NA").sum() == 8 and (mc == "malignant").sum() == 4          # only the two panel samples carry a call
    assert (mc[after.obs.sample_id.astype(str).isin(["S2", "S3"])] == "NA").all()


def test_append_needs_an_explicit_atlas_and_never_defaults_to_the_release_atlas(world):
    r = subprocess.run([sys.executable, str(VAL / "append_validation_obs.py"), "--out-dir", str(world["out"])],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO), "HNSCOPE_RELEASE_DIR": str(world["tmp"])})
    assert r.returncode != 0 and "--atlas" in r.stderr


def test_tme_contrast_reads_the_positional_l2_labels(world):
    """l2_subtype.parquet is full length in atlas order: the L2 contrast joins it by position and drops the 'NA' cells."""
    st = stats(world)
    st.mkdir(parents=True)
    n = len(SAMPLES) * CELLS
    pd.DataFrame({"l2_subtype": (["Treg", "NA", "NA", "Th1"] * len(SAMPLES)), "l2_compartment": ["T_cell"] * n}).to_parquet(st / "l2_subtype.parquet")
    run("v3_tme_contrast", world)
    summ = json.loads((st / "v3_tme_summary.json").read_text())
    assert summ["l2_run"] is True
    l2 = pd.read_csv(st / "v3_tme_contrast_L2.tsv", sep="\t")
    assert set(l2["compartment"]) == {"Treg", "Th1"}                       # the 'NA' cells are not a subtype


def test_tme_contrast_skips_an_l2_table_of_the_wrong_length(world):
    st = stats(world)
    st.mkdir(parents=True)
    pd.DataFrame({"l2_subtype": ["Treg"] * 3, "l2_compartment": ["T_cell"] * 3}).to_parquet(st / "l2_subtype.parquet")
    r = run("v3_tme_contrast", world)
    assert json.loads((st / "v3_tme_summary.json").read_text())["l2_run"] is False
    assert "rows, the atlas" in r.stdout


@pytest.mark.parametrize("script", ["v2_per_study", "v2_marker_auroc"])
def test_a_gate_that_is_not_met_exits_1_after_the_outputs_are_written(world, script):
    r = run(script, world, ok=(0, 1))
    gate = [l for l in r.stdout.splitlines() if l.startswith("GATE ")]
    assert gate and r.returncode == (0 if "PASS" in gate[-1] else 1)
