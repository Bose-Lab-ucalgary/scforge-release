"""validation/v3_{concordance,percell_tag,gsa_recheck,tme_contrast}.py on a tiny synthetic atlas.

What is pinned (all four scripts share it):
  * the author-reported label comes from the release's metadata_master_full.tsv (the directory is
    $HNSCOPE_METADATA_DIR or --meta-dir, else the release's metadata/), never from the atlas obs; a master without
    the release's `hpv_status_flag` column is refused before anything is read or written;
  * every output goes under <out_dir>/validation/{stats,figures}, and nothing is written beside the atlas;
  * the summaries record which metadata produced them (path + sha256).
and, per script, the behaviour of the release labels: an author-Negative sample
with strong expression is a false positive at every gate, fails the
per-cell validation gate, and is what the GSA re-check flags. The fixture also carries boundary cases of
the strict per-cell rule (exactly 2 cells with exactly 2 UMIs; 1 cell with 2 UMIs) and unlabelled samples
that express HPV, which must never count as false positives.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from release_support import write_release_tables
from scipy.stats import false_discovery_control, mannwhitneyu

SCRIPTS = Path(__file__).resolve().parents[2] / "validation"
SCRIPT_NAMES = ["v3_concordance", "v3_percell_tag", "v3_gsa_recheck", "v3_tme_contrast"]

CELLS = 20
# sample -> (author label, viral UMIs of each of its 20 cells, study)
SAMPLES = {
    "S_POS_HI": ("Positive", [5] * 12 + [0] * 8, "HRA003921"),        # strong expression
    "S_POS_NO": ("Positive", [0] * 20, "GSE1"),                       # false negative
    "S_NEG_NO": ("Negative", [0] * 20, "GSE1"),                       # true negative
    "S_NEG_TR": ("Negative", [1] + [0] * 19, "HRA003921"),            # trace: 1 cell, 1 UMI (the any gate, not the strict one)
    "S_NEG_HI": ("Negative", [0] * 11 + [4] * 9, "HRA003921"),        # author-negative with strong expression
    "S_NEG_B2": ("Negative", [2, 2, 1, 1, 1] + [0] * 15, "GSE1"),     # exactly 2 cells with exactly 2 UMIs: passes the strict rule
    "S_NEG_1U": ("Negative", [2, 1, 1] + [0] * 17, "GSE1"),           # 1 cell with 2 UMIs, 2 with 1: fails the strict rule
    "S_UNL": (None, [0] * 16 + [3, 3, 3, 4], "GSE2"),                 # unlabelled, infected cells, last cell carries UMIs
    "S_GSA_N45": ("Negative", [1, 1] + [0] * 18, "HRA003921"),        # author-negative, expressing, but HPV45 not HPV16
    "S_GSA_UNL": (None, [0] * 15 + [3] * 5, "HRA003921"),             # unlabelled GSA sample expressing HPV16 (last sample)
}
DOMINANT = {"S_GSA_N45": "HPV45"}                                      # every other expressing sample is HPV16
COARSE = ["T_cell", "Myeloid", "B_cell", "Epithelial"]
TOTAL_UMIS = {s: float(sum(v[1])) for s, v in SAMPLES.items()}
POS_CELLS = {s: float(sum(1 for x in v[1] if x > 0)) for s, v in SAMPLES.items()}


def _load(name: str):
    """Fresh import of the script."""
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_master(path: Path, labels: dict, flag: dict | None = None, concordance: dict | None = None,
                  with_flag_column: bool = True):
    """The metadata tables in the directory of ``path`` (the master is metadata_master_full.tsv)."""
    flag = flag or {}
    concordance = concordance or {}
    rows = [{"sample_id": s, "hpv_status": labels.get(s) or "", "hpv_concordance": concordance.get(s, ""),
             "hpv_status_flag": flag.get(s, "")} for s in SAMPLES]
    write_release_tables(path.parent, pd.DataFrame(rows), drop_columns=() if with_flag_column else ("hpv_status_flag",))


def _str_cat(f, name, values):
    """anndata categorical obs column (categories + codes)."""
    cats = sorted(set(values))
    g = f["obs"].create_group(name)
    g.create_dataset("categories", data=np.array(cats, dtype="S"))
    g.create_dataset("codes", data=np.array([cats.index(v) for v in values], dtype="int8"))


def _make_atlas(root: Path) -> Path:
    atlas = root / "atlas" / "final_atlas.h5ad"
    atlas.parent.mkdir(parents=True)
    sid, study, umi_cell = [], [], []
    for s, (_, per_cell, st) in SAMPLES.items():
        sid += [s] * CELLS
        study += [st] * CELLS
        umi_cell += per_cell
    n = len(sid)
    cell_id = [f"c{i:03d}" for i in range(n)]
    coarse = [COARSE[i % 4] for i in range(n)]
    with h5py.File(atlas, "w") as f:
        f.create_group("obs").attrs["_index"] = "_index"
        f["obs"].create_dataset("_index", data=np.array(cell_id, dtype="S"))
        _str_cat(f, "sample_id", sid)
        _str_cat(f, "study_accession", study)
        _str_cat(f, "geo_series", study)
        _str_cat(f, "consensus_coarse", coarse)
        _str_cat(f, "hpv_dominant_type", [DOMINANT.get(s, "HPV16") if TOTAL_UMIS[s] else "-" for s in sid])
        f["obs"].create_dataset("hpv_total_umis", data=np.array([TOTAL_UMIS[s] for s in sid]))
        f["obs"].create_dataset("hpv_pos_cells", data=np.array([POS_CELLS[s] for s in sid]))
        f["obs"].create_dataset("pct_hpv_cells", data=np.array([100 * POS_CELLS[s] / CELLS for s in sid]))
        # stale label-derived column: must NOT be what the GSA table reports
        _str_cat(f, "hpv_concordance", ["STALE_OBS_VALUE"] * n)
        # counts: 6 ordinary genes + 2 HPV features; HPV16_E6 carries the per-cell viral UMI
        var = [f"G{i}" for i in range(6)] + ["HPV16_E6", "HPV18_E6"]
        f.create_group("var").attrs["_index"] = "_index"
        f["var"].create_dataset("_index", data=np.array(var, dtype="S"))
        dense = np.zeros((n, len(var)), dtype=np.float32)
        dense[:, 0] = 3                       # every cell has non-viral counts
        dense[:, 6] = umi_cell                # HPV16_E6
        csr = sp.csr_matrix(dense)
        f.create_group("layers")
        g = f["layers"].create_group("counts")
        g.attrs["encoding-type"] = "csr_matrix"
        g.create_dataset("data", data=csr.data)
        g.create_dataset("indices", data=csr.indices.astype(np.int64))
        g.create_dataset("indptr", data=csr.indptr.astype(np.int64))
    return atlas


@pytest.fixture
def world(tmp_path, monkeypatch):
    atlas = _make_atlas(tmp_path)
    meta_dir = tmp_path / "meta"
    labels = {s: v[0] for s, v in SAMPLES.items()}
    _write_master(meta_dir / "metadata_master_full.tsv", labels,
                  flag={"S_NEG_HI": "author_negative_expression_positive"},
                  concordance={"S_NEG_HI": "DISCORDANT_neg_label_has_expr", "S_POS_HI": "CONCORDANT_POS"})
    for var in ("HNSCOPE_RELEASE_DIR", "HNSCOPE_OUT_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HNSCOPE_METADATA_DIR", str(meta_dir))
    return dict(atlas=atlas, meta_dir=meta_dir, out=tmp_path / "out", labels=labels)


def _relabel(world, **changes):
    """Rewrite the master with some labels changed (flag column kept)."""
    labels = dict(world["labels"], **changes)
    _write_master(world["meta_dir"] / "metadata_master_full.tsv", labels,
                  flag={"S_NEG_HI": "author_negative_expression_positive"})
    return labels


def _nothing_beside_the_atlas(atlas: Path):
    assert sorted(p.name for p in atlas.parent.iterdir()) == ["final_atlas.h5ad"], "outputs belong under out_dir"


# ------------------------------------------------------------------------------------ label directory
@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_label_directory_follows_the_environment_and_the_option(name, world, tmp_path):
    """The metadata tables come from $HNSCOPE_METADATA_DIR, and --meta-dir (the main() argument) overrides it."""
    master = world["meta_dir"] / "metadata_master_full.tsv"
    _load(name).main(str(world["atlas"]), str(world["out"]))
    summ_name = {"v3_concordance": "v3_concordance_summary.json", "v3_percell_tag": "v3_percell_summary.json",
                 "v3_gsa_recheck": "v3_gsa_summary.json", "v3_tme_contrast": "v3_tme_summary.json"}[name]
    summ = json.loads((world["out"] / "validation" / "stats" / summ_name).read_text())
    assert summ["hpv_status_source"] == str(master)
    other = tmp_path / "other"
    _write_master(other / "metadata_master_full.tsv", world["labels"], flag={"S_NEG_HI": "x"})
    _load(name).main(str(world["atlas"]), str(tmp_path / "out_other"), str(other))
    summ = json.loads((tmp_path / "out_other" / "validation" / "stats" / summ_name).read_text())
    assert summ["hpv_status_source"] == str(other / "metadata_master_full.tsv")


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_scripts_refuse_a_master_without_hpv_status_flag(name, world):
    """A master without the hpv_status_flag column is refused before the atlas is read or anything is written."""
    _write_master(world["meta_dir"] / "metadata_master_full.tsv", world["labels"], with_flag_column=False)
    with pytest.raises(SystemExit) as e:
        _load(name).main(str(world["atlas"]), str(world["out"]))
    assert "hpv_status_flag" in str(e.value) and "HNSCOPE_METADATA_DIR" in str(e.value)
    assert not world["out"].exists(), "nothing may be written when the master is refused"
    _nothing_beside_the_atlas(world["atlas"])


# ------------------------------------------------------------------------------- v3_concordance
def test_concordance_scores_the_master_label_and_counts_the_flagged_sample_as_fp(world):
    mod = _load("v3_concordance")
    rc = mod.main(str(world["atlas"]), str(world["out"]))
    st = world["out"] / "validation" / "stats"
    conf = pd.read_csv(st / "v3_concordance_confusion.tsv", sep="\t").set_index("gate")
    # labelled: 2 pos (S_POS_HI detected, S_POS_NO not); 6 neg (S_NEG_NO clean; S_NEG_TR, _HI, _B2, _1U, S_GSA_N45 detected)
    assert conf.loc["any", ["TP", "FP", "FN", "TN"]].tolist() == [1, 5, 1, 1]
    assert conf.loc["ge1_cell", ["TP", "FP", "FN", "TN"]].tolist() == [1, 5, 1, 1]
    # pos_cells >= 2 (barcodes with ANY viral UMI): S_NEG_TR has one such cell and drops out
    assert conf.loc["ge2_cell", ["TP", "FP", "FN", "TN"]].tolist() == [1, 4, 1, 2]
    summ = json.loads((st / "v3_concordance_summary.json").read_text())
    assert summ["n_labeled_samples"] == 8 and summ["n_unlabeled_excluded"] == 2     # S_UNL, S_GSA_UNL are not scored
    assert summ["chosen_gate_false_positive_samples"] == ["S_NEG_HI", "S_NEG_B2", "S_NEG_1U", "S_GSA_N45", "S_NEG_TR"]  # UMIs desc
    assert summ["chosen_gate_false_positives"] == 5
    assert summ["hpv_status_source"] == str(world["meta_dir"] / "metadata_master_full.tsv")
    assert summ["hpv_status_source_sha256"] == hashlib.sha256(
        (world["meta_dir"] / "metadata_master_full.tsv").read_bytes()).hexdigest()
    assert summ["GATE_PASS"] is False and rc == 1        # specificity 1/6 < 0.95
    _nothing_beside_the_atlas(world["atlas"])


def test_concordance_sweep_rows_match_an_independent_recount(world):
    """Fig 4g draws the whole sweep, so every row is recounted from the fixture's per-sample UMIs."""
    mod = _load("v3_concordance")
    mod.main(str(world["atlas"]), str(world["out"]))
    sw = pd.read_csv(world["out"] / "validation" / "stats" / "v3_concordance_umi_sweep.tsv", sep="\t")
    lab = {s: v[0] for s, v in SAMPLES.items() if v[0] in ("Positive", "Negative")}
    umis = np.array([TOTAL_UMIS[s] for s in lab])
    pos = np.array([lab[s] == "Positive" for s in lab])
    assert {0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000} <= set(sw.umi_threshold)
    assert sw.umi_threshold.is_monotonic_increasing
    for r in sw.itertuples():
        call = umis > 0 if r.umi_threshold == 0 else umis >= max(r.umi_threshold, 1)
        tp, fp = int((call & pos).sum()), int((call & ~pos).sum())
        fn, tn = int((~call & pos).sum()), int((~call & ~pos).sum())
        assert (r.TP, r.FP, r.FN, r.TN) == (tp, fp, fn, tn), r
        assert r.sensitivity == pytest.approx(tp / (tp + fn), abs=1e-4)
        assert r.specificity == pytest.approx(tn / (tn + fp), abs=1e-4)
    first = sw.iloc[0]
    assert (int(first.umi_threshold), int(first.TP), int(first.FP)) == (0, 1, 5)


def test_concordance_flips_with_the_label(world):
    """The same atlas, scored against a different label (S_NEG_HI = Positive), has one FP fewer."""
    _relabel(world, S_NEG_HI="Positive")
    _load("v3_concordance").main(str(world["atlas"]), str(world["out"]))
    conf = pd.read_csv(world["out"] / "validation" / "stats" / "v3_concordance_confusion.tsv", sep="\t").set_index("gate")
    assert conf.loc["any", ["TP", "FP", "FN", "TN"]].tolist() == [2, 4, 1, 1]


# ------------------------------------------------------------------------------- v3_percell_tag
def test_percell_gate_fails_when_infected_cells_sit_in_an_author_negative_sample(world):
    mod = _load("v3_percell_tag")
    rc = mod.main(str(world["atlas"]), str(world["out"]))
    st = world["out"] / "validation" / "stats"
    summ = json.loads((st / "v3_percell_summary.json").read_text())
    # infected = cells with >= 2 viral UMIs in a sample that has >= 2 such cells:
    #   S_POS_HI 12, S_NEG_HI 9, S_NEG_B2 2 (exactly at the boundary), S_UNL 4, S_GSA_UNL 5; S_NEG_1U has only 1 such cell
    assert summ["n_infected_cells"] == 32 and summ["n_samples_passing_gate"] == 5
    # false positives are infected cells in AUTHOR-NEGATIVE samples; the unlabelled samples' infected cells are not
    assert summ["clinical_negative_false_positive_infected_cells"] == 11
    assert summ["clinical_negative_fp_samples"] == ["S_NEG_B2", "S_NEG_HI"]
    assert summ["clinical_negative_fp_cells_by_sample"] == {"S_NEG_HI": 9, "S_NEG_B2": 2}
    assert "clinical_negative_fp_sample_flags" not in summ
    assert summ["GATE_PASS"] is False and rc == 1
    assert summ["hpv_status_source"] == str(world["meta_dir"] / "metadata_master_full.tsv")
    per_cell = pd.read_parquet(st / "hpv_percell_obs.parquet")
    assert len(per_cell) == CELLS * len(SAMPLES)
    assert per_cell.groupby("sample_id").hpv_cell_infected.sum().to_dict() == {
        "S_POS_HI": 12, "S_NEG_HI": 9, "S_NEG_B2": 2, "S_UNL": 4, "S_GSA_UNL": 5,
        "S_POS_NO": 0, "S_NEG_NO": 0, "S_NEG_TR": 0, "S_NEG_1U": 0, "S_GSA_N45": 0}
    # the per-cell UMI itself (not only the flag), including the very last cell of the matrix
    assert per_cell.groupby("sample_id").hpv_umi_percell.sum().to_dict() == {s: int(v) for s, v in TOTAL_UMIS.items()}
    assert int(per_cell.iloc[-1].hpv_umi_percell) == 3 and per_cell.iloc[-1].sample_id == "S_GSA_UNL"
    # the per-sample table carries the label it was gated against
    ps = pd.read_csv(st / "hpv_percell_per_sample.tsv", sep="\t").set_index("sample_id")
    assert ps.clinical_hpv_status.fillna("").to_dict() == {s: (v[0] or "") for s, v in SAMPLES.items()}
    assert ps.n_infected_cells.to_dict()["S_NEG_HI"] == 9 and bool(ps.sample_passes["S_NEG_B2"])
    assert not bool(ps.sample_passes["S_NEG_1U"])
    _nothing_beside_the_atlas(world["atlas"])


def test_percell_tag_is_label_independent_and_the_gate_follows_the_labels(world, tmp_path):
    mod = _load("v3_percell_tag")
    mod.main(str(world["atlas"]), str(world["out"]))
    before = pd.read_parquet(world["out"] / "validation" / "stats" / "hpv_percell_obs.parquet")
    # alternative labels: the two samples with infected cells are labelled Positive -> nothing to fail on
    _relabel(world, S_NEG_HI="Positive", S_NEG_B2="Positive")
    out2 = tmp_path / "out2"
    rc = _load("v3_percell_tag").main(str(world["atlas"]), str(out2))
    summ = json.loads((out2 / "validation" / "stats" / "v3_percell_summary.json").read_text())
    assert rc == 0 and summ["GATE_PASS"] is True
    assert summ["clinical_negative_false_positive_infected_cells"] == 0
    assert summ["clinical_negative_fp_cells_by_sample"] == {}
    pd.testing.assert_frame_equal(before, pd.read_parquet(out2 / "validation" / "stats" / "hpv_percell_obs.parquet"))
    ps = pd.read_csv(out2 / "validation" / "stats" / "hpv_percell_per_sample.tsv", sep="\t").set_index("sample_id")
    assert ps.clinical_hpv_status["S_NEG_HI"] == "Positive"


def test_percell_result_does_not_depend_on_the_chunk_size(world, tmp_path):
    big = _load("v3_percell_tag")
    big.main(str(world["atlas"]), str(world["out"]))
    small = _load("v3_percell_tag")
    small.CHUNK = 7                       # not a divisor of 180 cells: exercises the ragged last block
    small.main(str(world["atlas"]), str(tmp_path / "out_small"))
    pd.testing.assert_frame_equal(pd.read_parquet(world["out"] / "validation" / "stats" / "hpv_percell_obs.parquet"),
                                  pd.read_parquet(tmp_path / "out_small" / "validation" / "stats" / "hpv_percell_obs.parquet"))


# ------------------------------------------------------------------------------- v3_gsa_recheck
def test_gsa_reports_the_discordant_samples_and_fails_while_a_sample_has_no_verdict(world):
    mod = _load("v3_gsa_recheck")
    rc = mod.main(str(world["atlas"]), str(world["out"]))
    st = world["out"] / "validation" / "stats"
    summ = json.loads((st / "v3_gsa_summary.json").read_text())
    assert summ["n_samples"] == 5                       # the five HRA003921 samples
    # S_NEG_TR has a single viral UMI (the any-detection boundary); S_GSA_N45 expresses HPV45, not HPV16
    assert summ["discordant_samples"] == ["S_NEG_HI", "S_NEG_TR"]
    # an UNLABELLED expressing sample, and an author-negative sample expressing another type, get no verdict
    assert summ["n_samples_without_verdict"] == 2
    assert summ["GATE_PASS"] is False and rc == 1
    assert not any(k.startswith("known_hard") for k in summ)
    tab = pd.read_csv(st / "v3_gsa_hra003921_per_sample.tsv", sep="\t").set_index("sample_id")
    assert tab.loc["S_NEG_HI", "verdict"] == "DISCORDANT_neg_label_HPV16_expr"
    assert tab.loc["S_NEG_HI", "hpv_concordance"] == "DISCORDANT_neg_label_has_expr"   # master, not "STALE_OBS_VALUE"
    assert tab.loc["S_POS_HI", "hpv_concordance"] == "CONCORDANT_POS"
    assert tab.loc["S_GSA_UNL", "verdict"] == "OTHER" and tab.loc["S_GSA_N45", "verdict"] == "OTHER"
    assert "STALE_OBS_VALUE" not in (st / "v3_gsa_hra003921_per_sample.tsv").read_text()
    _nothing_beside_the_atlas(world["atlas"])


def test_gsa_gate_passes_when_every_sample_has_a_verdict(world):
    """With every HRA003921 sample labelled, each one is concordant or discordant: the discordant ones are reported, not scored."""
    _relabel(world, S_GSA_N45="Positive", S_GSA_UNL="Positive")
    mod = _load("v3_gsa_recheck")
    rc = mod.main(str(world["atlas"]), str(world["out"]))
    summ = json.loads((world["out"] / "validation" / "stats" / "v3_gsa_summary.json").read_text())
    assert summ["n_samples_without_verdict"] == 0
    assert summ["discordant_samples"] == ["S_NEG_HI", "S_NEG_TR"]
    assert summ["GATE_PASS"] is True and rc == 0


def test_gsa_gate_is_not_a_count_of_discordant_samples(world):
    """No discordant sample and every sample with a verdict: the gate passes."""
    _relabel(world, S_NEG_HI="Positive", S_NEG_TR="Positive", S_GSA_N45="Positive", S_GSA_UNL="Positive")
    mod = _load("v3_gsa_recheck")
    rc = mod.main(str(world["atlas"]), str(world["out"]))
    summ = json.loads((world["out"] / "validation" / "stats" / "v3_gsa_summary.json").read_text())
    assert summ["discordant_samples"] == [] and summ["GATE_PASS"] is True and rc == 0


# ------------------------------------------------------------------------------ v3_tme_contrast
def test_tme_writes_to_outdir_and_labels_come_from_the_master(world):
    mod = _load("v3_tme_contrast")
    rc = mod.main(str(world["atlas"]), str(world["out"]))
    st = world["out"] / "validation" / "stats"
    summ = json.loads((st / "v3_tme_summary.json").read_text())
    assert (summ["n_pos"], summ["n_neg"]) == (2, 6) and summ["n_labeled_samples"] == 8
    assert summ["hpv_status_source"] == str(world["meta_dir"] / "metadata_master_full.tsv")
    props = pd.read_csv(st / "v3_tme_per_sample_proportions.tsv", sep="\t").set_index("sample_id")
    assert props.loc["S_NEG_HI", "hpv_status"] == "Negative"
    assert pd.isna(props.loc["S_UNL", "hpv_status"]) and pd.isna(props.loc["S_GSA_UNL", "hpv_status"])
    assert (st / "v3_tme_contrast_L1.tsv").exists() and rc == 0
    _nothing_beside_the_atlas(world["atlas"])


def test_tme_reads_l2_from_the_validation_stats_of_the_out_dir(world):
    stats = world["out"] / "validation" / "stats"
    stats.mkdir(parents=True)
    n = CELLS * len(SAMPLES)                       # the parquet is full length, in atlas obs order
    pd.DataFrame({"l2_subtype": [f"sub{i % 2}" for i in range(n)], "l2_compartment": ["T_cell"] * n}).to_parquet(stats / "l2_subtype.parquet")
    mod = _load("v3_tme_contrast")
    mod.main(str(world["atlas"]), str(world["out"]))
    assert (world["out"] / "validation" / "stats" / "v3_tme_contrast_L2.tsv").exists()
    assert json.loads((world["out"] / "validation" / "stats" / "v3_tme_summary.json").read_text())["l2_run"] is True


def test_tme_statistics_match_scipy_and_the_group_orientation(tmp_path, monkeypatch):
    """4 author-positive vs 4 author-negative samples with known compartment counts: medians, the two-sided
    Mann-Whitney p and the Benjamini-Hochberg q are recomputed here with scipy."""
    comps = ["T_cell", "B_cell", "Myeloid"]
    b_pos, b_neg = [12, 14, 16, 18], [2, 4, 6, 8]
    t_pos, t_neg = [20, 21, 19, 20], [20, 19, 21, 20]
    n_cells = 40
    samples, counts = {}, {}
    for i in range(4):
        samples[f"P{i}"] = "Positive"
        counts[f"P{i}"] = [t_pos[i], b_pos[i], n_cells - t_pos[i] - b_pos[i]]
        samples[f"N{i}"] = "Negative"
        counts[f"N{i}"] = [t_neg[i], b_neg[i], n_cells - t_neg[i] - b_neg[i]]
    atlas = tmp_path / "atlas.h5ad"
    sid, coarse = [], []
    for s, c in counts.items():
        for comp, k in zip(comps, c):
            sid += [s] * k
            coarse += [comp] * k
    n = len(sid)
    with h5py.File(atlas, "w") as f:
        f.create_group("obs").attrs["_index"] = "_index"
        f["obs"].create_dataset("_index", data=np.array([f"c{i}" for i in range(n)], dtype="S"))
        _str_cat(f, "sample_id", sid)
        _str_cat(f, "consensus_coarse", coarse)
        _str_cat(f, "geo_series", ["GSE1"] * n)
        _str_cat(f, "study_accession", ["GSE1"] * n)
    meta_dir = tmp_path / "meta"
    write_release_tables(meta_dir, pd.DataFrame({"sample_id": list(samples), "hpv_status": list(samples.values())}))
    monkeypatch.setenv("HNSCOPE_METADATA_DIR", str(meta_dir))
    assert _load("v3_tme_contrast").main(str(atlas), str(tmp_path / "out")) == 0
    res = pd.read_csv(tmp_path / "out" / "validation" / "stats" / "v3_tme_contrast_L1.tsv", sep="\t").set_index("compartment")
    prop = {s: np.array(c) / n_cells for s, c in counts.items()}
    exp = {}
    for j, comp in enumerate(comps):
        a = np.array([prop[s][j] for s in samples if samples[s] == "Positive"])
        b = np.array([prop[s][j] for s in samples if samples[s] == "Negative"])
        exp[comp] = dict(pos=np.median(a), neg=np.median(b), p=mannwhitneyu(a, b, alternative="two-sided").pvalue)
    q = false_discovery_control([exp[c]["p"] for c in comps], method="bh")
    for comp, qq in zip(comps, q):
        r = res.loc[comp]
        assert (r.n_pos, r.n_neg) == (4, 4)
        assert r.median_prop_HPVpos == pytest.approx(exp[comp]["pos"], abs=1e-4)      # groups not swapped, proportions not counts
        assert r.median_prop_HPVneg == pytest.approx(exp[comp]["neg"], abs=1e-4)
        assert r.pvalue == pytest.approx(exp[comp]["p"], rel=1e-9)                    # two-sided
        assert r.fdr_bh == pytest.approx(qq, rel=1e-9)                                # Benjamini-Hochberg
    assert res.loc["B_cell", "median_prop_HPVpos"] > res.loc["B_cell", "median_prop_HPVneg"]
    assert res.loc["Myeloid", "median_prop_HPVpos"] < res.loc["Myeloid", "median_prop_HPVneg"]


# ------------------------------------------------------------------------- command-line entry points
@pytest.mark.parametrize("name,expect", [("v3_concordance", "v3_concordance_summary.json"),
                                         ("v3_gsa_recheck", "v3_gsa_summary.json"),
                                         ("v3_tme_contrast", "v3_tme_summary.json"),
                                         ("v3_percell_tag", "v3_percell_summary.json")])
def test_cli_takes_the_atlas_and_the_output_directory_as_options(name, expect, world):
    """`script --atlas A --out-dir O`, with the label directory from the environment."""
    r = subprocess.run([sys.executable, str(SCRIPTS / f"{name}.py"), "--atlas", str(world["atlas"]), "--out-dir", str(world["out"])],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(SCRIPTS.parent)))
    assert r.returncode in (0, 1), r.stderr[-800:]          # 1 = a validation gate failed (expected on this fixture)
    assert "Traceback" not in r.stderr, r.stderr[-800:]
    summ = json.loads((world["out"] / "validation" / "stats" / expect).read_text())
    assert summ.get("hpv_status_source") == str(world["meta_dir"] / "metadata_master_full.tsv")
    _nothing_beside_the_atlas(world["atlas"])


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_cli_names_the_variable_when_no_labels_are_available(name, world):
    """With no metadata directory and no release directory the script stops and says which variable to set."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("HNSCOPE_")}
    env["PYTHONPATH"] = str(SCRIPTS.parent)
    r = subprocess.run([sys.executable, str(SCRIPTS / f"{name}.py"), "--atlas", str(world["atlas"]), "--out-dir", str(world["out"])],
                       capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "HNSCOPE_METADATA_DIR" in r.stderr and "README.md" in r.stderr
    assert "Traceback" not in r.stderr
    assert not world["out"].exists()


def test_cli_without_an_output_directory_names_the_variable(world):
    env = {k: v for k, v in os.environ.items() if not k.startswith("HNSCOPE_OUT") and not k.startswith("HNSCOPE_RELEASE")}
    env["PYTHONPATH"] = str(SCRIPTS.parent)
    r = subprocess.run([sys.executable, str(SCRIPTS / "v3_concordance.py"), "--atlas", str(world["atlas"])],
                       capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "HNSCOPE_OUT_DIR" in r.stderr and "Traceback" not in r.stderr


def test_percell_tag_reads_only_the_counts_layer(tmp_path):
    """The per-cell viral UMI come from layers['counts']; an atlas without it is refused instead of read from X."""
    import anndata as ad
    import scipy.sparse as sp
    X = sp.csr_matrix(np.ones((3, 2), dtype=np.float32))
    p = tmp_path / "nolayer.h5ad"
    ad.AnnData(X=X, var=pd.DataFrame(index=["G0", "HPV16_E6"])).write_h5ad(p)
    mod = _load("v3_percell_tag")
    import h5py
    with h5py.File(p, "r") as f, pytest.raises(RuntimeError, match="layers\\['counts'\\]"):
        mod.percell_hpv_umi_from_counts(f, np.array([1]), 3)
