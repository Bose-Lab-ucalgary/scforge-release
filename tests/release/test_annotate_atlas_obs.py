"""Tests for release/annotate_atlas_obs.py.

The tool copies the atlas .h5ad to a NEW file and rewrites only the per-sample metadata columns of the
copy's /obs from the master table (metadata_master_full.tsv), by sample_id.  Everything else in the file
(X, layers, raw, obsm, var, varm, uns, every other obs column) must stay identical.

All tests run on small synthetic atlases that have the real atlas's dtype zoo (int8/int16 categoricals, an all-NaN
float64 mirror column, float64 numbers, bool, int64, uncompressed int32 categoricals) -- no real data is touched.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sp = pytest.importorskip("scipy.sparse")
ad = pytest.importorskip("anndata")
h5py = pytest.importorskip("h5py")
from anndata.io import read_elem  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MODULE = Path(__import__("os").environ.get("ANNOTATE_ATLAS_OBS_MODULE") or REPO / "release" / "annotate_atlas_obs.py")   # env: mutation testing


@pytest.fixture(scope="module")
def pao():
    spec = importlib.util.spec_from_file_location("annotate_atlas_obs", MODULE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# synthetic atlas + master
# --------------------------------------------------------------------------- #
SAMPLES = ["SRX1", "SRX2", "SRX3", "SRX4", "SRX5", "SRX6"]
N_PER = [10, 12, 8, 15, 9, 6]
EXTRA_MASTER_ONLY = ["SRX7", "SRX8"]            # master rows that are not in the atlas

# per-sample ORIGINAL (released) values of the mirror columns
ATLAS_VALUES = {
    "study_accession": dict(zip(SAMPLES, ["SRP1", "SRP1", "SRP2", "SRP2", "SRP3", "SRP3"])),
    "patient_id": dict(zip(SAMPLES, ["P1", "P2", "P3", "P3", "P5", "P6"])),
    "sex": dict(zip(SAMPLES, ["Male", "Female", "Male", "", "Female", "Male"])),
    "t_stage": dict(zip(SAMPLES, ["60", "50-59", "45", "45", "70", ""])),
    "hpv_status": dict(zip(SAMPLES, ["Positive", "Positive", "Positive", "Negative", "", "Negative"])),
    "chemistry": dict(zip(SAMPLES, ["SC5P-R2", "SC3Pv3", "SC3Pv3", "SC5P-R2", "SC3Pv2", "SC3Pv2"])),
    "treatment_status": dict(zip(SAMPLES, ["naive", "naive", "naive", "naive", "naive", "Naive"])),
    "est_cells": dict(zip(SAMPLES, ["97,572", "58,079", "142,639", "97,572", "11,111", "22,222"])),
    "total_spots": dict(zip(SAMPLES, [1000.0, 2000.0, 3000.0, 4000.0, 123456.0, 6000.0])),
    "n_runs": dict(zip(SAMPLES, [1.0, 1.0, 2.0, 1.0, 1.0, 4.0])),
    "qc_flags": dict(zip(SAMPLES, ["", "hpv_unlabeled", "", "", "hpv_discordant", ""])),
}
# the values the master holds where they differ from the atlas obs (sample -> new value)
CHANGED = {
    "chemistry": {"SRX1": "SC3Pv2", "SRX4": "SC3Pv3"},            # categories change
    "patient_id": {"SRX2": "P2b"},
    "hpv_status": {"SRX3": "Negative"},
    "t_stage": {"SRX4": "46"},
    "total_spots": {"SRX5": 654321.0},                            # numeric stays float64
    "treatment_status": {"SRX6": "naive"},                        # the capitalised category disappears
}
COUNTRY = dict(zip(SAMPLES, ["Japan", "Japan", "USA", "USA", "China", "China"]))   # float64 all-NaN -> strings

# the mirror columns in the order the real obs (and the master) carry them
MIRROR_ORDER = ["curated", "study_accession", "patient_id", "sex", "t_stage", "hpv_status",
                "hpv_candidate_positive", "qc_flags", "treatment_status", "chemistry", "n_runs", "total_spots", "country",
                "est_cells"]
NEW_COLUMNS = ["donor_id", "chemistry_source", "chemistry_kit", "library_is_gex", "age_years",
               "tissue_class_canonical", "mean_reads_per_cell_canonical"]
LEFT_OUT = ["hpv_status_flag", "qc_flags"]              # columns of the master that the annotation step does not write to the obs


def master_value(col, sid):
    if col in CHANGED and sid in CHANGED[col]:
        return CHANGED[col][sid]
    return ATLAS_VALUES[col][sid]


def master_frame(drop_sample=None, dup_sample=False):
    """The master: the mirror columns in obs order, then the new columns, over atlas + non-atlas samples."""
    rows = []
    for sid in SAMPLES + EXTRA_MASTER_ONLY:
        in_atlas = sid in SAMPLES
        r = {"sample_id": sid}
        for col in MIRROR_ORDER:
            if col == "curated":
                r[col] = "Y"
            elif col == "hpv_candidate_positive":
                r[col] = ""                                     # stays all-NaN in obs
            elif col == "country":
                r[col] = COUNTRY.get(sid, "")
            elif in_atlas:
                v = master_value(col, sid)
                r[col] = f"{v:g}" if isinstance(v, float) else v
            else:
                r[col] = "x" + sid if col in ("patient_id", "study_accession") else ""
        r["donor_id"] = f"{r['study_accession']}-{r['patient_id']}" if in_atlas else ""
        r["chemistry_source"] = "cellranger_auto" if in_atlas else ""
        r["chemistry_kit"] = {"SC5P-R2": "5prime", "SC3Pv3": "3prime_v3", "SC3Pv2": "3prime_v2"}.get(r["chemistry"], "")
        r["library_is_gex"] = "True" if in_atlas else ""
        r["hpv_status_flag"] = "author_negative_expression_positive" if sid == "SRX3" else ""
        r["age_years"] = {"60": "60", "46": "46", "45": "45", "70": "70"}.get(r["t_stage"], "")
        r["tissue_class_canonical"] = "tumor" if in_atlas else ""
        r["mean_reads_per_cell_canonical"] = r["est_cells"].replace(",", "")
        rows.append(r)
    df = pd.DataFrame(rows, dtype=str)
    if drop_sample:
        df = df[df.sample_id != drop_sample]
    if dup_sample:
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    return df


def write_master(df, path):
    df.to_csv(path, sep="\t", index=False, lineterminator="\n")
    return path


def make_atlas(path, *, vary_within_sample=False, uns_colors=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    sid = np.repeat(SAMPLES, N_PER)
    sid = sid[rng.permutation(len(sid))]                       # samples interleave: cell order must be preserved
    n = len(sid)
    obs = pd.DataFrame(index=pd.Index([f"CELL{i:03d}-1" for i in range(n)]))
    obs["sample_id"] = pd.Categorical(sid)
    obs["n_genes_by_counts"] = rng.integers(200, 3000, n)
    obs["pct_counts_mt"] = rng.random(n).astype("float32")
    obs["pass_all"] = True

    def cat(col):
        vals = [ATLAS_VALUES[col][s] for s in sid]
        return pd.Categorical([v if v != "" else None for v in vals])

    for col in MIRROR_ORDER:
        if col == "curated":
            obs[col] = pd.Categorical(["Y"] * n)
        elif col in ("hpv_candidate_positive", "country"):
            obs[col] = np.full(n, np.nan)                       # float64 all-NaN mirror columns
        elif col in ("total_spots", "n_runs"):
            obs[col] = np.array([ATLAS_VALUES[col][s] for s in sid])
        else:
            obs[col] = cat(col)
        if col == "sex" and vary_within_sample:
            sex = obs["sex"].astype(object).copy()
            sex.iloc[int(np.flatnonzero(sid == "SRX1")[0])] = "Female"
            obs["sex"] = pd.Categorical(sex)
    obs["S_score"] = rng.standard_normal(n)
    obs["leiden_selected"] = pd.Categorical(rng.integers(0, 4, n).astype(str))
    obs["umap_kept"] = rng.random(n) > 0.1
    X = sp.random(n, 20, density=0.3, format="csr", dtype=np.float32, random_state=3)
    counts = X.copy()
    counts.data = np.round(counts.data * 10).astype(np.float32)
    var = pd.DataFrame({"gene_ids": [f"ENSG{i}" for i in range(20)]}, index=[f"G{i}" for i in range(20)])
    a = ad.AnnData(X=X, obs=obs, var=var, layers={"counts": counts, "counts_raw": counts.copy()})
    a.raw = a.copy()
    a.obsm["X_pca"] = rng.standard_normal((n, 5)).astype(np.float32)
    a.uns["merge_min_cells"] = 3
    a.uns["pca"] = {"variance": rng.random(5)}
    if uns_colors:
        a.uns["chemistry_colors"] = ["#111111", "#222222", "#333333"]          # 3 categories before, 2 after the annotation
        a.uns["hpv_status_colors"] = ["#444444", "#555555"]                    # Negative/Positive both stay in use
        a.uns["leiden_selected_colors"] = ["#aaaaaa"] * 4                      # a column the annotation does not touch
    a.write_h5ad(path, compression="gzip")
    return path


@pytest.fixture(scope="module")
def paths(tmp_path_factory, pao):
    d = tmp_path_factory.mktemp("annotate")
    atlas = make_atlas(d / "orig" / "atlas.h5ad")
    master = write_master(master_frame(), d / "master.tsv")
    return {"dir": d, "atlas": atlas, "master": master}


@pytest.fixture(scope="module")
def annotated(paths, pao):
    dst = paths["dir"] / "out" / "annotated.h5ad"
    plan = pao.plan_annotation(paths["atlas"], paths["master"]).summary()
    summary = pao.apply_annotation(paths["atlas"], dst, paths["master"])
    return {"dst": dst, "manifest": {**summary, "columns": plan["columns"]}, **paths}


def obs_of(path):
    with h5py.File(path, "r") as f:
        return read_elem(f["obs"])


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# the annotation itself
# --------------------------------------------------------------------------- #
def test_mirror_columns_equal_the_master_per_sample(annotated):
    new = obs_of(annotated["dst"])
    for col in ["patient_id", "hpv_status", "chemistry", "t_stage", "treatment_status"]:
        got = new[col].astype(object).where(new[col].notna(), "")
        want = new["sample_id"].astype(str).map(lambda s: master_value(col, s))
        assert list(got) == list(want), col
    assert np.array_equal(new["total_spots"].to_numpy(),
                          np.array([master_value("total_spots", s) for s in new["sample_id"].astype(str)]))


def test_cell_order_index_and_non_metadata_columns_are_untouched(annotated):
    old, new = obs_of(annotated["atlas"]), obs_of(annotated["dst"])
    assert list(new.index) == list(old.index)
    assert list(new["sample_id"].astype(str)) == list(old["sample_id"].astype(str))
    for col in ["n_genes_by_counts", "pct_counts_mt", "pass_all", "S_score", "leiden_selected", "umap_kept"]:
        pd.testing.assert_series_equal(old[col], new[col], check_exact=True)       # values AND dtype AND categories


def test_unchanged_mirror_columns_are_not_rewritten(annotated):
    # study_accession, sex, est_cells, hpv_candidate_positive, n_runs: master == obs, so the stored bytes stay
    # exactly where they were (same file offset), not merely equal in value
    with h5py.File(annotated["atlas"], "r") as a, h5py.File(annotated["dst"], "r") as b:
        for col in ["study_accession", "sex", "est_cells"]:
            ca, cb = a["obs"][col]["codes"], b["obs"][col]["codes"]
            assert ca.id.get_chunk_info(0).byte_offset == cb.id.get_chunk_info(0).byte_offset, col
        for col in ["hpv_candidate_positive", "n_runs"]:
            assert a["obs"][col].id.get_chunk_info(0).byte_offset == b["obs"][col].id.get_chunk_info(0).byte_offset, col
    assert annotated["manifest"]["columns"]["study_accession"]["action"] == "keep"
    assert annotated["manifest"]["columns"]["chemistry"]["action"] == "rewrite"


def test_dtype_conventions_are_kept(annotated):
    old, new = obs_of(annotated["atlas"]), obs_of(annotated["dst"])
    for col in ["patient_id", "hpv_status", "chemistry", "t_stage", "treatment_status"]:
        assert isinstance(new[col].dtype, pd.CategoricalDtype), col
        assert new[col].dtype.categories.dtype == object
    assert new["total_spots"].dtype == np.float64                               # numeric mirror stays float64
    assert old["country"].dtype == np.float64 and old["country"].isna().all()
    assert isinstance(new["country"].dtype, pd.CategoricalDtype)                # populated -> categorical strings
    assert set(new["country"].astype(str)) == {"Japan", "USA", "China"}
    assert new["hpv_candidate_positive"].dtype == np.float64 and new["hpv_candidate_positive"].isna().all()


def test_categories_reflect_the_new_values_only(annotated):
    new = obs_of(annotated["dst"])
    assert list(new["treatment_status"].cat.categories) == ["naive"]            # the capitalised variant is no longer used
    assert list(new["chemistry"].cat.categories) == ["SC3Pv2", "SC3Pv3"]       # SC5P-R2 is no longer used by any sample


def test_new_columns_added_with_their_dtypes_and_values(annotated):
    new = obs_of(annotated["dst"])
    master = master_frame().set_index("sample_id")
    for col in ["donor_id", "chemistry_source", "chemistry_kit", "tissue_class_canonical"]:
        assert isinstance(new[col].dtype, pd.CategoricalDtype), col
        got = new[col].astype(object).where(new[col].notna(), "")
        assert list(got) == [master.loc[s, col] for s in new["sample_id"].astype(str)], col
    assert new["library_is_gex"].dtype == bool and new["library_is_gex"].all()
    assert new["age_years"].dtype == np.float64
    want = [float(master.loc[s, "age_years"]) if master.loc[s, "age_years"] != "" else np.nan
            for s in new["sample_id"].astype(str)]
    assert np.allclose(new["age_years"].to_numpy(), want, equal_nan=True)
    assert new["mean_reads_per_cell_canonical"].dtype == np.float64


def test_the_flag_and_notes_columns_are_not_in_the_released_obs(annotated):
    """hpv_status_flag (in the master) is not added; qc_flags (in the source obs) is left out of the copy."""
    src_cols = set(obs_of(annotated["atlas"]).columns)
    assert "qc_flags" in src_cols
    new = obs_of(annotated["dst"])
    for c in LEFT_OUT:
        assert c not in new.columns, c
    assert annotated["manifest"]["dropped_columns"] == ["qc_flags"]
    assert set(annotated["manifest"]["excluded_columns"]) == set(LEFT_OUT)
    assert list(new.columns) == annotated["manifest"]["final_column_order"]


def test_new_columns_sit_after_the_last_master_predecessor(annotated):
    order = list(obs_of(annotated["dst"]).columns)
    assert order.index("donor_id") == order.index("est_cells") + 1   # the master's own order
    assert order.index("chemistry_kit") == order.index("chemistry_source") + 1
    assert order.index("S_score") == order.index("mean_reads_per_cell_canonical") + 1   # metadata block stays contiguous
    assert len(order) == len(set(order))


def test_original_atlas_is_not_modified(paths, pao, tmp_path):
    before = sha(paths["atlas"])
    pao.apply_annotation(paths["atlas"], tmp_path / "x.h5ad", paths["master"])
    assert sha(paths["atlas"]) == before


# --------------------------------------------------------------------------- #
# refusals
# --------------------------------------------------------------------------- #
def test_refuses_to_write_in_place(paths, pao):
    with pytest.raises(pao.AnnotateError, match="in place|same file"):
        pao.apply_annotation(paths["atlas"], paths["atlas"], paths["master"])


def test_refuses_to_overwrite_an_existing_destination(paths, annotated, pao):
    with pytest.raises(pao.AnnotateError, match="exists"):
        pao.apply_annotation(paths["atlas"], annotated["dst"], paths["master"])


def test_refuses_when_an_atlas_sample_is_missing_from_the_master(paths, pao, tmp_path):
    master = write_master(master_frame(drop_sample="SRX6"), tmp_path / "m.tsv")
    with pytest.raises(pao.AnnotateError, match="SRX6"):
        pao.apply_annotation(paths["atlas"], tmp_path / "o.h5ad", master)
    assert not (tmp_path / "o.h5ad").exists()


def test_refuses_a_master_with_duplicate_sample_ids(paths, pao, tmp_path):
    master = write_master(master_frame(dup_sample=True), tmp_path / "m.tsv")
    with pytest.raises(pao.AnnotateError, match="duplicate"):
        pao.apply_annotation(paths["atlas"], tmp_path / "o.h5ad", master)


def test_refuses_a_mirror_column_that_varies_within_a_sample(pao, tmp_path):
    src = make_atlas(tmp_path / "src" / "a.h5ad", vary_within_sample=True)
    master = write_master(master_frame(), tmp_path / "m.tsv")
    with pytest.raises(pao.AnnotateError, match="varies within"):
        pao.apply_annotation(src, tmp_path / "o.h5ad", master)


def test_a_failed_run_leaves_no_destination_behind(pao, tmp_path):
    src = make_atlas(tmp_path / "src" / "a.h5ad", vary_within_sample=True)
    master = write_master(master_frame(), tmp_path / "m.tsv")
    with pytest.raises(pao.AnnotateError):
        pao.apply_annotation(src, tmp_path / "o.h5ad", master)
    assert not (tmp_path / "o.h5ad").exists() and not (tmp_path / "o.h5ad.partial").exists()


def test_a_failure_while_writing_leaves_no_destination_behind(paths, pao, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(pao, "_write_column", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        pao.apply_annotation(paths["atlas"], tmp_path / "o.h5ad", paths["master"])
    assert not (tmp_path / "o.h5ad").exists() and not (tmp_path / "o.h5ad.partial").exists()


def test_a_boolean_looking_column_with_blanks_falls_back_to_categorical(paths, pao, tmp_path):
    m = master_frame()
    m.loc[m.sample_id == "SRX2", "library_is_gex"] = ""
    dst = tmp_path / "o.h5ad"
    pao.apply_annotation(paths["atlas"], dst, write_master(m, tmp_path / "m.tsv"))
    col = obs_of(dst)["library_is_gex"]
    assert isinstance(col.dtype, pd.CategoricalDtype) and col.isna().sum() == N_PER[1]


def test_a_new_column_that_is_blank_for_every_atlas_cell_is_added_as_float_nan(paths, pao, tmp_path):
    m = master_frame()
    m["tnm_prefix"] = ""                                         # a canonical column nobody filled
    dst = tmp_path / "o.h5ad"
    pao.apply_annotation(paths["atlas"], dst, write_master(m, tmp_path / "m.tsv"))
    col = obs_of(dst)["tnm_prefix"]
    assert col.dtype == np.float64 and col.isna().all()


def _atlas_with_a_constant_non_metadata_column(tmp_path):
    """An obs column the pipeline computed (constant per sample here, so the variance guard cannot catch it)."""
    src = make_atlas(tmp_path / "src" / "a.h5ad")
    with h5py.File(src, "r+") as f:
        from anndata.io import write_elem
        o = read_elem(f["obs"])
        write_elem(f["obs"], "run_batch", pd.Categorical(o["sample_id"].astype(str).map(lambda s: "batch" + s[-1])))
        f["obs"].attrs["column-order"] = list(o.columns) + ["run_batch"]
    return src


def test_a_master_column_that_collides_with_a_non_metadata_obs_column_is_refused(pao, tmp_path):
    src = _atlas_with_a_constant_non_metadata_column(tmp_path)
    m = master_frame()
    m["run_batch"] = "x"
    with pytest.raises(pao.AnnotateError, match="run_batch"):
        pao.apply_annotation(src, tmp_path / "o.h5ad", write_master(m, tmp_path / "m.tsv"))
    assert not (tmp_path / "o.h5ad").exists()


def test_the_collision_guard_can_be_overridden_explicitly(pao, tmp_path):
    src = _atlas_with_a_constant_non_metadata_column(tmp_path)
    m = master_frame()
    m["run_batch"] = "x"
    plan = pao.plan_annotation(src, write_master(m, tmp_path / "m.tsv"), allow_mirror=("run_batch",))
    assert "run_batch" in plan.summary()["mirror_columns"] and plan.summary()["columns"]["run_batch"]["action"] == "rewrite"


def test_an_expected_mirror_column_missing_from_the_master_is_refused(paths, pao, tmp_path):
    m = master_frame().drop(columns=["chemistry"])
    with pytest.raises(pao.AnnotateError, match="chemistry"):
        pao.apply_annotation(paths["atlas"], tmp_path / "o.h5ad", write_master(m, tmp_path / "m.tsv"))


# --------------------------------------------------------------------------- #
# plan
# --------------------------------------------------------------------------- #
def test_plan_counts_changed_samples_and_cells(paths, pao):
    plan = pao.plan_annotation(paths["atlas"], paths["master"])
    cols = plan.summary()["columns"]
    assert cols["chemistry"]["n_samples_changed"] == 2
    assert cols["chemistry"]["n_cells_changed"] == N_PER[0] + N_PER[3]
    assert cols["patient_id"]["n_samples_changed"] == 1 and cols["patient_id"]["n_cells_changed"] == N_PER[1]
    assert cols["total_spots"]["n_cells_changed"] == N_PER[4]
    assert cols["country"]["n_samples_changed"] == 6 and cols["country"]["action"] == "rewrite"
    assert cols["study_accession"]["n_cells_changed"] == 0 and cols["study_accession"]["action"] == "keep"
    assert cols["donor_id"]["action"] == "add"


def test_apply_returns_the_counts_and_the_column_dtypes(annotated):
    m = annotated["manifest"]
    assert m["n_cells"] == sum(N_PER) and m["n_samples"] == len(SAMPLES) and m["src_unchanged"] is True
    assert m["columns"]["chemistry"]["n_cells_changed"] == N_PER[0] + N_PER[3]
    assert m["columns"]["chemistry"]["old_dtype"] == "category" and m["columns"]["country"]["old_dtype"] == "float64"
    assert m["columns"]["country"]["new_dtype"] == "category"
    assert m["columns"]["library_is_gex"]["new_dtype"] == "bool"
    assert "donor_id" in m["new_columns"] and "chemistry" in m["mirror_columns"]


def test_a_second_run_on_the_annotated_file_changes_nothing(annotated, pao, tmp_path):
    plan = pao.plan_annotation(annotated["dst"], annotated["master"])
    s = plan.summary()
    assert all(c["n_cells_changed"] == 0 for c in s["columns"].values())
    assert all(c["action"] == "keep" for c in s["columns"].values())


# --------------------------------------------------------------------------- #
# uns
# --------------------------------------------------------------------------- #
def test_stale_color_lists_of_rewritten_columns_are_dropped_and_reported(pao, tmp_path):
    src = make_atlas(tmp_path / "src" / "a.h5ad", uns_colors=True)
    master = write_master(master_frame(), tmp_path / "m.tsv")
    dst = tmp_path / "o.h5ad"
    m = pao.apply_annotation(src, dst, master)
    with h5py.File(dst, "r") as f:
        assert "chemistry_colors" not in f["uns"]                              # chemistry gained/lost categories
        assert "leiden_selected_colors" in f["uns"]                            # untouched column: untouched colors
        assert "hpv_status_colors" in f["uns"]                                 # rewritten, but same categories: still valid
    assert m["uns_colors_removed"] == ["chemistry_colors"]
    rep = pao.verify_annotation(src, dst, master)
    assert rep["ok"], rep


# --------------------------------------------------------------------------- #
# verification
# --------------------------------------------------------------------------- #
def test_verify_passes_on_a_good_run(annotated, pao):
    rep = pao.verify_annotation(annotated["atlas"], annotated["dst"], annotated["master"], workers=2)
    assert rep["ok"], [c for c in rep["checks"] if not c["ok"]]
    names = {c["name"] for c in rep["checks"]}
    assert {"non_obs_structure", "non_obs_content_sha256", "obs_index_and_order", "obs_non_metadata_columns_identical",
            "obs_metadata_equals_master"} <= names


def test_verify_opens_with_anndata_backed_and_scanpy(annotated, pao):
    rep = pao.verify_annotation(annotated["atlas"], annotated["dst"], annotated["master"], open_check=True)
    assert rep["ok"], [c for c in rep["checks"] if not c["ok"]]
    assert {"opens_with_anndata_backed", "opens_with_scanpy"} <= {c["name"] for c in rep["checks"]}


def test_open_check_alone_opens_the_file_with_anndata_backed_and_scanpy(annotated, pao):
    rep = pao.open_check_annotation(annotated["atlas"], annotated["dst"], annotated["master"])
    assert rep["ok"], rep
    assert [c["name"] for c in rep["checks"]] == ["opens_with_anndata_backed", "opens_with_scanpy"]


def test_open_check_records_time_and_peak_memory(annotated, pao):
    rep = pao.open_check_annotation(annotated["atlas"], annotated["dst"], annotated["master"])
    assert rep["open_seconds"] >= 0 and rep["peak_rss_gib"] > 0


def test_open_check_fails_on_a_file_that_is_not_an_h5ad(annotated, pao, tmp_path):
    bad = tmp_path / "bad.h5ad"
    bad.write_bytes(b"not hdf5")
    rep = pao.open_check_annotation(annotated["atlas"], bad, annotated["master"])
    assert not rep["ok"]


def test_cli_open_check_subcommand(annotated, pao, capsys):
    rc = pao.main(["open-check", "--src", str(annotated["atlas"]), "--dst", str(annotated["dst"]), "--master",
                   str(annotated["master"])])
    assert rc == 0 and "PASS opens_with_anndata_backed" in capsys.readouterr().out


def _tamper(annotated, tmp_path, fn):
    bad = tmp_path / "bad.h5ad"
    shutil.copyfile(annotated["dst"], bad)
    with h5py.File(bad, "r+") as f:
        fn(f)
    return bad


def test_verify_detects_a_changed_matrix_value(annotated, pao, tmp_path):
    def flip(f):
        d = f["X"]["data"]
        d[0] = d[0] + 1
    bad = _tamper(annotated, tmp_path, flip)
    rep = pao.verify_annotation(annotated["atlas"], bad, annotated["master"])
    assert not rep["ok"]
    assert any(c["name"] == "non_obs_content_sha256" and not c["ok"] and "X/data" in json.dumps(c) for c in rep["checks"])


def test_verify_detects_a_changed_var_or_uns_value(annotated, pao, tmp_path):
    def flip(f):
        f["uns"]["merge_min_cells"][()] = 99
    bad = _tamper(annotated, tmp_path, flip)
    rep = pao.verify_annotation(annotated["atlas"], bad, annotated["master"])
    assert not rep["ok"]


def test_verify_detects_a_changed_non_metadata_obs_value(annotated, pao, tmp_path):
    def flip(f):
        s = f["obs"]["S_score"]
        s[0] = s[0] + 1.0
    bad = _tamper(annotated, tmp_path, flip)
    rep = pao.verify_annotation(annotated["atlas"], bad, annotated["master"])
    assert not rep["ok"]
    assert any(c["name"] == "obs_non_metadata_columns_identical" and not c["ok"] for c in rep["checks"])


def test_verify_detects_a_metadata_value_that_does_not_match_the_master(annotated, pao, tmp_path):
    def flip(f):
        g = f["obs"]["chemistry"]["codes"]
        g[0] = 1 - g[0]                                                          # a valid but wrong category
    bad = _tamper(annotated, tmp_path, flip)
    rep = pao.verify_annotation(annotated["atlas"], bad, annotated["master"])
    assert not rep["ok"]
    assert any(c["name"] == "obs_metadata_equals_master" and not c["ok"] for c in rep["checks"])


def test_verify_detects_a_reordered_cell_index(annotated, pao, tmp_path):
    def flip(f):
        idx = f["obs"]["_index"]
        a = idx[:].copy()
        a[[0, 1]] = a[[1, 0]]
        idx[:] = a
    bad = _tamper(annotated, tmp_path, flip)
    rep = pao.verify_annotation(annotated["atlas"], bad, annotated["master"])
    assert not rep["ok"]


def test_verify_detects_an_unannotated_copy(paths, pao, tmp_path):
    copy = tmp_path / "copy.h5ad"
    shutil.copyfile(paths["atlas"], copy)
    rep = pao.verify_annotation(paths["atlas"], copy, paths["master"])
    assert not rep["ok"]                                                        # metadata still has the old values


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_run_applies_and_verifies(paths, pao, tmp_path, capsys):
    dst = tmp_path / "cli.h5ad"
    rc = pao.main(["run", "--src", str(paths["atlas"]), "--dst", str(dst), "--master", str(paths["master"]),
                   "--workers", "2"])
    assert rc == 0 and dst.exists()
    assert "PASS non_obs_content_sha256" in capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cli.h5ad"]               # no report or manifest file is written


def test_cli_plan_writes_nothing(paths, pao, tmp_path, capsys):
    rc = pao.main(["plan", "--src", str(paths["atlas"]), "--master", str(paths["master"])])
    assert rc == 0
    assert "rewrite" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []
