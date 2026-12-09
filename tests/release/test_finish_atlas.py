"""release/finish_atlas: the coarsened clustering, the keep mask, the FAISS UMAP, the marker table and the write into the atlas."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
ad = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")
sp = pytest.importorskip("scipy.sparse")

REPO = Path(__file__).resolve().parents[2]
FIN = REPO / "release" / "finish_atlas"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"fin_{name}", FIN / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _blobs(n_per=80, centers=(0, 6, 12, 40, 80), dim=5, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(c, 0.5, size=(n_per, dim)) for c in centers]).astype("float32")
    lab = np.repeat([str(i) for i in range(len(centers))], n_per)
    return X, lab


# ------------------------------------------------------------------------------------------------ recluster
def test_survivors_at_or_below_the_target_are_kept_as_they_are():
    rc = _load("recluster")
    X, lab = _blobs()
    keep = np.ones(len(lab), bool)
    labels, info = rc.merge_clusters(X, lab, keep, target_k=15, min_kept=10)
    assert not info["did_merge"] and info["n_base_clusters_used"] == 5
    assert sorted(set(labels)) == ["0", "1", "2", "3", "4"]
    # one-to-one with the base clusters
    assert len(set(zip(lab.tolist(), labels.tolist()))) == 5


def test_more_survivors_than_the_target_are_ward_merged_and_the_close_ones_join():
    rc = _load("recluster")
    X, lab = _blobs()
    keep = np.ones(len(lab), bool)
    labels, info = rc.merge_clusters(X, lab, keep, target_k=3, min_kept=10)
    assert info["did_merge"]
    assert len(set(labels)) == 3
    by_base = {b: set(labels[lab == b]) for b in set(lab)}
    assert by_base["0"] == by_base["1"] == by_base["2"] and by_base["3"] != by_base["0"] and by_base["4"] != by_base["3"]


def test_dropped_cells_are_na_noise_clusters_go_to_the_nearest_cluster_and_ids_are_by_size():
    rc = _load("recluster")
    X, lab = _blobs(centers=(0, 30))
    lab = lab.copy()
    lab[:5] = "noise"                                    # five cells of cluster 0 in a cluster below min_kept
    keep = np.ones(len(lab), bool)
    keep[-10:] = False
    labels, info = rc.merge_clusters(X, lab, keep, target_k=15, min_kept=20)
    assert info["n_stray_reassigned"] == 5 and set(labels[-10:]) == {"NA"}
    assert set(labels[:5]) == set(labels[5:80])           # the noise cells joined the cluster they sit in
    sizes = {c: int((labels == c).sum()) for c in set(labels) if c != "NA"}
    assert sizes["0"] >= sizes["1"]                       # 0 is the largest


def test_no_cluster_passing_the_floor_is_an_error():
    rc = _load("recluster")
    X, lab = _blobs()
    with pytest.raises(SystemExit):
        rc.merge_clusters(X, lab, np.ones(len(lab), bool), target_k=15, min_kept=10_000)


# ------------------------------------------------------------------------------------------------ h5ad writers
def _atlas(path, n=400, seed=1):
    rng = np.random.default_rng(seed)
    X, lab = _blobs(n_per=n // 5, dim=6, seed=seed)
    counts = sp.csr_matrix(rng.poisson(1.5, size=(len(lab), 30)).astype("float32"))
    a = ad.AnnData(X=counts)
    a.var_names = [f"G{i}" for i in range(30)]
    a.obs_names = [f"c{i}" for i in range(len(lab))]
    a.obs["sample_id"] = pd.Categorical(np.where(np.arange(len(lab)) % 2, "S1", "S2"))
    a.obs["study_accession"] = "st"
    a.obs["leiden_selected"] = pd.Categorical(lab)
    msm = np.ones(len(lab))
    nma = np.ones(len(lab), dtype=int)
    msm[:20] = 0
    nma[:12] = 0                                           # 12 cells with neither marker signal nor agreement
    a.obs["marker_score_max"] = msm
    a.obs["n_methods_agree"] = nma
    a.obsm["X_harmony"] = X
    a.obsm["X_scVI"] = X[:, :4].copy()
    for k in ("X_umap", "X_umap_harmony", "X_umap_scVI"):
        a.obsm[k] = np.full((len(lab), 2), np.nan, dtype="float32")
    a.write_h5ad(path)
    return a


def _x_hash(path):
    h = hashlib.sha256()
    with h5py.File(path, "r") as f:
        for k in ("data", "indices", "indptr"):
            h.update(f["X"][k][:].tobytes())
    return h.hexdigest()


def test_writers_touch_only_the_named_obs_columns_and_obsm_keys(tmp_path):
    from scforge import h5ad_write as hw, validation_io as vio

    path = tmp_path / "a.h5ad"
    a = _atlas(path)
    before = _x_hash(path)
    hw.append_obs_categorical(path, "cluster_relabeled", np.array(["a", "b"] * (a.n_obs // 2)))
    hw.append_obs_bool(path, "umap_kept", np.arange(a.n_obs) % 3 == 0)
    assert hw.set_obsm(path, "X_umap", np.ones((a.n_obs, 2), "float32")) == "in place"
    assert hw.set_obsm(path, "X_new", np.ones((a.n_obs, 3), "float32")) == "created"
    assert hw.set_obsm(path, "X_umap", np.ones((a.n_obs, 3), "float32")) == "replaced"
    with pytest.raises(ValueError):
        hw.append_obs_bool(path, "bad", np.ones(3, bool))
    assert _x_hash(path) == before
    b = ad.read_h5ad(path)
    assert b.obs["cluster_relabeled"].astype(str).tolist()[:2] == ["a", "b"]
    assert b.obs["umap_kept"].dtype == bool and b.obs["umap_kept"].sum() == len(range(0, a.n_obs, 3))
    assert list(b.obs.columns[-2:]) == ["cluster_relabeled", "umap_kept"]
    hw.append_obs_bool(path, "umap_kept", np.ones(a.n_obs, bool))             # idempotent: replaced, still last
    assert list(ad.read_h5ad(path).obs.columns).count("umap_kept") == 1


# ------------------------------------------------------------------------------------------------ the whole step
@pytest.mark.skipif(importlib.util.find_spec("faiss") is None or importlib.util.find_spec("umap") is None,
                    reason="faiss-cpu and umap-learn needed")
@pytest.mark.parametrize("embedding,primary", [("X_harmony", "X_umap_harmony"), ("X_scVI", "X_umap_scVI")])
def test_run_finish_atlas_end_to_end_on_a_small_atlas(tmp_path, embedding, primary):
    run = tmp_path / "run"
    run.mkdir()
    atlas = run / "final_atlas.h5ad"
    a = _atlas(atlas, n=1000)
    x_before = _x_hash(atlas)
    # statistics the workflow wrote, to be kept as *.downstream
    (run / "07_cluster" / "stats").mkdir(parents=True)
    (run / "07_cluster" / "stats" / "selected_resolution.json").write_text('{"workflow": true}')
    (run / "08_annotate" / "marker_score" / "stats").mkdir(parents=True)
    env = {**os.environ, "PYTHON": sys.executable}
    done = subprocess.run(["bash", str(FIN / "run_finish_atlas.sh"), "--target-k", "3", "--embedding", embedding, str(run)], capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]

    w = run / "finish_atlas"
    keep = np.load(w / "keep_mask.npy")
    assert int((~keep).sum()) == 12
    b = ad.read_h5ad(atlas)
    assert _x_hash(atlas) == x_before
    assert b.obs["umap_kept"].tolist() == keep.tolist()
    cl = b.obs["cluster_relabeled"].astype(str).to_numpy()
    assert set(cl[~keep]) == {"NA"} and len(set(cl[keep])) == 3
    for key in ("X_umap", "X_umap_harmony", "X_umap_scVI"):
        u = b.obsm[key]
        assert u.shape == (a.n_obs, 2) and np.isfinite(u[keep]).all() and np.isnan(u[~keep]).all()
    assert np.array_equal(b.obsm["X_umap"], b.obsm[primary], equal_nan=True)        # X_umap is the UMAP of the chosen embedding
    # statistics installed, the workflow's file kept
    sel = json.loads((run / "07_cluster" / "stats" / "selected_resolution.json").read_text())
    assert sel["selected_resolution"] == "merged" and sel["n_clusters_selected"] == 3
    assert sel["selection_branch"] == ("data_driven_ward_merge" if sel["ward_merge_applied"] else "no_merge_kept_substantial_clusters")
    assert json.loads((run / "07_cluster" / "stats" / "selected_resolution.json.downstream").read_text()) == {"workflow": True}
    de = pd.read_csv(run / "08_annotate" / "marker_score" / "stats" / "annotation_de_markers_per_cluster.csv")
    assert list(de.columns) == ["names", "scores", "logfoldchanges", "pvals", "pvals_adj", "pct_nz_group", "pct_nz_reference", "cluster"]
    assert set(de["cluster"].astype(str)) == set(cl[keep])
    assert json.loads((w / "de_markers.params.json").read_text())["method"] == "t-test"
    params = json.loads((w / "finish_params.json").read_text())
    assert params["umap"]["umap_random_state"] is None and params["umap"]["bit_reproducible"] is False
    assert params["umap"]["n_neighbors"] == 50 and params["recluster"]["target_k"] == 3
    assert json.loads((w / "umap_harmony.params.json").read_text())["k"] == 50


def test_write_atlas_refuses_outputs_of_another_atlas(tmp_path):
    atlas = tmp_path / "a.h5ad"
    _atlas(atlas, n=100)
    w = tmp_path / "w"
    w.mkdir()
    np.save(w / "cluster_relabeled.npy", np.array(["0"] * 7))
    np.save(w / "keep_mask.npy", np.ones(7, bool))
    done = subprocess.run([sys.executable, str(FIN / "write_atlas.py"), "--atlas", str(atlas), str(w), "--no-umap"],
                          capture_output=True, text=True)
    assert done.returncode != 0 and "differ in length" in (done.stderr + done.stdout)
    assert "cluster_relabeled" not in ad.read_h5ad(atlas).obs.columns


def test_the_primary_umap_follows_the_chosen_embedding():
    wa = _load("write_atlas")
    assert wa.umap_plan()["X_umap"] == "umap_harmony.npy" and wa.umap_plan("scVI")["X_umap"] == "umap_scVI.npy"
    assert wa.umap_plan("scVI")["X_umap_harmony"] == "umap_harmony.npy"
    with pytest.raises(ValueError):
        wa.umap_plan("pca")
