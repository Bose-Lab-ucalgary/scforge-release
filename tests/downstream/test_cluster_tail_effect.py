"""Stage 07 cluster tail — EFFECT-level tests.

Three properties of stage 07:

(1) Boundary flag: when the selected resolution equals the grid maximum
    (boundary hit), the stage emits a LOG.warning AND sets
    grid_boundary_hit=True in the selection metadata. The selection RULE itself is
    not affected. When chosen < max(grid) the flag is False.

(2) Palette/color indexing in the figure functions is POSITION-based
    (enumerate sorted unique categories -> color), not int(cluster_label) %
    len(PALETTE). igraph Leiden labels are strings, and a non-integer-castable
    label such as 'A' must not raise ValueError.

(3) Selection-silhouette subsample size is COHORT-AWARE and SEED-STABLE:
    the per-resolution mean silhouette that GATES resolution selection does not
    flip the chosen resolution across RANDOM_SEED values, and the selection
    metadata records how many cells were used / whether it was subsampled.

Effect assertions (outcomes, never "ran/exists"):
  - boundary-hit flag emitted iff selected == max(grid);
  - palette maps non-integer-castable labels without ValueError, distinct labels
    -> distinct colors;
  - selected resolution is identical across two RANDOM_SEED values (seed-stable),
    metadata carries the silhouette cell count + subsample flag.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
ad = pytest.importorskip("anndata")
mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")

_DS = Path(__file__).resolve().parents[2] / "bin"
sys.path.insert(0, str(_DS))


def _load():
    spec = importlib.util.spec_from_file_location("cluster_tail", _DS / "07_cluster.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cluster_tail"] = mod
    spec.loader.exec_module(mod)
    return mod


cl = _load()


# ---------------------------------------------------------------------------
# (1) boundary-hit flag (metadata only)
# ---------------------------------------------------------------------------

def test_grid_boundary_hit_flag_in_selection_metadata():
    """build_selection_metadata must set grid_boundary_hit True iff chosen == max(grid),
    WITHOUT changing the selection rule (chosen value is unchanged)."""
    assert hasattr(cl, "build_selection_metadata"), \
        "stage 07 must expose build_selection_metadata() returning the selection dict"

    resolutions = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0]

    # Case A: selected == grid max -> boundary hit True
    meta_hit = cl.build_selection_metadata(chosen=2.0, resolutions=resolutions, adata=None)
    assert meta_hit["grid_boundary_hit"] is True, \
        "selected==max(grid) must set grid_boundary_hit=True"

    # Case B: selected < grid max -> boundary hit False
    meta_no = cl.build_selection_metadata(chosen=1.0, resolutions=resolutions, adata=None)
    assert meta_no["grid_boundary_hit"] is False, \
        "selected<max(grid) must set grid_boundary_hit=False"


def test_grid_boundary_hit_logs_warning(caplog):
    """A boundary hit must LOG.warning (operator signal the grid may be too coarse-topped)."""
    import logging
    resolutions = [0.3, 0.5, 1.0, 2.0]
    with caplog.at_level(logging.WARNING, logger="07_cluster"):
        cl.build_selection_metadata(chosen=2.0, resolutions=resolutions, adata=None)
    msgs = " ".join(r.getMessage().lower() for r in caplog.records)
    assert "boundary" in msgs or "grid" in msgs, \
        "boundary hit must emit a LOG.warning mentioning the grid boundary"


def test_grid_boundary_hit_does_not_change_selection_rule():
    """The selection rule is untouched: select_resolution_from_metrics still returns
    max(passing). The boundary flag is metadata only."""
    metrics = {
        0.3: {"silhouette": 0.30, "n_clusters": 3, "min_cluster_fraction": 0.10},
        1.0: {"silhouette": 0.20, "n_clusters": 6, "min_cluster_fraction": 0.05},
        2.0: {"silhouette": 0.10, "n_clusters": 12, "min_cluster_fraction": 0.02},
    }
    chosen = cl.select_resolution_from_metrics(metrics)
    assert chosen == 2.0, "selection rule must remain 'finest passing' (unchanged)"
    meta = cl.build_selection_metadata(chosen=chosen, resolutions=[0.3, 1.0, 2.0], adata=None)
    assert meta["grid_boundary_hit"] is True


# ---------------------------------------------------------------------------
# (2) palette is POSITION-based (no int-cast on labels)
# ---------------------------------------------------------------------------

def _palette_for(labels):
    """Helper resolving the stage's position-based palette builder."""
    assert hasattr(cl, "build_cluster_palette"), \
        "stage 07 must expose build_cluster_palette(labels) -> {label: color}"
    return cl.build_cluster_palette(labels)


def test_palette_handles_non_integer_labels_without_valueerror():
    """Non-integer-castable string labels must map without raising ValueError."""
    pal = _palette_for(["A", "B", "C"])
    assert set(pal.keys()) == {"A", "B", "C"}
    # distinct categories -> distinct colors (within palette length)
    assert len({tuple(np.atleast_1d(v).tolist()) if not isinstance(v, str) else v
                for v in pal.values()}) == 3, \
        "three distinct labels must map to three distinct colors"


def test_palette_position_based_not_value_based():
    """Non-contiguous integer-like labels still get DENSE colors (position-based).
    Value-based int(c)%len would skip palette slots; position-based does not."""
    pal = _palette_for(["0", "7", "13"])
    colors = list(pal.values())
    assert len(set(colors)) == 3, "non-contiguous labels must still get 3 distinct colors"
    # position-based: the 3 colors equal the first 3 palette entries (in sorted order)
    expected = [cl.EXTENDED_PALETTE[i] for i in range(3)]
    assert colors == expected, \
        "position-based palette must assign the first N palette entries by sorted order"


def test_fig_umap_runs_on_non_integer_labels(tmp_path):
    """fig_umap_multi_resolution must complete on non-integer leiden labels."""
    n = 60
    a = ad.AnnData(X=np.zeros((n, 2), dtype="float32"))
    a.obs_names = [f"c{i}" for i in range(n)]
    a.obsm["X_umap"] = np.random.RandomState(0).normal(size=(n, 2)).astype("float32")
    a.obs["leiden_1_0"] = pd.Categorical(np.resize(["A", "B", "C"], n))
    figs = tmp_path / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    # must NOT raise ValueError on int('A')
    cl.fig_umap_multi_resolution(a, [1.0], tmp_path)
    assert (figs / "cluster_umap_multi_resolution.png").exists() or \
           (figs / "cluster_umap_multi_resolution.pdf").exists(), \
        "figure should have been written"


def test_fig_composition_runs_on_non_integer_labels(tmp_path):
    n = 60
    a = ad.AnnData(X=np.zeros((n, 2), dtype="float32"))
    a.obs_names = [f"c{i}" for i in range(n)]
    a.obs["sample_id"] = np.resize(["s1", "s2"], n)
    a.obs["leiden_1_0"] = pd.Categorical(np.resize(["A", "B", "C"], n))
    figs = tmp_path / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    cl.fig_composition_per_sample(a, 1.0, tmp_path)  # must not raise int('A')


def test_fig_qc_violin_runs_on_non_integer_labels(tmp_path):
    n = 90
    rng = np.random.RandomState(0)
    a = ad.AnnData(X=np.zeros((n, 2), dtype="float32"))
    a.obs_names = [f"c{i}" for i in range(n)]
    a.obs["leiden_1_0"] = pd.Categorical(np.resize(["A", "B", "C"], n))
    a.obs["n_genes_by_counts"] = rng.poisson(500, n).astype(float)
    a.obs["total_counts"] = rng.poisson(2000, n).astype(float)
    figs = tmp_path / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    cl.fig_cluster_qc_violin(a, 1.0, tmp_path)  # must not raise int('A')


# ---------------------------------------------------------------------------
# (3) selection silhouette is cohort-aware + seed-stable
# ---------------------------------------------------------------------------

def _planted(n_per=900, K=4, d=20, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 25, size=(K, d))
    X = np.vstack([centers[k] + rng.normal(0, 1.0, size=(n_per, d)) for k in range(K)]).astype("float32")
    truth = np.repeat(np.arange(K), n_per)
    a = ad.AnnData(X=np.zeros((K * n_per, 3), dtype="float32"))
    a.obs_names = [f"c{i}" for i in range(K * n_per)]
    a.obsm["X_integrated"] = X
    # planted labels as the leiden columns at a couple resolutions
    for res in (0.5, 1.0, 2.0):
        key = f"leiden_{res:.1f}".replace(".", "_")
        a.obs[key] = pd.Categorical(truth.astype(str))
    return a, truth


def test_selection_silhouette_is_seed_stable():
    """The resolution chosen by select_resolution does not flip across RANDOM_SEED
    when the silhouette is subsampled: the cohort-aware stratified sample keeps
    the SELECTED resolution identical across seeds."""
    a, _ = _planted()
    resolutions = [0.5, 1.0, 2.0]
    # force subsampling with a small cap so the cohort-aware path is exercised
    sel = []
    for seed in (1, 7, 99):
        sil = cl.compute_silhouette_per_resolution(a, resolutions, max_cells=300, seed=seed)
        sel.append(cl.select_resolution(a, resolutions, sil))
    assert len(set(sel)) == 1, \
        f"selected resolution must be seed-stable under subsampling, got {sel}"


def test_selection_silhouette_metadata_records_subsample():
    """selection metadata must record how many cells fed the silhouette and whether
    it was subsampled — a downstream consumer must be able to tell the gating
    metric was a sample, not the full cohort."""
    a, _ = _planted()
    resolutions = [0.5, 1.0, 2.0]
    sil = cl.compute_silhouette_per_resolution(a, resolutions, max_cells=300, seed=1)
    meta = cl.build_selection_metadata(
        chosen=cl.select_resolution(a, resolutions, sil),
        resolutions=resolutions,
        adata=a,
        sil_scores=sil,
    )
    assert "silhouette_n_cells_used" in meta, "metadata must record silhouette_n_cells_used"
    assert "silhouette_is_subsampled" in meta, "metadata must record silhouette_is_subsampled"
    assert meta["silhouette_is_subsampled"] is True, \
        "n_obs (3600) > max_cells (300) -> must report subsampled=True"
    assert 0 < meta["silhouette_n_cells_used"] <= a.n_obs


def test_silhouette_subsample_is_stratified_covers_all_clusters():
    """Cohort-aware stratification: every cluster (incl. small ones) must be
    represented in the silhouette sample so its mean is not a degenerate draw."""
    a, _ = _planted()
    resolutions = [1.0]
    sil = cl.compute_silhouette_per_resolution(a, resolutions, max_cells=200, seed=3)
    s = sil[1.0]
    key = "leiden_1_0"
    labels_in_sample = set(a.obs.loc[s.index, key].astype(str))
    all_labels = set(a.obs[key].astype(str))
    assert labels_in_sample == all_labels, \
        f"stratified subsample must cover all clusters; missing {all_labels - labels_in_sample}"
