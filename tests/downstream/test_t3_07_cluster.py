import importlib.util
import inspect
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

MOD = Path(__file__).resolve().parents[2] / "bin" / "07_cluster.py"
SRC = Path(__file__).resolve().parents[2] / "bin"
sys.path.insert(0, str(SRC))


def _load():
    spec = importlib.util.spec_from_file_location("m07", MOD)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _toy(n=2000, ngenes=200):
    rng = np.random.default_rng(0)
    a = ad.AnnData(np.zeros((n, ngenes), dtype=np.float32))
    a.layers["counts"] = a.X.copy()
    a.raw = a
    a.obsm["X_integrated"] = rng.standard_normal((n, 50)).astype(np.float32)
    a.obs_names = [f"cell{i}" for i in range(n)]
    return a


def _tiny_adata(n=300, d=10, seed=0):
    rng = np.random.RandomState(seed)
    a = ad.AnnData(rng.rand(n, 5).astype("float32"))
    a.obsm["X_integrated"] = rng.randn(n, d).astype("float32")
    return a


def test_build_clustering_view_is_lightweight_and_index_aligned():
    m = _load()
    assert hasattr(m, "build_clustering_view"), "build_clustering_view helper missing"
    a = _toy()
    view = m.build_clustering_view(a, rep="X_integrated")
    # carries ONLY the embedding, no heavy payload
    assert view.n_vars == 0
    assert "counts" not in view.layers
    assert view.raw is None
    assert "X_integrated" in view.obsm
    assert view.obsm["X_integrated"].shape == (a.n_obs, 50)
    # must NOT be a copy of the embedding's parent object (no X carried)
    assert view.X is None or view.n_vars == 0
    # index preserved for exact label transfer
    assert list(view.obs_names) == list(a.obs_names)


def test_leiden_uses_igraph_flavor_and_every_cell_labeled():
    m = _load()
    a = _toy()
    out = m.run_leiden_multi_resolution(a, [1.0], n_neighbors=15)
    key = "leiden_1_0"
    assert key in out.obs.columns
    # every cell receives a cluster (no subsampling of clustering)
    assert out.obs[key].notna().all()
    assert len(out.obs[key]) == a.n_obs
    # heavy graph must NOT be serialized onto the returned full adata
    assert "connectivities" not in out.obsp
    assert "distances" not in out.obsp


def test_leiden_uses_igraph_flavor_not_default_leidenalg():
    """At 1.86M cells the default leidenalg flavor OOMs / is orders of
    magnitude slower. run_leiden_multi_resolution MUST call sc.tl.leiden with
    flavor='igraph' plus its required companions n_iterations and
    directed=False (per the scanpy 1.12 warning)."""
    cluster07 = _load()
    src = inspect.getsource(cluster07.run_leiden_multi_resolution)
    assert 'flavor="igraph"' in src or "flavor='igraph'" in src, (
        "leiden defaults to leidenalg -> OOM at 1.86M cells"
    )
    assert "n_iterations" in src, "igraph flavor requires n_iterations"
    assert "directed=False" in src, "igraph flavor requires directed=False"


def test_every_cell_gets_a_cluster_label_no_subsample():
    """Clustering covers ALL cells (08_annotate / 09_consensus consume a
    per-cell leiden_selected for the full cohort)."""
    cluster07 = _load()
    a = _tiny_adata()
    out = cluster07.run_leiden_multi_resolution(a, [0.5], n_neighbors=15)
    key = "leiden_0_5"
    assert key in out.obs.columns
    assert out.obs[key].notna().all()
    assert out.obs[key].shape[0] == a.n_obs


def test_no_full_object_copy_or_densify_in_07():
    """Guard against anti-pattern (1): no adata.copy() / toarray densify added
    to the clustering driver at cohort scale."""
    cluster07 = _load()
    src = inspect.getsource(cluster07.run_leiden_multi_resolution)
    assert ".copy()" not in src
    assert "toarray" not in src and "todense" not in src


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
