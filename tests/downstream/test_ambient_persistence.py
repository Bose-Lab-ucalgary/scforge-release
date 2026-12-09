"""ambient-RNA provenance + non-destructive persistence (bin/02_ambient_rna.py).

  provenance. When no correction runs, layers["decontaminated"] is an uncorrected
    copy of the raw counts, and adata.uns["ambient_correction"] =
    {"method", "applied", "reason"} records whether correction actually happened,
    so any consumer (03/05, 10_compile_report) can tell. The raw counts stay intact.

  tag-don't-destroy + persist before AND after. Before any count modification, 02
    writes a "before" checkpoint h5ad next to the output
    (<output_stem>.pre_ambient.h5ad) with the contamination estimate tagged in
    .obs (decontX_contamination) and the raw counts UNCHANGED.

Run: .venv/bin/python -m pytest tests/downstream/test_ambient_persistence.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
ad = pytest.importorskip("anndata")
sparse = pytest.importorskip("scipy.sparse")
csr_matrix = sparse.csr_matrix

REPO = Path(__file__).resolve().parents[2]
DS = REPO / "bin"
sys.path.insert(0, str(DS))


def _load_module(name: str, filename: str):
    path = DS / filename
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _mk_adata(seed: int = 0, n: int = 8, g: int = 6) -> "ad.AnnData":
    rng = np.random.RandomState(seed)
    X = csr_matrix((rng.poisson(2, (n, g)) + 1).astype("float32"))
    var = pd.DataFrame(index=pd.Index([f"GENE{i}" for i in range(g)]))
    obs = pd.DataFrame(index=[f"c{i}" for i in range(n)])
    obs["sample_id"] = "S1"
    return ad.AnnData(X=X, obs=obs, var=var)


# ---------------------------------------------------------------------------
# before-checkpoint written with contamination tag + unmodified raw counts
# ---------------------------------------------------------------------------

def test_pre_ambient_checkpoint_written_with_tag(tmp_path, monkeypatch):
    """write_pre_ambient_checkpoint writes <stem>.pre_ambient.h5ad with the
    decontX_contamination tag in .obs and the raw counts unchanged."""
    amb = _load_module("ambient_rna", "02_ambient_rna.py")

    adata = _mk_adata()
    adata.obs["decontX_contamination"] = np.linspace(0, 0.5, adata.n_obs)
    raw_before = adata.X.toarray().copy()

    output = tmp_path / "S1_ambient.h5ad"
    ckpt = amb.write_pre_ambient_checkpoint(adata, output)

    expected = tmp_path / "S1_ambient.pre_ambient.h5ad"
    assert Path(ckpt) == expected
    assert expected.exists()

    back = ad.read_h5ad(expected)
    assert "decontX_contamination" in back.obs.columns
    np.testing.assert_array_equal(back.X.toarray(), raw_before)


def test_checkpoint_does_not_mutate_input(tmp_path):
    """Writing the checkpoint must not overwrite raw counts in place."""
    amb = _load_module("ambient_rna", "02_ambient_rna.py")
    adata = _mk_adata()
    adata.obs["decontX_contamination"] = 0.0
    raw_before = adata.X.toarray().copy()
    amb.write_pre_ambient_checkpoint(adata, tmp_path / "S1_ambient.h5ad")
    np.testing.assert_array_equal(adata.X.toarray(), raw_before)
