"""h5ad -> Seurat-importable staging bundle (bin/export_seurat.py).

The final atlas (consensus.h5ad) is exported for R/Seurat users as a single
curated ``final_atlas.rds``. The object is huge (1.59M cells x 38.7k genes,
**3.59 billion nonzeros**), which exceeds R's ``dgCMatrix`` 32-bit pointer limit
(~2.15B) -- a conventional in-memory Seurat object cannot represent it. The atlas
therefore ships as a **BPCells-backed Seurat v5** object: ``readRDS`` returns a
working Seurat object whose counts/data are memory-mapped from a companion
``final_atlas_bpcells/`` directory.

Because BPCells streams matrices directly from the source ``.h5ad`` (int64-safe),
stage 1 (this module) does NOT export the giant matrices. It writes only the
lightweight parts an R user needs assembled cleanly:

  - ``metadata.csv.gz``  -- obs, categoricals decoded (painful to parse in R)
  - ``barcodes.tsv.gz``  -- cell order
  - ``features.tsv.gz``  -- symbol / gene_id / feature_type (10x-style)
  - ``reductions.h5``    -- each obsm ``X_*`` as a dense cells x dims dataset
  - ``manifest.json``    -- dims, source h5ad path, counts/data source mapping,
                            reductions, dropped (redundant) layers

Stage 2 (``build_seurat_rds.R`` under ``containers/seurat.sif``) reads the source
h5ad matrices via BPCells and this bundle, then assembles + ``saveRDS``.

Run: .venv/bin/python -m pytest tests/downstream/test_export_seurat.py
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sp = pytest.importorskip("scipy.sparse")
h5py = pytest.importorskip("h5py")
ad = pytest.importorskip("anndata")

REPO = Path(__file__).resolve().parents[2]
DS = REPO / "bin"


def _load_module():
    if str(DS) not in sys.path:
        sys.path.insert(0, str(DS))
    spec = importlib.util.spec_from_file_location("export_seurat", DS / "export_seurat.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def tiny_atlas(tmp_path):
    """A miniature finalized-atlas h5ad mirroring consensus.h5ad structure."""
    n_obs, n_var = 6, 4
    rng = np.random.default_rng(0)
    counts = np.array(
        [[5, 0, 2, 0],
         [0, 3, 0, 1],
         [7, 0, 0, 4],
         [0, 0, 6, 0],
         [1, 2, 0, 3],
         [0, 0, 0, 9]],
        dtype=np.float32,
    )
    lib = counts.sum(1, keepdims=True)
    lib[lib == 0] = 1
    X = np.log1p(counts / lib * 1e4).astype(np.float32)

    var = pd.DataFrame(
        {
            "gene_ids": [f"ENSG{i:011d}" for i in range(n_var)],
            "feature_types": ["Gene Expression"] * n_var,
            "highly_variable": [True, False, True, False],
        },
        index=[f"GENE{i}" for i in range(n_var)],
    )
    obs = pd.DataFrame(
        {
            "consensus_label": pd.Categorical(
                ["Tcell", "Bcell", "Tcell", "Epithelial", "Bcell", "Epithelial"]
            ),
            "n_genes_by_counts": [2, 2, 2, 1, 3, 1],
            "hpv_status": ["neg", "neg", "pos", "pos", "neg", "pos"],
        },
        index=[f"CELL_{i}" for i in range(n_obs)],
    )

    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=obs,
        var=var,
        layers={
            "counts": sp.csr_matrix(counts),
            "counts_raw": sp.csr_matrix(counts),          # redundant -> dropped
            "decontaminated": sp.csr_matrix(counts),      # redundant -> dropped
        },
    )
    adata.obsm["X_pca"] = rng.standard_normal((n_obs, 3)).astype(np.float32)
    adata.obsm["X_umap"] = rng.standard_normal((n_obs, 2)).astype(np.float32)
    # a `.raw` slot (as the real atlas has) -- the exporter must NOT eagerly load
    # it (memory) yet must still produce a correct bundle.
    adata.raw = adata

    p = tmp_path / "atlas.h5ad"
    adata.write_h5ad(p)
    return p, counts, X


def test_bundle_files_written(tiny_atlas, tmp_path):
    """The bundle contains exactly the lightweight stage-1 artifacts."""
    mod = _load_module()
    p, _, _ = tiny_atlas
    out = tmp_path / "bundle"
    mod.export_seurat_bundle(p, out)

    for name in ("metadata.csv.gz", "barcodes.tsv.gz", "features.tsv.gz",
                 "reductions.h5", "manifest.json"):
        assert (out / name).exists(), f"missing {name}"


def test_no_giant_matrices_in_bundle(tiny_atlas, tmp_path):
    """Stage 1 must NOT materialize the count/data matrices -- BPCells reads
    them from the source h5ad. Guards against silently exporting 84 GB."""
    mod = _load_module()
    p, _, _ = tiny_atlas
    out = tmp_path / "bundle"
    mod.export_seurat_bundle(p, out)
    assert not (out / "atlas_matrices.h5").exists()
    assert not (out / "counts.mtx").exists()
    assert not (out / "counts.h5").exists()


def test_features_barcodes_metadata(tiny_atlas, tmp_path):
    """features carry symbol+id+type in var order; barcodes = obs order; metadata = obs."""
    mod = _load_module()
    p, _, _ = tiny_atlas
    out = tmp_path / "bundle"
    mod.export_seurat_bundle(p, out)

    with gzip.open(out / "features.tsv.gz", "rt") as f:
        feat = [line.rstrip("\n").split("\t") for line in f]
    assert [r[0] for r in feat] == ["GENE0", "GENE1", "GENE2", "GENE3"]
    assert [r[1] for r in feat] == [f"ENSG{i:011d}" for i in range(4)]

    with gzip.open(out / "barcodes.tsv.gz", "rt") as f:
        barcodes = [line.strip() for line in f if line.strip()]
    assert barcodes == [f"CELL_{i}" for i in range(6)]

    meta = pd.read_csv(out / "metadata.csv.gz", index_col=0)
    assert list(meta.index) == barcodes
    assert list(meta["consensus_label"]) == ["Tcell", "Bcell", "Tcell", "Epithelial", "Bcell", "Epithelial"]


def test_reductions_exported_cells_by_dims(tiny_atlas, tmp_path):
    """Each obsm X_* reduction is written cells x dims into reductions.h5, obs order."""
    mod = _load_module()
    p, _, _ = tiny_atlas
    out = tmp_path / "bundle"
    mod.export_seurat_bundle(p, out)

    with h5py.File(out / "reductions.h5", "r") as h5:
        assert "pca" in h5 and "umap" in h5
        assert h5["pca"].shape == (6, 3)
        assert h5["umap"].shape == (6, 2)


def test_manifest_records_source_and_mapping(tiny_atlas, tmp_path):
    """manifest.json captures dims, source h5ad, slot->source mapping, reductions, drops."""
    mod = _load_module()
    p, _, _ = tiny_atlas
    out = tmp_path / "bundle"
    mod.export_seurat_bundle(p, out)

    man = json.loads((out / "manifest.json").read_text())
    assert man["n_cells"] == 6
    assert man["n_genes"] == 4
    # BPCells reads these groups from the source h5ad in stage 2
    assert man["source_h5ad"] == str(p.resolve())
    assert man["assay"]["counts"] == "layers/counts"   # -> Seurat counts slot
    assert man["assay"]["data"] == "X"                 # -> Seurat data slot
    assert set(man["reductions"]) == {"pca", "umap"}
    assert "counts_raw" in man["dropped_layers"]
    assert "decontaminated" in man["dropped_layers"]


def test_reduction_name_collision_raises(tmp_path):
    """Two obsm keys mapping to the same Seurat reduction name must error loudly,
    not silently corrupt reductions.h5 mid-write."""
    mod = _load_module()
    counts = sp.csr_matrix(np.array([[1, 0], [0, 2], [3, 0]], dtype=np.float32))
    a = ad.AnnData(
        X=counts.copy(),
        obs=pd.DataFrame(index=[f"C{i}" for i in range(3)]),
        var=pd.DataFrame(index=["g0", "g1"]),
        layers={"counts": counts.copy()},
    )
    a.obsm["X_scVI"] = np.zeros((3, 2), dtype=np.float32)
    a.obsm["X_scvi"] = np.ones((3, 2), dtype=np.float32)   # collides -> "scvi"
    p = tmp_path / "a.h5ad"
    a.write_h5ad(p)
    with pytest.raises(ValueError, match="collision"):
        mod.export_seurat_bundle(p, tmp_path / "bundle")
