"""Downstream robustness of the per-sample, merge and consensus steps.

  * A sample with 0 cells after QC does not abort the cohort.
    (a) 01_load_and_qc: when post-QC n_obs == 0, log loudly and DO NOT write
        the output h5ad (clean exit 0, no file).
    (b) 02_ambient_rna: fig_contamination_fraction_per_sample is a no-op (does not
        raise IndexError) on a 0-obs AnnData.

  * The merged h5ad is writable. merge_var_preserving_hpv (04_normalize_hvg.py)
    re-attaches HPV var columns as object dtype with only the HPV-gene rows
    filled; it fills the NaN holes per re-attached column by the present values'
    actual python types (str -> "", numeric -> real numeric dtype), so h5py can
    serialize every column. test_normalize_merged_write_succeeds covers it.

  * CONSENSUS label columns that arrive as pandas Categorical are filled without error.

Run: .venv/bin/python -m pytest tests/downstream/test_downstream_robustness.py
"""
from __future__ import annotations

import importlib.util
import subprocess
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


# ---------------------------------------------------------------------------
# merge -> normalize -> write must round-trip (dtype-preserving NaN fill on
# the var columns that merge_var_preserving_hpv re-attaches).
# ---------------------------------------------------------------------------

def test_normalize_merged_write_succeeds(tmp_path):
    """End-to-end: per-sample AnnData with differing gene sets -> merge ->
    normalize (sets .raw) -> write must succeed without TypeError."""
    norm = _load_module("normalize_hvg", "04_normalize_hvg.py")
    import scanpy as sc

    def mk(genes, sid):
        n = len(genes)
        X = csr_matrix((np.random.RandomState(0).poisson(1, (6, n)) + 1).astype("float32"))
        var = pd.DataFrame(index=pd.Index(genes))
        var["gene_id"] = list(genes)
        var["hpv_type"] = ["HPV16" if g.startswith("HPV") else "" for g in genes]
        obs = pd.DataFrame(index=[f"{sid}_c{i}" for i in range(6)])
        obs["sample_id"] = sid
        a = ad.AnnData(X=X, obs=obs, var=var)
        sc.pp.calculate_qc_metrics(a, percent_top=None, log1p=False, inplace=True)
        return a

    a = mk(["GAPDH", "ACTB", "HPV16_E6"], "S1")
    b = mk(["GAPDH", "ACTB", "CD3D"], "S2")
    merged = norm.merge_var_preserving_hpv([a, b])
    merged = norm.normalize(merged)  # sets .raw with the object var cols
    out = tmp_path / "merged_normalized.h5ad"
    norm.save_h5ad(merged, out, None)
    assert out.exists()
    back = ad.read_h5ad(out)
    assert set(back.var_names) == {"GAPDH", "ACTB", "HPV16_E6", "CD3D"}


# ---------------------------------------------------------------------------
# 02 figure guards on 0-obs AnnData
# ---------------------------------------------------------------------------

def test_contamination_fig_noop_on_zero_obs(tmp_path):
    """fig_contamination_fraction_per_sample must not raise on a 0-cell AnnData."""
    amb = _load_module("ambient_rna", "02_ambient_rna.py")
    var = pd.DataFrame(index=pd.Index(["GAPDH", "ACTB"]))
    obs = pd.DataFrame(
        {"decontX_contamination": pd.Series(dtype=float),
         "sample_id": pd.Series(dtype=object)}
    )
    adata = ad.AnnData(X=csr_matrix((0, 2), dtype="float32"), obs=obs, var=var)
    assert adata.n_obs == 0
    # must simply return without raising (no figure to draw)
    amb.fig_contamination_fraction_per_sample(adata, tmp_path)


# ---------------------------------------------------------------------------
# 01 drops a 0-cell-post-QC sample (no h5ad, clean exit)
# ---------------------------------------------------------------------------

def _write_min_cellranger(dirpath: Path, genes, counts):
    """Write a minimal 10x mtx dir (filtered_feature_bc_matrix) under dirpath/outs."""
    import gzip
    mtx_dir = dirpath / "outs" / "filtered_feature_bc_matrix"
    mtx_dir.mkdir(parents=True, exist_ok=True)
    n_genes = len(genes)
    n_cells = counts.shape[0]
    # features.tsv.gz: gene_id, gene_name, type
    with gzip.open(mtx_dir / "features.tsv.gz", "wt") as fh:
        for g in genes:
            fh.write(f"{g}\t{g}\tGene Expression\n")
    with gzip.open(mtx_dir / "barcodes.tsv.gz", "wt") as fh:
        for i in range(n_cells):
            fh.write(f"CELL{i:04d}-1\n")
    # MatrixMarket: rows=genes, cols=cells, 1-based
    entries = []
    for ci in range(n_cells):
        for gi in range(n_genes):
            v = int(counts[ci, gi])
            if v:
                entries.append((gi + 1, ci + 1, v))
    with gzip.open(mtx_dir / "matrix.mtx.gz", "wt") as fh:
        fh.write("%%MatrixMarket matrix coordinate integer general\n%\n")
        fh.write(f"{n_genes} {n_cells} {len(entries)}\n")
        for r, c, v in entries:
            fh.write(f"{r} {c} {v}\n")


def test_01_zero_cells_post_qc_writes_no_h5ad(tmp_path):
    """Sample where every cell fails QC -> 01 exits 0 and writes NO output h5ad."""
    genes = [f"GENE{i}" for i in range(50)] + ["MT-CO1", "MT-ND1"]
    rng = np.random.RandomState(0)
    # 30 junk cells: tiny counts (few genes, low UMIs) -> all fail min_genes/min_counts
    n_cells = 30
    counts = np.zeros((n_cells, len(genes)), dtype=int)
    for ci in range(n_cells):
        # only 1-3 genes detected, 1-2 counts each -> well below min_genes=200
        for gi in rng.choice(len(genes), size=2, replace=False):
            counts[ci, gi] = 1
    cr_dir = tmp_path / "SAMPLEX"
    _write_min_cellranger(cr_dir, genes, counts)

    out_h5ad = tmp_path / "SAMPLEX_qc.h5ad"
    results_dir = tmp_path / "res"
    script = DS / "01_load_and_qc.py"
    proc = subprocess.run(
        [sys.executable, str(script),
         "--sample-id", "SAMPLEX",
         "--cellranger-dir", str(cr_dir),
         "--output", str(out_h5ad),
         "--results-dir", str(results_dir)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, f"expected clean exit, got {proc.returncode}\n{proc.stderr}"
    assert not out_h5ad.exists(), "0-cell sample must NOT write an output h5ad"


# ---------------------------------------------------------------------------
# CONSENSUS: label columns arrive as pandas Categorical (e.g. from CellTypist);
# a plain .fillna("Unknown") raises "Cannot setitem on a Categorical with a new
# category". fill_missing_labels is categorical-safe.
# ---------------------------------------------------------------------------

def test_fill_missing_labels_categorical_with_nan():
    """A categorical label column with NaN must fill to 'Unknown' without raising."""
    cons = _load_module("consensus", "09_consensus.py")
    s = pd.Series(
        pd.Categorical(["T cell", "B cell", None, "T cell"])
    )  # NaN present, "Unknown" not a category
    out = cons.fill_missing_labels(s)
    assert list(out) == ["T cell", "B cell", "Unknown", "T cell"]
    # plain object/string columns must still work
    s2 = pd.Series(["T cell", None, "NK"], dtype=object)
    assert list(cons.fill_missing_labels(s2)) == ["T cell", "Unknown", "NK"]


# ---------------------------------------------------------------------------
# The merge NaN-fill makes EVERY re-attached object column h5ad-writable,
# including all-NaN and mixed str+numeric columns.
# ---------------------------------------------------------------------------

import h5py  # noqa: E402  (only needed for these write tests; importorskip above)


def _writes_clean(s: pd.Series) -> bool:
    """True iff a 2-gene var with column `s` round-trips through write_h5ad."""
    norm = _load_module("normalize_hvg", "04_normalize_hvg.py")
    col = norm._serializable_var_column(s)
    var = pd.DataFrame({"c": col})
    var.index = pd.Index([f"g{i}" for i in range(len(col))])
    adata = ad.AnnData(
        X=csr_matrix(np.ones((1, len(col)), dtype="float32")),
        obs=pd.DataFrame(index=["cell0"]),
        var=var,
    )
    import tempfile, os
    fd, path = tempfile.mkstemp(suffix=".h5ad"); os.close(fd)
    try:
        adata.write_h5ad(path)  # must not raise
        return True
    finally:
        os.unlink(path)


def test_serializable_var_column_string_with_nan():
    norm = _load_module("normalize_hvg", "04_normalize_hvg.py")
    out = norm._serializable_var_column(pd.Series(["HPV16", np.nan, "HPV18"], dtype=object))
    assert list(out) == ["HPV16", "", "HPV18"]
    assert _writes_clean(pd.Series(["HPV16", np.nan, "HPV18"], dtype=object))


def test_serializable_var_column_numeric_in_object():
    norm = _load_module("normalize_hvg", "04_normalize_hvg.py")
    out = norm._serializable_var_column(pd.Series([3, 2, np.nan, 1], dtype=object))
    assert pd.api.types.is_numeric_dtype(out)


def test_serializable_var_column_all_nan():
    """All-NaN object column (reachable via NaN==NaN dedup) must still write."""
    assert _writes_clean(pd.Series([np.nan, np.nan], dtype=object))


def test_serializable_var_column_mixed_str_numeric():
    """Mixed str+numeric object column must still write (uniform string)."""
    assert _writes_clean(pd.Series(["HPV16", 5, np.nan], dtype=object))


def test_serializable_var_column_numeric_looking_string_not_coerced():
    """A genuine string column of numeric-looking values stays string."""
    norm = _load_module("normalize_hvg", "04_normalize_hvg.py")
    out = norm._serializable_var_column(pd.Series(["123", "45"], dtype=object))
    assert list(out) == ["123", "45"]
    assert not pd.api.types.is_numeric_dtype(out)


# ---------------------------------------------------------------------------
# Compartment-restriction gate: the immune-only model check normalises the .pkl
# suffix, so built-in CellTypist runs restrict immune fine-labels to immune cells.
# ---------------------------------------------------------------------------

def test_is_immune_only_model_normalises_pkl_suffix():
    ann = _load_module("annotate", "08_annotate.py")
    # built-in immune models (CELLTYPIST_MODELS carries the .pkl suffix)
    assert ann.is_immune_only_model("Immune_All_Low.pkl") is True
    assert ann.is_immune_only_model("Immune_All_Low") is True   # stored key (no suffix)
    assert ann.is_immune_only_model("Immune_All_High.pkl") is True
    # whole-object custom model must NOT be restricted
    assert ann.is_immune_only_model("HNSCC") is False
