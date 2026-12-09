"""A matrix with no HPV features at all must not break the downstream steps.

A new study may be HPV-negative, or may have been counted against a plain human reference: the
matrix then has no `HPV<digits>_<gene>` feature, and the viral UMI count of every cell is zero.
Every step that treats HPV features specially (QC load, ambient correction, per-sample merge)
must go through unchanged. Mixed cohorts (one sample with HPV features, one without) must merge.

Step 01 writes no per-cell HPV UMI column to `obs`; the
viral UMI count of a cell is the sum over the `HPV<digits>_<gene>` features. The test
therefore computes that sum, and also checks that any `hpv*` obs column a step might add is
zero, whatever its name.
"""

from __future__ import annotations

import gzip
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
ad = pytest.importorskip("anndata")
pytest.importorskip("scanpy")
pytest.importorskip("scipy")

REPO = Path(__file__).resolve().parents[2]
BIN = REPO / "bin"
N_CELLS = 200
N_GENES = 400


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, BIN / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_10x(root: Path, features: list[tuple[str, str]], n_cells: int = N_CELLS, seed: int = 0) -> Path:
    """Write `<root>/outs/filtered_feature_bc_matrix` (features = [(gene_id, gene_name)])."""
    rng = np.random.RandomState(seed)
    m = root / "outs" / "filtered_feature_bc_matrix"
    m.mkdir(parents=True)
    with gzip.open(m / "features.tsv.gz", "wt") as fh:
        for gid, gname in features:
            fh.write(f"{gid}\t{gname}\tGene Expression\n")
    with gzip.open(m / "barcodes.tsv.gz", "wt") as fh:
        for i in range(n_cells):
            fh.write(f"AAAC{i:05d}-1\n")
    counts = rng.poisson(2.0, size=(len(features), n_cells))
    rows, cols = np.nonzero(counts)
    with gzip.open(m / "matrix.mtx.gz", "wt") as fh:
        fh.write("%%MatrixMarket matrix coordinate integer general\n")
        fh.write(f"{len(features)} {n_cells} {len(rows)}\n")
        for r, c in zip(rows, cols):
            fh.write(f"{r + 1} {c + 1} {counts[r, c]}\n")
    return root


def _human_features() -> list[tuple[str, str]]:
    # 13 mitochondrial genes make the mito% metric defined; the rest are anonymous human genes.
    feats = [(f"ENSG{i:05d}", f"GENE{i}") for i in range(N_GENES - 13)]
    feats += [(f"ENSGMT{i:02d}", f"MT-G{i}") for i in range(13)]
    return feats


@pytest.fixture()
def no_hpv_sample(tmp_path):
    feats = _human_features()
    assert not any(gid.startswith("HPV") for gid, _ in feats)
    return _write_10x(tmp_path / "S_NOHPV", feats)


_HPV_ID = re.compile(r"^HPV\d+_")   # the hybrid reference's viral feature ids: HPV<digits>_<gene>


def _hpv_mask(var_names) -> np.ndarray:
    return np.array([bool(_HPV_ID.match(str(n))) for n in var_names], dtype=bool)


def _hpv_umis(adata) -> np.ndarray:
    """Viral UMIs per cell: the sum over the HPV<digits>_ features."""
    mask = _hpv_mask(adata.var_names)
    X = adata.X[:, np.where(mask)[0]]
    return np.asarray(X.sum(axis=1)).ravel() if mask.any() else np.zeros(adata.n_obs)


def test_qc_functions_on_a_matrix_without_hpv_features(no_hpv_sample):
    from scforge.utils import load_cellranger_matrix

    qc = _load("load_and_qc", "01_load_and_qc.py")

    adata = load_cellranger_matrix(no_hpv_sample / "outs", use_filtered=True)
    adata.obs["sample_id"] = "S_NOHPV"
    assert adata.n_obs == N_CELLS
    assert not _hpv_mask(adata.var_names).any()

    adata = qc.compute_qc_metrics(adata)
    flags, _thresholds = qc.adaptive_qc_filter(adata, sample_key="sample_id")
    assert len(flags) == N_CELLS

    # zero viral UMIs everywhere; any hpv* obs column a step adds must be zero too
    assert (_hpv_umis(adata) == 0).all()
    for col in [c for c in adata.obs.columns if "hpv" in c.lower()]:
        assert (pd.to_numeric(adata.obs[col], errors="coerce").fillna(0) == 0).all(), col


def test_step_01_runs_on_a_matrix_without_hpv_features(no_hpv_sample, tmp_path):
    """The real CLI of step 01 (as the workflow calls it) writes its h5ad without an exception."""
    out = tmp_path / "S_NOHPV_qc.h5ad"
    env = dict(os.environ, PYTHONPATH=f"{REPO}{os.pathsep}{os.environ.get('PYTHONPATH', '')}", MPLBACKEND="Agg")
    proc = subprocess.run(
        [sys.executable, str(BIN / "01_load_and_qc.py"), "--sample-id", "S_NOHPV",
         "--cellranger-dir", str(no_hpv_sample / "outs"), "--output", str(out),
         "--min-genes", "10", "--min-counts", "10", "--results-dir", str(tmp_path)],
        capture_output=True, text=True, env=env, cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert out.exists()
    res = ad.read_h5ad(out)
    assert res.n_obs > 0
    for col in [c for c in res.obs.columns if "hpv" in c.lower()]:
        assert (pd.to_numeric(res.obs[col], errors="coerce").fillna(0) == 0).all(), col
    assert not res.var_names.str.match(r"^HPV\d+_").any()


def test_ambient_none_on_a_matrix_without_hpv_features():
    amb = _load("ambient_rna", "02_ambient_rna.py")
    names = [f"GENE{i}" for i in range(10)] + ["HPVLIKE_HUMAN_SYMBOL"]  # no `HPV<digits>_` id: not viral
    assert not _hpv_mask(names).any()
    adata = ad.AnnData(X=np.ones((5, len(names)), dtype="float32"), var=pd.DataFrame(index=names))
    out = amb.run_ambient_correction(adata, adata_raw=adata.copy(), sample_id="S", method="none")
    assert out.uns["ambient_correction"]["applied"] is False


def test_merge_of_samples_with_and_without_hpv_features():
    norm = _load("normalize_hvg", "04_normalize_hvg.py")

    import scipy.sparse as sp

    def one(names, cell):
        var = pd.DataFrame({"gene_id": names}, index=names)
        X = sp.csr_matrix(np.ones((1, len(names)), dtype="float32"))   # the pipeline's matrices are sparse
        return ad.AnnData(X=X, obs=pd.DataFrame(index=[cell]), var=var)

    with_hpv = one(["GAPDH", "HPV16_E6", "HPV16_E7"], "c1")
    without = one(["GAPDH", "ACTB"], "c2")
    merged = norm.merge_var_preserving_hpv([with_hpv, without])
    assert merged.n_obs == 2
    assert {"HPV16_E6", "HPV16_E7", "GAPDH", "ACTB"} <= set(merged.var_names)
    # the cell of the HPV-free sample has no viral UMIs (outer join fills 0)
    assert _hpv_umis(merged[["c2"]])[0] == 0

    # an all-HPV-free cohort merges too
    only_human = norm.merge_var_preserving_hpv([one(["GAPDH"], "c3"), one(["GAPDH", "ACTB"], "c4")])
    assert only_human.n_obs == 2 and not only_human.var_names.str.match(r"^HPV\d+_").any()
