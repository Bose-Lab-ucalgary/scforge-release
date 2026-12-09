"""log-scale MAD QC + non-destructive persistence.

  01_load_and_qc.py — adaptive QC MAD outlier bounds for the right-skewed
    metrics (total_counts, n_genes_by_counts) are computed on the LOG1P
    scale (transform -> median/MAD -> bounds -> expm1 back-transform for
    reporting), not on the raw linear scale. Linear MAD over-clips the high-RNA
    tail (tumor/plasma cells); log MAD keeps legitimate high-count cells while
    still flagging the low tail. Mito % stays linear. Hard floors are fixed.

  01_load_and_qc.py — before filtering, a "before" checkpoint h5ad is
    persisted with per-cell QC flags + removal_reason tagged in .obs and NOTHING
    removed (the full pre-filter AnnData). Even the 0-cell-drop path writes
    this pre-QC tagged object so the drop is auditable.

  03_doublet_detection.py — before removing doublets, a tagged
    checkpoint (<output_stem>.pre_doublet_filter.h5ad) is persisted with is_doublet (bool)
    + per-method scores on ALL cells, raw counts intact, nothing removed.

Run: .venv/bin/python -m pytest tests/downstream/test_qc_doublet_persistence.py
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


# ---------------------------------------------------------------------------
# MAD thresholds computed on the log1p scale for skewed count metrics
# ---------------------------------------------------------------------------

def _mk_skewed_qc_adata() -> "ad.AnnData":
    """Build an AnnData with a right-skewed total_counts/n_genes distribution
    plus one legitimate high-count cell. Linear MAD would clip the high cell;
    log MAD should keep it.
    """
    rng = np.random.RandomState(0)
    # Log-normal counts: most cells modest, long right tail.
    base = rng.lognormal(mean=np.log(2000), sigma=0.5, size=400).astype(float)
    # One legitimate high-count cell (tumor/plasma) ~ a few MADs above on the
    # LINEAR scale but well within bounds on the LOG scale.
    high = base.max() * 3.0
    total_counts = np.append(base, high)
    n = total_counts.size
    # n_genes correlates with counts but compressed.
    n_genes = (total_counts ** 0.6).astype(float)

    g = 5
    X = csr_matrix(np.ones((n, g), dtype="float32"))
    obs = pd.DataFrame(index=[f"c{i}" for i in range(n)])
    obs["sample_id"] = pd.Categorical(["S1"] * n)
    obs["total_counts"] = total_counts
    obs["n_genes_by_counts"] = n_genes
    obs["pct_counts_mt"] = rng.uniform(1, 5, size=n)
    obs["pct_counts_ribo"] = rng.uniform(5, 15, size=n)
    obs["pct_counts_hb"] = rng.uniform(0, 1, size=n)
    var = pd.DataFrame(index=[f"GENE{i}" for i in range(g)])
    a = ad.AnnData(X=X, obs=obs, var=var)
    return a, n - 1  # index of the high-count cell


def test_high_count_cell_retained_under_log_mad():
    """The legitimate high-count cell passes the counts MAD gate when bounds
    are computed on the log scale; a linear-MAD bound would (wrongly) drop it.
    """
    qc = _load_module("load_and_qc", "01_load_and_qc.py")
    adata, hi_idx = _mk_skewed_qc_adata()

    flags, thresholds = qc.adaptive_qc_filter(
        adata,
        sample_key="sample_id",
        nmads=5,
        min_genes=0,
        min_counts=0,
        max_mito=100.0,
    )

    # The high-count cell survives the counts-MAD gate under log scaling.
    assert bool(flags["pass_counts_mad"].iloc[hi_idx]) is True

    # And linear MAD would have dropped it.
    counts = adata.obs["total_counts"]
    lin_upper = counts.median() + 5 * (
        np.median(np.abs(counts - counts.median())) * 1.4826
    )
    assert counts.iloc[hi_idx] > lin_upper


def test_counts_thresholds_reported_on_linear_scale():
    """Thresholds dataframe reports back-transformed (linear-scale) bounds so
    figures/CSVs stay interpretable -- counts_upper must be a count, not a log.
    """
    qc = _load_module("load_and_qc", "01_load_and_qc.py")
    adata, _ = _mk_skewed_qc_adata()
    _, thresholds = qc.adaptive_qc_filter(
        adata, sample_key="sample_id", nmads=5,
        min_genes=0, min_counts=0, max_mito=100.0,
    )
    cu = thresholds.loc["S1", "counts_upper"]
    # A back-transformed count upper bound is far above 100; a raw log1p bound
    # would be ~ single digits.
    assert cu > 100


# ---------------------------------------------------------------------------
# step 01: pre-QC checkpoint written with flags + ALL cells, none removed
# ---------------------------------------------------------------------------

def test_pre_qc_checkpoint_written_with_flags(tmp_path):
    qc = _load_module("load_and_qc", "01_load_and_qc.py")
    adata, _ = _mk_skewed_qc_adata()
    # Tag flags as main() does before persisting.
    flags, _ = qc.adaptive_qc_filter(
        adata, sample_key="sample_id", nmads=5,
        min_genes=0, min_counts=0, max_mito=100.0,
    )
    for col in flags.columns:
        adata.obs[col] = flags[col].values

    output = tmp_path / "S1_qc.h5ad"
    ckpt = qc.write_pre_qc_checkpoint(adata, output)

    expected = tmp_path / "S1_qc.pre_qc.h5ad"
    assert Path(ckpt) == expected
    assert expected.exists()

    back = ad.read_h5ad(expected)
    # ALL cells present (nothing removed).
    assert back.n_obs == adata.n_obs
    # Flags + removal reason tagged in .obs.
    assert "pass_all" in back.obs.columns
    assert "removal_reason" in back.obs.columns


def test_pre_qc_checkpoint_does_not_mutate_input(tmp_path):
    qc = _load_module("load_and_qc", "01_load_and_qc.py")
    adata, _ = _mk_skewed_qc_adata()
    raw_before = adata.X.toarray().copy()
    n_before = adata.n_obs
    qc.write_pre_qc_checkpoint(adata, tmp_path / "S1_qc.h5ad")
    assert adata.n_obs == n_before
    np.testing.assert_array_equal(adata.X.toarray(), raw_before)


# ---------------------------------------------------------------------------
# step 03: pre-doublet checkpoint: is_doublet + scores on ALL cells, raw intact
# ---------------------------------------------------------------------------

def _mk_doublet_adata(n: int = 12, g: int = 6) -> "ad.AnnData":
    rng = np.random.RandomState(1)
    X = csr_matrix((rng.poisson(3, (n, g)) + 1).astype("float32"))
    obs = pd.DataFrame(index=[f"c{i}" for i in range(n)])
    obs["sample_id"] = pd.Categorical(["S1"] * n)
    obs["scrublet_score"] = rng.uniform(0, 1, size=n)
    obs["scrublet_call"] = obs["scrublet_score"] > 0.7
    obs["solo_score"] = rng.uniform(0, 1, size=n)
    obs["solo_call"] = obs["solo_score"] > 0.5
    obs["consensus_doublet"] = obs["scrublet_call"] & obs["solo_call"]
    var = pd.DataFrame(index=[f"GENE{i}" for i in range(g)])
    return ad.AnnData(X=X, obs=obs, var=var)


def test_pre_doublet_checkpoint_written_with_tags(tmp_path):
    dd = _load_module("doublet_detection", "03_doublet_detection.py")
    adata = _mk_doublet_adata()
    raw_before = adata.X.toarray().copy()

    output = tmp_path / "S1_doublets.h5ad"
    ckpt = dd.write_pre_doublet_checkpoint(adata, output)

    expected = tmp_path / "S1_doublets.pre_doublet_filter.h5ad"
    assert Path(ckpt) == expected
    assert expected.exists()

    back = ad.read_h5ad(expected)
    # ALL cells retained.
    assert back.n_obs == adata.n_obs
    # is_doublet bool + per-method scores tagged.
    assert "is_doublet" in back.obs.columns
    assert back.obs["is_doublet"].dtype == bool
    assert "scrublet_score" in back.obs.columns
    assert "solo_score" in back.obs.columns
    # is_doublet mirrors the consensus call on all cells.
    np.testing.assert_array_equal(
        back.obs["is_doublet"].values,
        adata.obs["consensus_doublet"].astype(bool).values,
    )
    # Raw counts intact.
    np.testing.assert_array_equal(back.X.toarray(), raw_before)


def test_pre_doublet_checkpoint_does_not_mutate_input(tmp_path):
    dd = _load_module("doublet_detection", "03_doublet_detection.py")
    adata = _mk_doublet_adata()
    raw_before = adata.X.toarray().copy()
    n_before = adata.n_obs
    dd.write_pre_doublet_checkpoint(adata, tmp_path / "S1_doublets.h5ad")
    assert adata.n_obs == n_before
    np.testing.assert_array_equal(adata.X.toarray(), raw_before)
