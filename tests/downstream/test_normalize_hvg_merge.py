"""merging per-sample h5ads must NOT silently drop HPV var annotation.

`ad.concat(..., merge="same")` drops any var column whose value differs across
samples. Per-strain HPV var annotation (hpv_type / strain / gene_id) is the
load-bearing identity for per-strain grouping; it must survive the
merge deterministically. join="outer" keeps all genes.

Run: .venv/bin/python -m pytest tests/downstream/test_normalize_hvg_merge.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
ad = pytest.importorskip("anndata")

REPO = Path(__file__).resolve().parents[2]
_MOD = REPO / "bin" / "04_normalize_hvg.py"
_spec = importlib.util.spec_from_file_location("normalize_hvg", _MOD)
# the module inserts its own dir on sys.path for sibling imports (config, etc.)
sys.path.insert(0, str(_MOD.parent))
norm = importlib.util.module_from_spec(_spec)
sys.modules["normalize_hvg"] = norm
_spec.loader.exec_module(norm)


_OBS_COUNTER = [0]


def _adata(var_index, hpv_type_map, extra_col_value):
    """Build a tiny AnnData (1 cell) with a var frame carrying HPV annotation.

    var_index: list of gene names.
    hpv_type_map: {gene: hpv_type or ''} -> goes to var['hpv_type'].
    extra_col_value: scalar placed in a non-HPV var column that DIFFERS across
                     samples (this is what merge="same" would drop).
    """
    n = len(var_index)
    X = np.ones((1, n), dtype="float32")
    var = pd.DataFrame(index=pd.Index(var_index, name=None))
    var["hpv_type"] = [hpv_type_map.get(g, "") for g in var_index]
    var["gene_id"] = list(var_index)
    var["sample_specific_qc"] = extra_col_value  # differs across samples
    _OBS_COUNTER[0] += 1
    obs = pd.DataFrame(index=[f"cell{_OBS_COUNTER[0]}"])
    return ad.AnnData(X=X, obs=obs, var=var)


def test_hpv_var_annotation_survives_merge():
    """HPV per-strain var columns must survive even when other var columns
    differ across the merged objects."""
    a = _adata(
        ["GAPDH", "HPV16_E6", "HPV18_E6"],
        {"HPV16_E6": "HPV16", "HPV18_E6": "HPV18"},
        extra_col_value="A",
    )
    b = _adata(
        ["GAPDH", "HPV16_E6", "HPV18_E6"],
        {"HPV16_E6": "HPV16", "HPV18_E6": "HPV18"},
        extra_col_value="B",  # different -> merge="same" would drop the column
    )
    merged = norm.merge_var_preserving_hpv([a, b])

    # all genes kept (join=outer)
    assert set(merged.var_names) == {"GAPDH", "HPV16_E6", "HPV18_E6"}
    # HPV var annotation present and strain-correct
    assert "hpv_type" in merged.var.columns
    assert merged.var.loc["HPV16_E6", "hpv_type"] == "HPV16"
    assert merged.var.loc["HPV18_E6", "hpv_type"] == "HPV18"
    assert merged.var.loc["GAPDH", "hpv_type"] in ("", None) or pd.isna(
        merged.var.loc["GAPDH", "hpv_type"]
    )


def test_merge_preserves_all_genes_outer_join():
    """outer join semantics preserved: genes unique to one sample survive."""
    a = _adata(["GAPDH", "HPV16_E6"], {"HPV16_E6": "HPV16"}, extra_col_value="A")
    b = _adata(["GAPDH", "HPV18_E6"], {"HPV18_E6": "HPV18"}, extra_col_value="B")
    merged = norm.merge_var_preserving_hpv([a, b])
    assert set(merged.var_names) == {"GAPDH", "HPV16_E6", "HPV18_E6"}
    assert merged.var.loc["HPV16_E6", "hpv_type"] == "HPV16"
    assert merged.var.loc["HPV18_E6", "hpv_type"] == "HPV18"


def test_inconsistent_hpv_annotation_raises():
    """If the same HPV gene_id carries conflicting hpv_type across samples,
    that is a real data-integrity error and must not be silently merged."""
    a = _adata(["HPV16_E6"], {"HPV16_E6": "HPV16"}, extra_col_value="A")
    b = _adata(["HPV16_E6"], {"HPV16_E6": "HPV18"}, extra_col_value="B")  # wrong
    with pytest.raises(ValueError):
        norm.merge_var_preserving_hpv([a, b])
