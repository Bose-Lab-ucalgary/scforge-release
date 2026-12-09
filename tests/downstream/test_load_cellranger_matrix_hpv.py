"""HPV genes must keep strain-qualified var_names after matrix load.

All 8 HPV strains share gene_names (E6, E7, ...). Loading by gene_symbols +
var_names_make_unique() would mangle them to E6/E6-1/... by row order, losing
reliable strain identity in the scanpy object that downstream/oncogene analysis
interrogates. The loader must relabel HPV features to their unique gene_id.

Run: .venv/bin/python -m pytest tests/downstream/test_load_cellranger_matrix_hpv.py
"""
from __future__ import annotations

import gzip
import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("scanpy")
pytest.importorskip("scipy")

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("ds_utils", REPO / "scforge" / "utils.py")
utils = importlib.util.module_from_spec(_spec)
sys.modules["ds_utils"] = utils
_spec.loader.exec_module(utils)


def _make_10x(root: Path, features, n_cells: int = 2):
    """Write a minimal filtered_feature_bc_matrix; features = [(gene_id, gene_name)]."""
    m = root / "filtered_feature_bc_matrix"
    m.mkdir(parents=True)
    with gzip.open(m / "features.tsv.gz", "wt") as fh:
        for gid, gn in features:
            fh.write(f"{gid}\t{gn}\tGene Expression\n")
    with gzip.open(m / "barcodes.tsv.gz", "wt") as fh:
        for i in range(n_cells):
            fh.write(f"CELL{i}-1\n")
    ng = len(features)
    entries = [(g + 1, c + 1, (g + 1) * (c + 1)) for g in range(ng) for c in range(n_cells)]
    with gzip.open(m / "matrix.mtx.gz", "wt") as fh:
        fh.write("%%MatrixMarket matrix coordinate integer general\n")
        fh.write(f"{ng} {n_cells} {len(entries)}\n")
        for r, c, v in entries:
            fh.write(f"{r} {c} {v}\n")


def test_hpv_var_names_are_strain_qualified(tmp_path):
    _make_10x(tmp_path, [("ENSG001", "GAPDH"), ("HPV16_E6", "E6"), ("HPV18_E6", "E6")])
    adata = utils.load_cellranger_matrix(tmp_path)
    vn = set(adata.var_names)
    # HPV genes reliably labeled by strain-qualified id, NOT mangled E6/E6-1
    assert "HPV16_E6" in vn
    assert "HPV18_E6" in vn
    assert "E6-1" not in vn
    # human gene keeps its symbol
    assert "GAPDH" in vn
    # everything unique
    assert adata.var_names.is_unique


def test_human_only_matrix_unaffected(tmp_path):
    _make_10x(tmp_path, [("ENSG001", "GAPDH"), ("ENSG002", "ACTB")])
    adata = utils.load_cellranger_matrix(tmp_path)
    assert set(adata.var_names) == {"GAPDH", "ACTB"}


def test_human_symbol_starting_HPV_is_not_relabelled(tmp_path):
    """A human gene whose gene_id literally starts with 'HPV' but is NOT the
    reference strain convention (^HPV\\d+_) must keep its SYMBOL, not be
    overwritten by its gene_id. Anchors HPV detection on the reference id
    convention rather than a bare 'HPV' prefix.

    Constructed so gene_id != gene_name: a bare-prefix detector would clobber
    the readable symbol with the opaque id; the anchored detector must not.
    """
    _make_10x(tmp_path, [("HPVSYMBOLID", "HPVHumanSymbol"), ("HPV16_E6", "E6")])
    adata = utils.load_cellranger_matrix(tmp_path)
    vn = set(adata.var_names)
    # real reference HPV feature still strain-qualified
    assert "HPV16_E6" in vn
    # the human-like gene keeps its readable symbol; NOT clobbered to its id
    assert "HPVHumanSymbol" in vn
    assert "HPVSYMBOLID" not in vn


def test_strain_distinction_preserved_after_hardening(tmp_path):
    """HPV16_E6 and HPV18_E6 stay distinct under the anchored detector."""
    _make_10x(tmp_path, [("HPV16_E6", "E6"), ("HPV18_E6", "E6")])
    adata = utils.load_cellranger_matrix(tmp_path)
    vn = set(adata.var_names)
    assert "HPV16_E6" in vn
    assert "HPV18_E6" in vn
    assert "E6-1" not in vn
