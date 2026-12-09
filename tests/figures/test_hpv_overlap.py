"""figures/extract_hpv_overlap.py: viral UMIs by compartment from the per-cell tables, on a toy atlas worked out by hand."""
from __future__ import annotations

import importlib

import pandas as pd
import pytest


@pytest.fixture(scope="module")
def M():
    return importlib.import_module("figures.extract_hpv_overlap")


def test_per_cell_umis_sums_genes_and_samples_apart(M, tmp_path):
    (tmp_path / "S1_hpv_quant.csv").write_text("sample_id,cell_barcode,hpv_type,gene_name,umi_count\n"
                                              "S1,AAA,HPV16,E6,2\nS1,AAA,HPV16,E7,1\nS1,CCC,HPV16,E6,4\n")
    (tmp_path / "S2_hpv_quant.csv").write_text("sample_id,cell_barcode,hpv_type,gene_name,umi_count\nS2,AAA,HPV16,E6,5\n")
    (tmp_path / "S3_hpv_quant.csv").write_text("sample_id,cell_barcode,hpv_type,gene_name,umi_count\n")      # no viral read
    got = M.per_cell_umis(tmp_path).set_index(["sample_id", "cell_barcode"]).umi_count.to_dict()
    assert got == {("S1", "AAA"): 3, ("S1", "CCC"): 4, ("S2", "AAA"): 5}


def test_missing_tables_name_the_fetch_command(M, tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_inputs.py"):
        M.per_cell_umis(tmp_path)


def test_by_compartment_counts_every_atlas_cell_and_matches_on_sample_and_barcode(M):
    cells = pd.DataFrame({"sample_id": ["S1", "S1", "S1", "S2", "S2"], "obs_name": ["AAA", "BBB", "CCC", "AAA", "ZZZ"],
                          "comp": ["Epithelial", "Epithelial", "T cell", "T cell", "T cell"]})
    percell = pd.DataFrame({"sample_id": ["S1", "S1", "S2", "S9"], "cell_barcode": ["AAA", "CCC", "AAA", "AAA"], "umi_count": [3, 4, 5, 100]})
    out = M.by_compartment(cells, percell).set_index("comp")
    assert out.loc["Epithelial", ["umis", "pos", "n"]].tolist() == [3, 1, 2]            # S1-AAA 3; S1-BBB none
    assert out.loc["T cell", ["umis", "pos", "n"]].tolist() == [9, 2, 3]               # S1-CCC 4 + S2-AAA 5; S9 is not in the atlas
    assert out.umi_share.sum() == pytest.approx(100) and out.pos_share.sum() == pytest.approx(100)
    assert out.loc["Epithelial", "pos_rate"] == pytest.approx(50.0)
