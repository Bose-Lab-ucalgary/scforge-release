"""Tests for figures/compute_integration_qc.py (Figure 7b).

Figure 7b scores each covariate by the mean normalised Shannon entropy of the
covariate among every cell's k nearest neighbours.  Per-sample metadata (chemistry
kit, HPV status, sex, donor, primary site) comes from the release
metadata tables, joined by sample_id, and some of it is missing for some samples (HPV status
and sex are unlabelled for part of the 310 atlas samples).

The rule under test: a cell is scored on its LABELLED neighbours only, the entropy is
taken over the levels present among them, and the cell must have at least
``min_labelled`` labelled neighbours.  ``min_labelled == k`` drops every cell that has any unlabelled neighbour.

All graphs here are toys whose entropies can be worked out by hand.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
FIG_DIR = REPO / "figures"


@pytest.fixture(scope="module")
def Q():
    sys.path.insert(0, str(FIG_DIR))
    try:
        return importlib.import_module("compute_integration_qc")
    finally:
        sys.path.remove(str(FIG_DIR))


def _direct_mean_knn_entropy(neigh_idx, codes, k):
    """A direct count of the entropy over cells whose k neighbours are all labelled: (mean, number of cells scored)."""
    valid = codes >= 0
    if valid.sum() < 100:
        return np.nan
    n_levels = int(codes[valid].max()) + 1
    ceiling = np.log(min(n_levels, k + 1))
    if ceiling <= 0:
        return np.nan
    ent = np.empty(neigh_idx.shape[0], dtype=np.float64)
    ent[:] = np.nan
    nb_codes = codes[neigh_idx]
    ok = valid[neigh_idx].all(axis=1) & valid
    sub = nb_codes[ok]
    for i in range(sub.shape[0]):
        _, cnt = np.unique(sub[i], return_counts=True)
        p = cnt / cnt.sum()
        ent[np.flatnonzero(ok)[i]] = -(p * np.log(p)).sum() / ceiling
    return float(np.nanmean(ent)), int(ok.sum())


# ------------------------------------------------------------------ toy graph
# Ten cells, k = 4, two levels (0 and 1), -1 = unlabelled.  Cells 6-9 are unlabelled.
#   cell 0  neighbours 1,2,3,4   codes 1,0,1,0     4 labelled  p=(.5,.5)      H/ln2 = 1
#   cell 1  neighbours 0,2,4,6   codes 0,0,0,-1    3 labelled  p=(1,0)        H/ln2 = 0
#   cell 2  neighbours 0,4,6,7   codes 0,0,-1,-1   2 labelled  p=(1,0)        H/ln2 = 0
#   cell 3  neighbours 1,5,6,7   codes 1,1,-1,-1   2 labelled  p=(1,0)        H/ln2 = 0
#   cell 4  neighbours 0,1,2,6   codes 0,1,0,-1    3 labelled  p=(2/3,1/3)    H/ln2 = 0.918296
#   cell 5  neighbours 6,7,8,9   codes all -1      0 labelled  not scored
CODES = np.array([0, 1, 0, 1, 0, 1, -1, -1, -1, -1])
NEIGH = np.array([
    [1, 2, 3, 4],
    [0, 2, 4, 6],
    [0, 4, 6, 7],
    [1, 5, 6, 7],
    [0, 1, 2, 6],
    [6, 7, 8, 9],
    [0, 1, 2, 3],   # unlabelled focal cells: neighbours are fully labelled, still not scored
    [0, 1, 2, 3],
    [0, 1, 2, 3],
    [0, 1, 2, 3],
])
H_TWO_THIRDS = -(2 / 3 * np.log(2 / 3) + 1 / 3 * np.log(1 / 3)) / np.log(2)


def test_cell_with_unlabelled_neighbours_is_scored_on_the_labelled_ones(Q):
    ent = Q.knn_entropy_per_cell(NEIGH, CODES, min_labelled=2)
    assert ent[0] == pytest.approx(1.0)
    assert ent[1] == pytest.approx(0.0)
    assert ent[2] == pytest.approx(0.0)
    assert ent[3] == pytest.approx(0.0)
    # 3 labelled neighbours, two of one level and one of the other.  Renormalised over the
    # labelled neighbours it is H(2/3, 1/3); counting the unlabelled one as a level would
    # give 1.5 (> 1), which is the dilution this rule exists to avoid.
    assert ent[4] == pytest.approx(H_TWO_THIRDS)


def test_unlabelled_focal_cells_and_cells_without_labelled_neighbours_are_not_scored(Q):
    ent = Q.knn_entropy_per_cell(NEIGH, CODES, min_labelled=1)
    assert np.isnan(ent[5])            # labelled, but not one labelled neighbour
    assert np.isnan(ent[6:]).all()     # unlabelled focal cells


def test_min_labelled_is_a_floor_on_labelled_neighbours(Q):
    ent3 = Q.knn_entropy_per_cell(NEIGH, CODES, min_labelled=3)
    assert not np.isnan(ent3[[0, 1, 4]]).any()
    assert np.isnan(ent3[[2, 3, 5]]).all()          # only 2, 2, 0 labelled neighbours
    ent4 = Q.knn_entropy_per_cell(NEIGH, CODES, min_labelled=4)
    assert not np.isnan(ent4[0]) and np.isnan(ent4[1:]).all()


def test_mean_is_over_scored_cells_only_and_reports_how_many(Q):
    mean, n = Q.mean_knn_entropy(NEIGH, CODES, min_labelled=3, min_cells=1)
    assert n == 3
    assert mean == pytest.approx((1.0 + 0.0 + H_TWO_THIRDS) / 3)
    mean, n = Q.mean_knn_entropy(NEIGH, CODES, min_labelled=2, min_cells=1)
    assert n == 5
    assert mean == pytest.approx((1.0 + 0.0 + 0.0 + 0.0 + H_TWO_THIRDS) / 5)


def test_min_labelled_equal_to_k_drops_cells_with_an_unlabelled_neighbour(Q):
    mean, n = Q.mean_knn_entropy(NEIGH, CODES, min_labelled=4, min_cells=1)
    assert (mean, n) == (pytest.approx(1.0), 1)      # only cell 0 has all 4 neighbours labelled


@pytest.mark.parametrize("seed,frac_missing,n_levels", [(0, 0.0, 3), (1, 0.2, 3), (2, 0.15, 2), (3, 0.1, 12)])
def test_min_labelled_equal_to_k_matches_a_direct_count_on_a_random_graph(Q, seed, frac_missing, n_levels):
    rng = np.random.default_rng(seed)
    n, k = 600, 10
    codes = rng.integers(0, n_levels, size=n)
    codes[rng.random(n) < frac_missing] = -1
    neigh = np.array([rng.choice(np.delete(np.arange(n), i), size=k, replace=False) for i in range(n)])
    direct_mean, direct_n = _direct_mean_knn_entropy(neigh, codes, k)
    mean_k, n_k = Q.mean_knn_entropy(neigh, codes, min_labelled=k)
    assert n_k == direct_n
    assert mean_k == pytest.approx(direct_mean, abs=1e-12)


def test_fully_labelled_covariate_is_unchanged_by_the_threshold(Q):
    rng = np.random.default_rng(5)
    n, k = 400, 8
    codes = rng.integers(0, 4, size=n)
    neigh = np.array([rng.choice(np.delete(np.arange(n), i), size=k, replace=False) for i in range(n)])
    ref = Q.mean_knn_entropy(neigh, codes, min_labelled=k)
    for m in (1, 4, k // 2):
        got = Q.mean_knn_entropy(neigh, codes, min_labelled=m)
        assert got[1] == ref[1] == n
        assert got[0] == pytest.approx(ref[0], abs=1e-12)


def test_ceiling_keeps_the_first_versions_m_plus_1_convention_for_covariates_with_more_levels_than_neighbours(Q):
    # 40 levels, k = 5. With more levels than neighbours the best a cell can reach is ln m, so ln(m + 1)
    # is a convention, not the achievable maximum (five distinct neighbours score
    # ln 5 / ln 6, not 1).
    n, k = 120, 5
    codes = np.arange(n) % 40
    neigh = np.array([[(i + j) % n for j in (1, 2, 3, 4, 5)] for i in range(n)])
    ent = Q.knn_entropy_per_cell(neigh, codes, min_labelled=k)
    assert ent[0] == pytest.approx(np.log(5) / np.log(6))
    # one neighbour unlabelled: four distinct score ln 4 / ln(4 + 1), not ln 4 / ln 6
    codes2 = codes.copy()
    codes2[1] = -1
    ent2 = Q.knn_entropy_per_cell(neigh, codes2, min_labelled=4)
    assert ent2[0] == pytest.approx(np.log(4) / np.log(5))


# ------------------------------------------------ codes need not be 0..L-1 without gaps
LOWERCASE = np.array(["B", "B", "a", "a", "B", "B", "B", "B", ""], dtype=object)
LOWERCASE_NEIGH = np.array([[2, 3, 4, 5], [4, 5, 6, 7]] + [[0, 1, 4, 5]] * 7)


@pytest.mark.parametrize("vals", [["B", "a", "B", ""], ["Male", "female", "Male", ""], ["z", "A", "", "A"]])
def test_codes_stay_contiguous_when_a_level_sorts_after_the_missing_placeholder(Q, vals):
    # "_" (0x5F) sorts below every lowercase letter, so the "__NA__" placeholder must not take a code
    # between the real levels (the real codes stay contiguous).
    codes = Q.to_codes(np.array(vals, dtype=object), "cat")
    assert sorted(set(codes[codes >= 0])) == list(range(Q.n_levels_present(codes)))
    assert (codes[[v == "" for v in vals]] == -1).all()


def test_entropy_is_right_when_a_level_name_starts_with_a_lowercase_letter(Q):
    ent = Q.knn_entropy_per_cell(LOWERCASE_NEIGH, Q.to_codes(LOWERCASE, "cat"), min_labelled=4)
    assert ent[0] == pytest.approx(1.0)          # neighbours a, a, B, B
    assert ent[1] == pytest.approx(0.0)          # neighbours B, B, B, B
    assert np.isnan(ent[8])                      # the blank cell
    assert (ent[~np.isnan(ent)] >= 0).all()      # an entropy is never negative


def test_entropy_does_not_assume_codes_are_numbered_from_zero_without_gaps(Q):
    gapped = np.where(CODES >= 0, CODES * 5 + 3, -1)          # the same labels as codes {3, 8}
    assert np.allclose(Q.knn_entropy_per_cell(NEIGH, gapped, min_labelled=2),
                       Q.knn_entropy_per_cell(NEIGH, CODES, min_labelled=2), equal_nan=True)


def test_labelled_neighbours_counts_the_neighbours_that_carry_a_label(Q):
    assert list(Q.labelled_neighbours(NEIGH, CODES)) == [4, 3, 2, 2, 3, 0, 4, 4, 4, 4]


def test_levels_present_exclude_the_missing_label(Q):
    assert Q.n_levels_present(np.array([0, 1, -1, 1, 2, -1])) == 3
    assert Q.n_levels_present(np.array([-1, -1])) == 0


def test_too_few_labelled_cells_gives_nan(Q):
    codes = np.array([0, 1] * 20 + [-1] * 5)
    neigh = np.array([[(i + 1) % 45, (i + 2) % 45] for i in range(45)])
    mean, n = Q.mean_knn_entropy(neigh, codes, min_labelled=2)         # 40 labelled < 100
    assert np.isnan(mean) and n == 0


# ------------------------------------------------------- per-sample metadata join
TABLE = pd.DataFrame({"sample_id": ["S1", "S2", "S3"], "sex": ["Male", "", "Female"],
                      "donor_id": ["D1", "D1", "D2"]})


def test_join_by_sample_id_keeps_blank_as_blank(Q):
    cells = np.array(["S1", "S3", "S2", "S1"], dtype=object)
    out = Q.table_values(cells, TABLE, "sex")
    assert list(out) == ["Male", "Female", "", "Male"]


def test_join_fails_loudly_for_a_sample_the_table_does_not_hold(Q):
    with pytest.raises(KeyError, match="S9"):
        Q.table_values(np.array(["S1", "S9"], dtype=object), TABLE, "sex")


def test_join_refuses_a_table_with_duplicate_sample_ids(Q):
    dup = pd.concat([TABLE, TABLE.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        Q.table_values(np.array(["S1"], dtype=object), dup, "sex")


def test_blank_in_the_table_is_a_missing_label_not_a_level(Q):
    codes = Q.to_codes(Q.table_values(np.array(["S1", "S2", "S3", "S1"], dtype=object), TABLE, "sex"), "cat")
    assert list(codes) == [1, -1, 0, 1]      # Female=0, Male=1, blank=-1
    assert Q.n_levels_present(codes) == 2


# ------------------------------------- the cache says which table it was built from
def _meta_frame():
    return pd.DataFrame({
        "sample_id": ["S1", "S2", "S3"], "geo_series": ["G1", "G1", "G2"],
        "chemistry_kit": ["3prime_v2", "3prime_v3", "5prime"], "hpv_status": ["Positive", "", "Negative"],
        "primary_site": ["Larynx", "Oropharynx", "Larynx"], "sex": ["Male", "Female", ""],
        "donor_id": ["G1-A", "G1-B", "G2-C"], "stage_group": ["II", "III", "IV"]})


def test_fingerprint_follows_the_spoke_covariates_only(Q):
    base = _meta_frame()
    fp = Q.covariate_fingerprint(base)
    assert fp == Q.covariate_fingerprint(base.iloc[::-1].reset_index(drop=True))     # row order
    other_col = base.assign(stage_group=["I", "I", "I"])                             # not a spoke
    assert Q.covariate_fingerprint(other_col) == fp
    for col, new_value in [("hpv_status", "Positive"), ("sex", "Male"), ("chemistry_kit", "5prime"),
                           ("donor_id", "G9-Z"), ("primary_site", "Oral Cavity"),
                           ("geo_series", "G3")]:
        changed = base.copy()
        changed.loc[1, col] = new_value
        assert Q.covariate_fingerprint(changed) != fp, col


# ------------------------------------------------------------ what the spokes read
def test_metadata_covariates_are_read_from_the_metadata_table(Q):
    """chemistry -> kit, donor -> donor_id: all from metadata.tsv."""
    spec = {c[0]: c for c in Q.COVARIATES}
    table_cols = {col for col, _l, _k, _f, src in Q.COVARIATES if src == "table"}
    assert table_cols == {"geo_series", "chemistry_kit", "hpv_status", "primary_site",
                          "sex", "donor_id"}
    assert spec["chemistry_kit"][1] == Q.S.KIT_TERM == "10x kit"
    assert spec["primary_site"][1] == "primary site"
    assert spec["donor_id"][1] == "donor"
    # the per-cell QC fields and annotation stay in the atlas
    obs_cols = {col for col, _l, _k, _f, src in Q.COVARIATES if src == "obs"}
    assert obs_cols == {"sample_id", "n_genes_by_counts", "total_counts", "pct_counts_mt",
                        "pct_counts_ribo", "consensus_coarse", "phase"}
    assert "chemistry" not in spec


def test_join_names_the_missing_column_when_the_table_lacks_chemistry_kit(Q):
    with pytest.raises(KeyError, match="chemistry_kit"):
        Q.table_values(np.array(["S1"], dtype=object), TABLE, "chemistry_kit")


METADATA = Path(os.environ.get("HNSCOPE_RELEASE_DIR", "/nonexistent")) / "metadata" / "metadata.tsv"


@pytest.mark.skipif(not METADATA.exists(), reason="HNSCOPE_RELEASE_DIR not set or without metadata/metadata.tsv (e.g. CI)")
def test_table_covariate_columns_exist_in_the_release_metadata(Q):
    header = pd.read_csv(METADATA, sep="\t", nrows=0).columns
    assert "sample_id" in header
    for col, _l, _k, _f, src in Q.COVARIATES:
        if src == "table":
            assert col in header, col
