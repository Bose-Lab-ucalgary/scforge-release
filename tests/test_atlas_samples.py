"""assets/atlas_samples.txt: the 310 samples of the atlas, one id per line, and their place in the cohort table."""
from __future__ import annotations

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _atlas_ids():
    return [l.strip() for l in (REPO / "assets" / "atlas_samples.txt").read_text().splitlines() if l.strip()]


def _cohort_ids():
    with open(REPO / "assets" / "samples.tsv", newline="") as fh:
        return [r["sample_id"] for r in csv.DictReader(fh, delimiter="\t")]


def test_the_atlas_list_is_310_unique_ids():
    ids = _atlas_ids()
    assert len(ids) == len(set(ids)) == 310
    assert all(i.startswith(("SRX", "ERX", "DRX", "HRX")) for i in ids)


def test_every_atlas_sample_is_in_the_cohort_table():
    assert set(_atlas_ids()) <= set(_cohort_ids())
    assert len(_cohort_ids()) == 388


def test_the_list_is_a_plain_one_id_per_line_file():
    text = (REPO / "assets" / "atlas_samples.txt").read_text()
    assert "\t" not in text and "," not in text and not text.startswith("sample_id")
