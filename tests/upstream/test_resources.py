"""Shape of the resources that drive workflows/upstream.nf."""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VALID_CHEMISTRY = {"auto", "SC3Pv2", "SC3Pv3", "SC3Pv4", "SC5P-R2", "SC5P-R2-v3", "SC5PHT", "SC3Pv1", "SFRP", "skip"}


def _samples() -> list[dict]:
    with open(REPO / "assets" / "samples.tsv", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def test_samples_table_columns_and_size():
    with open(REPO / "assets" / "samples.tsv") as fh:
        header = fh.readline().rstrip("\n").split("\t")
    assert header == ["sample_id", "study", "source", "accessions", "chemistry_override", "whitelist_rescue"]
    rows = _samples()
    assert len(rows) == 388  # the cohort
    ids = [r["sample_id"] for r in rows]
    assert len(set(ids)) == len(ids)


def test_samples_table_sources_match_accession_prefixes():
    rows = _samples()
    assert Counter(r["source"] for r in rows) == {"SRA": 375, "GSA": 13}
    for r in rows:
        runs = r["accessions"].split(";")
        assert runs and all(runs), r
        if r["source"] == "SRA":
            assert re.fullmatch(r"SRX\d+", r["sample_id"]) and all(re.fullmatch(r"[SDE]RR\d+", x) for x in runs), r
            assert re.fullmatch(r"[SDE]RP\d+", r["study"]), r
        else:
            assert re.fullmatch(r"HRX\d+", r["sample_id"]) and all(re.fullmatch(r"HRR\d+", x) for x in runs), r
            assert re.fullmatch(r"HRA\d+", r["study"]), r


def test_samples_table_flags_are_well_formed():
    rows = _samples()
    assert {r["whitelist_rescue"] for r in rows} <= {"true", "false"}
    assert {r["chemistry_override"] for r in rows} <= VALID_CHEMISTRY | {""}
    assert sum(r["whitelist_rescue"] == "true" for r in rows) == 46
    assert Counter(r["chemistry_override"] for r in rows if r["chemistry_override"]) == {"SC5P-R2": 35, "auto": 11}
    # no skipped library is part of the cohort
    assert not any(r["chemistry_override"] == "skip" for r in rows)


def test_bundled_hpv_gtf_covers_exactly_the_reference_contigs():
    contigs = {l.split("\t")[1] for l in (REPO / "assets" / "hpv_types.tsv").read_text().splitlines()[1:]}
    gtf = {l.split("\t")[0] for l in (REPO / "assets" / "hpv_genes.gtf").read_text().splitlines() if l and not l.startswith("#")}
    assert gtf == contigs
