"""Sanity checks on assets/hpv_types.tsv, the single source of HPV types."""
from __future__ import annotations

import re
from pathlib import Path

TYPES_TSV = Path(__file__).resolve().parents[2] / "assets" / "hpv_types.tsv"
COLUMNS = ["type", "contig", "pave_id", "genbank"]
EXPECTED_TYPES = ["HPV16", "HPV18", "HPV31", "HPV33", "HPV35", "HPV45", "HPV52", "HPV58"]


def _rows():
    lines = TYPES_TSV.read_text().splitlines()
    assert lines[0].split("\t") == COLUMNS
    return [dict(zip(COLUMNS, ln.split("\t"))) for ln in lines[1:] if ln.strip()]


def test_eight_types_in_order():
    assert [r["type"] for r in _rows()] == EXPECTED_TYPES


def test_contig_and_pave_id_follow_the_type():
    for r in _rows():
        assert r["contig"] == f"chr{r['type']}"
        assert r["pave_id"] == f"{r['type']}REF"  # PaVE file: <pave_id>.gff


def test_genbank_accessions_are_versioned_and_unique():
    accs = [r["genbank"] for r in _rows()]
    assert len(set(accs)) == len(accs)
    assert all(re.fullmatch(r"(NC_\d{6}|[A-Z]\d{5})\.\d+", a) for a in accs), accs
