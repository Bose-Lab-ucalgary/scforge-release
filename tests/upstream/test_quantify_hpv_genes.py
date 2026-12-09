"""Tests for bin/quantify_hpv_genes.py — pysam HPV per-gene UMI quantifier.

All tests build tiny synthetic BAMs and GTFs: they check the mechanics of the quantifier
(CB/UB handling, UMI dedup per cell and gene, exon-aware overlap, MAPQ filter, called-cell
filter, strand detection, contig-mismatch guard), not biological correctness.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "bin" / "quantify_hpv_genes.py"
GTF = REPO / "assets" / "hpv_genes.gtf"
pytest.importorskip("pysam")
pytest.importorskip("pandas")

REQUIRED_SCHEMA = [
    "sample_id",
    "cell_barcode",
    "gene_id",
    "gene_name",
    "hpv_type",
    "umi_count",
]


def _run(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(cwd or REPO),
        capture_output=True,
        text=True,
    )


# ----- synthetic-BAM tests for dedup, overlap-aware, edge cases -----


@pytest.fixture(scope="module")
def synthetic_setup(tmp_path_factory):
    """Build a tiny BAM + GTF to test dedup / overlap / missing-tag / MAPQ paths."""
    pysam = pytest.importorskip("pysam")
    tmp = tmp_path_factory.mktemp("synth")

    # GTF: two overlapping exon features on chrHPV99
    gtf = tmp / "mini.gtf"
    gtf.write_text(
        "# synthetic\n"
        'chrHPV99\tT\texon\t1\t200\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
        'chrHPV99\tT\texon\t100\t300\t.\t+\t.\tgene_id "GB"; gene_name "B"; gene_type "protein_coding";\n'
    )

    header = {
        "HD": {"VN": "1.6", "SO": "coordinate"},
        "SQ": [{"LN": 1000, "SN": "chrHPV99"}],
    }

    bam_path = tmp / "mini.bam"

    def mkread(qname, pos, cb, ub, mapq=30, length=80):
        a = pysam.AlignedSegment()
        a.query_name = qname
        a.query_sequence = "A" * length
        a.flag = 0
        a.reference_id = 0
        a.reference_start = pos
        a.mapping_quality = mapq
        a.cigar = [(0, length)]
        a.query_qualities = pysam.qualitystring_to_array("I" * length)
        tags = []
        if cb is not None:
            tags.append(("CB", cb))
        if ub is not None:
            tags.append(("UB", ub))
        a.tags = tags
        return a

    with pysam.AlignmentFile(str(bam_path), "wb", header=header) as bf:
        # Read R1: in overlap zone (pos 120..200), CB=C1 UB=U1 → counts for GA and GB once each
        bf.write(mkread("R1", 120, "C1", "U1", mapq=30))
        # Read R2: same (CB, UB) as R1, slightly different pos but still in overlap → dedup, no extra count
        bf.write(mkread("R2", 130, "C1", "U1", mapq=30))
        # Read R3: CB=C1 UB=U2 → distinct UMI; counts once for GA and once for GB
        bf.write(mkread("R3", 140, "C1", "U2", mapq=30))
        # Read R4: CB=C2 UB=U1 → only in GA region (pos 10..90)
        bf.write(mkread("R4", 10, "C2", "U1", mapq=30))
        # Read R5: missing CB → must be skipped
        bf.write(mkread("R5", 150, None, "U9", mapq=30))
        # Read R6: missing UB → must be skipped
        bf.write(mkread("R6", 150, "C9", None, mapq=30))
        # Read R7: low MAPQ → must be skipped
        bf.write(mkread("R7", 150, "C3", "U7", mapq=5))

    pysam.sort("-o", str(bam_path) + ".sorted", str(bam_path))
    os.replace(str(bam_path) + ".sorted", str(bam_path))
    pysam.index(str(bam_path))

    out = tmp / "out.csv"
    res = _run([
        "--bam", str(bam_path),
        "--gtf", str(gtf),
        "--sample-id", "SYN",
        "--out", str(out),
        "--min-mapq", "10",
    ])
    assert res.returncode == 0, f"synthetic run failed: {res.stderr}"
    return out


def _load_rows(path: Path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def test_overlap_aware_same_umi_counted_in_each_gene(synthetic_setup):
    rows = _load_rows(synthetic_setup)
    # C1/U1 overlaps both GA and GB → expect one row each for (C1, GA) and (C1, GB)
    by_key = {(r["cell_barcode"], r["gene_id"]): int(r["umi_count"]) for r in rows}
    assert by_key.get(("C1", "GA"), 0) >= 1
    assert by_key.get(("C1", "GB"), 0) >= 1


def test_dedup_same_cb_ub_gene_counts_once(synthetic_setup):
    rows = _load_rows(synthetic_setup)
    by_key = {(r["cell_barcode"], r["gene_id"]): int(r["umi_count"]) for r in rows}
    # C1 has UB U1 (R1+R2 dup) and UB U2 (R3) → in GA: 2 unique UMIs; in GB: 2 unique UMIs
    assert by_key[("C1", "GA")] == 2
    assert by_key[("C1", "GB")] == 2


def test_cells_without_hpv_umi_absent(synthetic_setup):
    rows = _load_rows(synthetic_setup)
    cells = {r["cell_barcode"] for r in rows}
    # C9 had read but missing UB → skipped; C3 low MAPQ → skipped; "missing CB" read had no CB → can't appear
    assert "C9" not in cells
    assert "C3" not in cells


def test_missing_cb_ub_and_low_mapq_skipped(synthetic_setup):
    rows = _load_rows(synthetic_setup)
    # C2/U1 only overlaps GA (pos 10..90) → must be present in GA only
    by_key = {(r["cell_barcode"], r["gene_id"]): int(r["umi_count"]) for r in rows}
    assert by_key.get(("C2", "GA"), 0) == 1
    assert ("C2", "GB") not in by_key


def test_cli_required_args_present():
    res = _run(["--help"])
    assert res.returncode == 0
    for flag in ["--bam", "--gtf", "--sample-id", "--out", "--min-mapq"]:
        assert flag in res.stdout, f"missing {flag}"


def _build_bam(tmp_path, name, reads, contigs=None, ln=5000):
    """Helper: build a tiny indexed BAM. `reads` is a list of dicts with keys
    qname, pos, cb, ub, mapq, length, reverse, cigar (optional, overrides length)."""
    pysam = pytest.importorskip("pysam")
    if contigs is None:
        contigs = ["chrHPV99"]
    header = {
        "HD": {"VN": "1.6", "SO": "coordinate"},
        "SQ": [{"LN": ln, "SN": c} for c in contigs],
    }
    bam_path = tmp_path / name
    refid = {c: i for i, c in enumerate(contigs)}
    with pysam.AlignmentFile(str(bam_path), "wb", header=header) as bf:
        for r in reads:
            a = pysam.AlignedSegment()
            a.query_name = r["qname"]
            length = r.get("length", 80)
            a.query_sequence = "A" * length
            a.flag = 16 if r.get("reverse") else 0
            a.reference_id = refid[r.get("contig", contigs[0])]
            a.reference_start = r["pos"]
            a.mapping_quality = r.get("mapq", 30)
            a.cigar = r.get("cigar", [(0, length)])
            a.query_qualities = pysam.qualitystring_to_array("I" * length)
            tags = []
            if r.get("cb") is not None:
                tags.append(("CB", r["cb"]))
            if r.get("ub") is not None:
                tags.append(("UB", r["ub"]))
            a.tags = tags
            bf.write(a)
    pysam.sort("-o", str(bam_path) + ".s", str(bam_path))
    os.replace(str(bam_path) + ".s", str(bam_path))
    pysam.index(str(bam_path))
    return bam_path


def test_gene_intron_not_credited_when_read_in_neighbor_exon(tmp_path):
    """gene side must be exon-aware. GSPLICE is a multi-exon gene
    exon[1,100]+exon[300,400] whose intron [101,299] contains single-exon
    GINNER=[150,250]. A read fully inside [150,250] must credit GINNER ONLY,
    not GSPLICE (whose intron swallows the read under span-based logic)."""
    gtf = tmp_path / "intron.gtf"
    gtf.write_text(
        'chrHPV99\tT\texon\t1\t100\t.\t+\t.\tgene_id "GSPLICE"; gene_name "SP"; gene_type "protein_coding";\n'
        'chrHPV99\tT\texon\t300\t400\t.\t+\t.\tgene_id "GSPLICE"; gene_name "SP"; gene_type "protein_coding";\n'
        'chrHPV99\tT\texon\t150\t250\t.\t+\t.\tgene_id "GINNER"; gene_name "IN"; gene_type "protein_coding";\n'
    )
    # read fully inside [150,250] (0-based 159..209)
    bam = _build_bam(
        tmp_path, "intron.bam",
        [{"qname": "RIN", "pos": 159, "cb": "C1", "ub": "U1", "length": 50}],
    )
    out = tmp_path / "intron_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf),
                "--sample-id", "IN", "--out", str(out), "--min-mapq", "10"])
    assert res.returncode == 0, res.stderr
    genes = {r["gene_id"] for r in _load_rows(out)}
    assert "GINNER" in genes, "read inside GINNER's exon must credit GINNER"
    assert "GSPLICE" not in genes, (
        "read sits in GSPLICE's intron (between its exons); gene side must be "
        "exon-aware and NOT credit GSPLICE"
    )


def test_multi_exon_gene_hit_in_two_exons_counts_once(tmp_path):
    """a multi-exon gene legitimately hit across both its exons (via a
    gapped read) is still deduped to a single credit by gene_id."""
    gtf = tmp_path / "multi.gtf"
    gtf.write_text(
        'chrHPV99\tT\texon\t1\t100\t.\t+\t.\tgene_id "GSPLICE"; gene_name "SP"; gene_type "protein_coding";\n'
        'chrHPV99\tT\texon\t300\t400\t.\t+\t.\tgene_id "GSPLICE"; gene_name "SP"; gene_type "protein_coding";\n'
    )
    # gapped read: block1 [10,40) in exon1, block2 [310,340) in exon2
    bam = _build_bam(
        tmp_path, "multi.bam",
        [{"qname": "RM", "pos": 10, "cb": "C1", "ub": "U1", "length": 60,
          "cigar": [(0, 30), (3, 270), (0, 30)]}],
    )
    out = tmp_path / "multi_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf),
                "--sample-id", "M", "--out", str(out), "--min-mapq", "10"])
    assert res.returncode == 0, res.stderr
    by_key = {(r["cell_barcode"], r["gene_id"]): int(r["umi_count"]) for r in _load_rows(out)}
    assert by_key[("C1", "GSPLICE")] == 1, "two exon hits, one UMI -> single credit"


def test_barcodes_filter_keeps_only_whitelisted(tmp_path):
    """--barcodes restricts counting to whitelisted called-cell barcodes."""
    import gzip
    gtf = tmp_path / "bc.gtf"
    gtf.write_text(
        'chrHPV99\tT\texon\t1\t300\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
    )
    bam = _build_bam(
        tmp_path, "bc.bam",
        [
            {"qname": "RIN", "pos": 50, "cb": "GOOD-1", "ub": "U1", "length": 50},
            {"qname": "ROUT", "pos": 60, "cb": "BAD-1", "ub": "U2", "length": 50},
        ],
    )
    wl = tmp_path / "barcodes.tsv.gz"
    with gzip.open(wl, "wt") as fh:
        fh.write("GOOD-1\n")
    out = tmp_path / "bc_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf), "--sample-id", "BC",
                "--out", str(out), "--min-mapq", "10", "--barcodes", str(wl)])
    assert res.returncode == 0, res.stderr
    cells = {r["cell_barcode"] for r in _load_rows(out)}
    assert "GOOD-1" in cells, "whitelisted barcode must be counted"
    assert "BAD-1" not in cells, "non-whitelisted barcode must be excluded"


def test_barcodes_filter_suffix_robust(tmp_path):
    """whitelist '-1' GEM suffix is matched robustly against BAM CB
    tags that may or may not carry the suffix."""
    import gzip
    gtf = tmp_path / "bc2.gtf"
    gtf.write_text(
        'chrHPV99\tT\texon\t1\t300\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
    )
    # BAM CB has the -1 suffix; whitelist file lists it WITH suffix too -> match.
    bam = _build_bam(
        tmp_path, "bc2.bam",
        [{"qname": "RIN", "pos": 50, "cb": "AAA-1", "ub": "U1", "length": 50}],
    )
    wl = tmp_path / "barcodes.tsv.gz"
    with gzip.open(wl, "wt") as fh:
        fh.write("AAA-1\n")
    out = tmp_path / "bc2_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf), "--sample-id", "BC2",
                "--out", str(out), "--min-mapq", "10", "--barcodes", str(wl)])
    assert res.returncode == 0, res.stderr
    cells = {r["cell_barcode"] for r in _load_rows(out)}
    assert "AAA-1" in cells


def test_strand_forward_skips_antisense(tmp_path):
    """--strand forward skips reads antisense to the (+)-strand
    HPV genes (is_reverse == True)."""
    gtf = tmp_path / "strand.gtf"
    gtf.write_text(
        'chrHPV99\tT\texon\t1\t300\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
    )
    bam = _build_bam(
        tmp_path, "strand.bam",
        [
            {"qname": "RFWD", "pos": 50, "cb": "C1", "ub": "U1", "length": 50, "reverse": False},
            {"qname": "RREV", "pos": 60, "cb": "C2", "ub": "U2", "length": 50, "reverse": True},
        ],
    )
    out = tmp_path / "strand_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf), "--sample-id", "ST",
                "--out", str(out), "--min-mapq", "10", "--strand", "forward"])
    assert res.returncode == 0, res.stderr
    cells = {r["cell_barcode"] for r in _load_rows(out)}
    assert "C1" in cells, "sense (forward) read must be counted"
    assert "C2" not in cells, "antisense (reverse) read must be skipped in forward mode"


def test_strand_both_keeps_antisense(tmp_path):
    """--strand both counts antisense reads too."""
    gtf = tmp_path / "strand2.gtf"
    gtf.write_text(
        'chrHPV99\tT\texon\t1\t300\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
    )
    bam = _build_bam(
        tmp_path, "strand2.bam",
        [{"qname": "RREV", "pos": 60, "cb": "C2", "ub": "U2", "length": 50, "reverse": True}],
    )
    out = tmp_path / "strand2_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf), "--sample-id", "ST2",
                "--out", str(out), "--min-mapq", "10", "--strand", "both"])
    assert res.returncode == 0, res.stderr
    cells = {r["cell_barcode"] for r in _load_rows(out)}
    assert "C2" in cells, "antisense read must be counted in --strand both mode"


def test_strand_reverse_skips_sense(tmp_path):
    """5' chemistry: --strand reverse keeps the 5-prime sense orientation
    (is_reverse == True) and skips is_reverse == False reads."""
    gtf = tmp_path / "rev.gtf"
    gtf.write_text(
        'chrHPV99\tT\texon\t1\t300\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
    )
    bam = _build_bam(
        tmp_path, "rev.bam",
        [
            {"qname": "RFWD", "pos": 50, "cb": "C1", "ub": "U1", "length": 50, "reverse": False},
            {"qname": "RREV", "pos": 60, "cb": "C2", "ub": "U2", "length": 50, "reverse": True},
        ],
    )
    out = tmp_path / "rev_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf), "--sample-id", "RV",
                "--out", str(out), "--min-mapq", "10", "--strand", "reverse"])
    assert res.returncode == 0, res.stderr
    cells = {r["cell_barcode"] for r in _load_rows(out)}
    assert "C2" in cells, "5' sense (reverse) read must be counted in reverse mode"
    assert "C1" not in cells, "forward read must be skipped in reverse mode"


def _strand_reads(n_fwd, n_rev):
    reads = []
    for i in range(n_fwd):
        reads.append({"qname": f"F{i}", "pos": 50, "cb": f"CF{i}",
                      "ub": f"UF{i}", "length": 50, "reverse": False})
    for i in range(n_rev):
        reads.append({"qname": f"R{i}", "pos": 50, "cb": f"CR{i}",
                      "ub": f"UR{i}", "length": 50, "reverse": True})
    return reads


def test_auto_resolves_forward_on_sense_dominant(tmp_path):
    """auto detect: sense-dominant (fwd) sample resolves to forward and excludes
    the minority antisense reads from counts."""
    gtf = tmp_path / "af.gtf"
    gtf.write_text(
        'chrHPV99\tT\texon\t1\t300\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
    )
    bam = _build_bam(tmp_path, "af.bam", _strand_reads(90, 10))
    out = tmp_path / "af_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf), "--sample-id", "AF",
                "--out", str(out), "--min-mapq", "10", "--strand", "auto"])
    assert res.returncode == 0, res.stderr
    assert "resolved=forward" in res.stderr, res.stderr
    cells = {r["cell_barcode"] for r in _load_rows(out)}
    assert any(c.startswith("CF") for c in cells), "forward reads counted"
    assert not any(c.startswith("CR") for c in cells), "minority antisense excluded"


def test_auto_resolves_reverse_on_antisense_dominant(tmp_path):
    """auto detect: antisense-dominant (5') sample resolves to reverse and
    excludes the minority sense reads from counts."""
    gtf = tmp_path / "ar.gtf"
    gtf.write_text(
        'chrHPV99\tT\texon\t1\t300\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
    )
    bam = _build_bam(tmp_path, "ar.bam", _strand_reads(10, 90))
    out = tmp_path / "ar_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf), "--sample-id", "AR",
                "--out", str(out), "--min-mapq", "10", "--strand", "auto"])
    assert res.returncode == 0, res.stderr
    assert "resolved=reverse" in res.stderr, res.stderr
    cells = {r["cell_barcode"] for r in _load_rows(out)}
    assert any(c.startswith("CR") for c in cells), "reverse (5' sense) reads counted"
    assert not any(c.startswith("CF") for c in cells), "minority sense excluded"


def test_auto_falls_back_to_both_when_below_min_reads(tmp_path):
    """auto detect: fewer than MIN_READS informative reads -> fall back to both
    (nothing filtered) to avoid zeroing a weak positive."""
    gtf = tmp_path / "amin.gtf"
    gtf.write_text(
        'chrHPV99\tT\texon\t1\t300\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
    )
    # 8 fwd + 2 rev = 10 informative reads (< MIN_READS=50)
    bam = _build_bam(tmp_path, "amin.bam", _strand_reads(8, 2))
    out = tmp_path / "amin_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf), "--sample-id", "AMIN",
                "--out", str(out), "--min-mapq", "10", "--strand", "auto"])
    assert res.returncode == 0, res.stderr
    assert "resolved=both" in res.stderr, res.stderr
    cells = {r["cell_barcode"] for r in _load_rows(out)}
    # both fwd and rev reads must survive (nothing filtered)
    assert any(c.startswith("CF") for c in cells), "fwd reads kept in both fallback"
    assert any(c.startswith("CR") for c in cells), "rev reads kept in both fallback"


def test_auto_falls_back_to_both_when_ambiguous(tmp_path):
    """auto detect: ~50/50 orientation (dominance < RATIO) is ambiguous ->
    fall back to both, nothing filtered."""
    gtf = tmp_path / "aamb.gtf"
    gtf.write_text(
        'chrHPV99\tT\texon\t1\t300\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
    )
    # 50 fwd + 50 rev = 100 reads (>= MIN_READS) but 0.5 dominance (< RATIO=0.75)
    bam = _build_bam(tmp_path, "aamb.bam", _strand_reads(50, 50))
    out = tmp_path / "aamb_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf), "--sample-id", "AAMB",
                "--out", str(out), "--min-mapq", "10", "--strand", "auto"])
    assert res.returncode == 0, res.stderr
    assert "resolved=both" in res.stderr, res.stderr
    cells = {r["cell_barcode"] for r in _load_rows(out)}
    assert any(c.startswith("CF") for c in cells), "fwd reads kept in both fallback"
    assert any(c.startswith("CR") for c in cells), "rev reads kept in both fallback"


def test_auto_is_default_strand(tmp_path):
    """auto is the default when --strand is omitted. On a sense-dominant sample
    it resolves to forward."""
    gtf = tmp_path / "adef.gtf"
    gtf.write_text(
        'chrHPV99\tT\texon\t1\t300\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
    )
    bam = _build_bam(tmp_path, "adef.bam", _strand_reads(90, 10))
    out = tmp_path / "adef_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf), "--sample-id", "ADEF",
                "--out", str(out), "--min-mapq", "10"])  # no --strand
    assert res.returncode == 0, res.stderr
    assert "mode=auto" in res.stderr, res.stderr
    assert "resolved=forward" in res.stderr, res.stderr


def test_explicit_forward_overrides_auto(tmp_path):
    """explicit --strand forward overrides auto even on an antisense-dominant
    sample (no detection): forward reads kept, reverse skipped."""
    gtf = tmp_path / "ef.gtf"
    gtf.write_text(
        'chrHPV99\tT\texon\t1\t300\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
    )
    # antisense-dominant; auto would pick reverse, but we force forward
    bam = _build_bam(tmp_path, "ef.bam", _strand_reads(10, 90))
    out = tmp_path / "ef_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf), "--sample-id", "EF",
                "--out", str(out), "--min-mapq", "10", "--strand", "forward"])
    assert res.returncode == 0, res.stderr
    cells = {r["cell_barcode"] for r in _load_rows(out)}
    assert any(c.startswith("CF") for c in cells), "forward kept under explicit forward"
    assert not any(c.startswith("CR") for c in cells), "reverse skipped under explicit forward"


def test_contig_mismatch_error_mode_nonzero(tmp_path):
    """default --on-contig-mismatch error exits non-zero when an expected
    chrHPV* GTF contig is absent from the BAM header."""
    gtf = tmp_path / "cm.gtf"
    gtf.write_text(
        'chrHPV16\tT\texon\t1\t300\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
    )
    # BAM header only has chrHPV99, not chrHPV16
    bam = _build_bam(
        tmp_path, "cm.bam",
        [{"qname": "R1", "pos": 50, "cb": "C1", "ub": "U1", "length": 50}],
        contigs=["chrHPV99"],
    )
    out = tmp_path / "cm_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf), "--sample-id", "CM",
                "--out", str(out), "--min-mapq", "10"])  # default error
    assert res.returncode != 0, "missing expected contig must fail in error mode"
    assert "chrHPV16" in res.stderr


def test_contig_mismatch_warn_mode_zero(tmp_path):
    """--on-contig-mismatch warn logs and continues (exit 0)."""
    gtf = tmp_path / "cm2.gtf"
    gtf.write_text(
        'chrHPV16\tT\texon\t1\t300\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
    )
    bam = _build_bam(
        tmp_path, "cm2.bam",
        [{"qname": "R1", "pos": 50, "cb": "C1", "ub": "U1", "length": 50}],
        contigs=["chrHPV99"],
    )
    out = tmp_path / "cm2_out.csv"
    res = _run(["--bam", str(bam), "--gtf", str(gtf), "--sample-id", "CM2",
                "--out", str(out), "--min-mapq", "10",
                "--on-contig-mismatch", "warn"])
    assert res.returncode == 0, res.stderr
    assert "chrHPV16" in res.stderr


def test_new_cli_flags_present():
    """The strand and contig-mismatch flags surface in --help."""
    res = _run(["--help"])
    assert res.returncode == 0
    for flag in ["--barcodes", "--strand", "--on-contig-mismatch"]:
        assert flag in res.stdout, f"missing {flag}"


def test_block_based_overlap_excludes_gene_in_splice_gap(tmp_path):
    """A gapped read whose splice gap fully contains a third gene must NOT
    credit that gene (block-based overlap). Span-based overlap would wrongly
    credit it. GA=[1,100], GMID=[120,180] (lives in the gap), GB=[200,300];
    read aligns block1=[10,40) (GA) + block2=[210,240) (GB), gap=[40,210)
    spans GMID entirely → expect GA & GB credited, GMID absent."""
    pysam = pytest.importorskip("pysam")
    gtf = tmp_path / "gap.gtf"
    gtf.write_text(
        'chrHPV99\tT\texon\t1\t100\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n'
        'chrHPV99\tT\texon\t120\t180\t.\t+\t.\tgene_id "GMID"; gene_name "MID"; gene_type "protein_coding";\n'
        'chrHPV99\tT\texon\t200\t300\t.\t+\t.\tgene_id "GB"; gene_name "B"; gene_type "protein_coding";\n'
    )
    header = {"HD": {"VN": "1.6", "SO": "coordinate"},
              "SQ": [{"LN": 1000, "SN": "chrHPV99"}]}
    bam_path = tmp_path / "gap.bam"
    with pysam.AlignmentFile(str(bam_path), "wb", header=header) as bf:
        a = pysam.AlignedSegment()
        a.query_name = "GAP1"
        a.query_sequence = "A" * 60          # 30 + 30 aligned bases
        a.flag = 0
        a.reference_id = 0
        a.reference_start = 10               # block1 starts at 10 (0-based)
        a.mapping_quality = 30
        # CIGAR: 30M, 170N (splice gap over GMID), 30M  → blocks [10,40) and [210,240)
        a.cigar = [(0, 30), (3, 170), (0, 30)]
        a.query_qualities = pysam.qualitystring_to_array("I" * 60)
        a.tags = [("CB", "C1"), ("UB", "U1")]
        bf.write(a)
    pysam.sort("-o", str(bam_path) + ".s", str(bam_path))
    os.replace(str(bam_path) + ".s", str(bam_path))
    pysam.index(str(bam_path))

    out = tmp_path / "gap_out.csv"
    res = _run(["--bam", str(bam_path), "--gtf", str(gtf),
                "--sample-id", "GAP", "--out", str(out), "--min-mapq", "10"])
    assert res.returncode == 0, res.stderr
    genes = {r["gene_id"] for r in _load_rows(out)}
    assert "GA" in genes, "block1 should credit GA"
    assert "GB" in genes, "block2 should credit GB"
    assert "GMID" not in genes, "gene inside the splice gap must NOT be credited (block-based)"


def test_tsv_output_is_tab_delimited(tmp_path):
    """workflows/upstream.nf publishes <sample>.tsv: a .tsv --out is tab-separated, a .csv stays comma-separated."""
    pysam = pytest.importorskip("pysam")
    gtf = tmp_path / "m.gtf"
    gtf.write_text('chrHPV99\tT\texon\t1\t200\t.\t+\t.\tgene_id "GA"; gene_name "A"; gene_type "protein_coding";\n')
    bam = tmp_path / "m.bam"
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"LN": 1000, "SN": "chrHPV99"}]}
    with pysam.AlignmentFile(str(bam), "wb", header=header) as bf:
        a = pysam.AlignedSegment()
        a.query_name, a.query_sequence, a.flag = "R1", "A" * 50, 0
        a.reference_id, a.reference_start, a.mapping_quality = 0, 10, 30
        a.cigar = [(0, 50)]
        a.query_qualities = pysam.qualitystring_to_array("I" * 50)
        a.tags = [("CB", "C1-1"), ("UB", "U1")]
        bf.write(a)
    pysam.index(str(bam))
    for name, sep in (("o.tsv", "\t"), ("o.csv", ",")):
        out = tmp_path / name
        res = _run(["--bam", str(bam), "--gtf", str(gtf), "--sample-id", "S1", "--out", str(out)])
        assert res.returncode == 0, res.stderr
        lines = out.read_text().splitlines()
        assert lines[0] == sep.join(REQUIRED_SCHEMA)
        assert lines[1].split(sep) == ["S1", "C1-1", "GA", "A", "HPV99", "1"]
