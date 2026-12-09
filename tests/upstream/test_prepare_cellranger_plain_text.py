"""bin/prepare_cellranger.py: a plain-text FASTQ is compressed into the Cell Ranger name; lower-case bases count as bases."""
from __future__ import annotations

import gzip
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("prepare_cellranger_plain", REPO / "bin" / "prepare_cellranger.py")
pc = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pc
spec.loader.exec_module(pc)

BC = ["AAACCTGAGAAACCAT", "AAACCTGAGAAACCGC", "AAACCTGAGAAACGGA"]


def _fastq(path: Path, reads, opener=open):
    with opener(path, "wt") as fh:
        for i, s in enumerate(reads):
            fh.write(f"@r{i}\n{s}\n+\n{'I' * len(s)}\n")


def test_a_plain_text_fastq_is_compressed_to_the_cell_ranger_name(tmp_path):
    r1 = tmp_path / "SRR1_1.fastq"
    r2 = tmp_path / "SRR1_2.fastq"
    _fastq(r1, [BC[i % 3] + "ACGTACGTACGT" for i in range(40)])
    _fastq(r2, ["ACGT" * 20 for _ in range(40)])
    out = tmp_path / "out"
    out.mkdir()
    rpt = pc.prepare_for_cellranger([str(r1), str(r2)], "S", str(out), copy_files=False)
    assert rpt["success"], rpt["errors"]
    names = sorted(p.name for p in out.iterdir())
    assert names == ["S_S1_L001_R1_001.fastq.gz", "S_S1_L001_R2_001.fastq.gz"]
    with gzip.open(out / names[0], "rt") as fh:                 # a real gzip stream with the source content
        assert fh.readline() == "@r0\n"
    assert any("compressed" in w for w in rpt["warnings"])


def test_lower_case_bases_are_counted_as_bases_by_the_entropy_scan(tmp_path):
    upper = tmp_path / "u.fastq"
    lower = tmp_path / "l.fastq"
    seq = "ACGT" * 20
    _fastq(upper, [seq] * 20)
    _fastq(lower, [seq.lower()] * 20)
    a, b = pc.analyze_read_structure(str(upper)), pc.analyze_read_structure(str(lower))
    assert a["min_window_entropy_after_28"] == b["min_window_entropy_after_28"]
