"""bin/sra_extract.py: the read layout of the files fasterq-dump writes (index reads are recognised by their length)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("sra_extract_layout", REPO / "bin" / "sra_extract.py")
se = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = se
spec.loader.exec_module(se)


def _fq(path: Path, read_len: int, n=5):
    path.write_text("".join(f"@r{i}\n{'A' * read_len}\n+\n{'I' * read_len}\n" for i in range(n)))
    return str(path)


def test_four_files_are_two_index_reads_a_barcode_read_and_a_cdna_read(tmp_path):
    files = [_fq(tmp_path / "S_1.fastq", 8), _fq(tmp_path / "S_2.fastq", 8), _fq(tmp_path / "S_3.fastq", 28), _fq(tmp_path / "S_4.fastq", 91)]
    cfg = se.detect_read_configuration(files)
    assert cfg["type"] == "four_file"
    assert (cfg["I1"], cfg["I2"]) == (files[0], files[1])
    assert (cfg["R1"], cfg["R2"]) == (files[2], files[3])


def test_four_files_without_two_short_reads_are_reported_not_guessed(tmp_path):
    files = [_fq(tmp_path / f"S_{i}.fastq", 50) for i in range(1, 5)]
    cfg = se.detect_read_configuration(files)
    assert cfg["type"] == "unknown" and "index" in cfg["error"]


def test_the_other_layouts_are_unchanged(tmp_path):
    one, two = _fq(tmp_path / "S_1.fastq", 28), _fq(tmp_path / "S_2.fastq", 91)
    assert se.detect_read_configuration([one])["type"] == "single"
    assert se.detect_read_configuration([one, two])["type"] == "paired"
    three = se.detect_read_configuration([_fq(tmp_path / "T_1.fastq", 8), one, two])
    assert three["type"] == "three_file" and three["I1"].endswith("T_1.fastq")
