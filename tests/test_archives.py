"""scforge/archives.py: unpack selected members of tar, tar.gz and tar.xz archives once, into a directory."""
from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest

from scforge import archives


def make(path: Path, members: dict, mode: str) -> Path:
    with tarfile.open(path, mode) as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return path


@pytest.mark.parametrize("suffix,mode", [(".tar", "w"), (".tar.gz", "w:gz"), (".tar.xz", "w:xz")])
def test_selected_members_are_unpacked_flat(tmp_path, suffix, mode):
    a = make(tmp_path / f"s1{suffix}", {"A/A_hpv_quant.csv": b"x\n", "A/big.h5": b"h5", "B/B_hpv_quant.csv": b"y\n"}, mode)
    out = archives.extract([a], tmp_path / "out", select=lambda n: n.endswith("_hpv_quant.csv"), flatten=True)
    assert sorted(p.name for p in out.glob("*.csv")) == ["A_hpv_quant.csv", "B_hpv_quant.csv"]
    assert (out / "A_hpv_quant.csv").read_bytes() == b"x\n"


def test_second_call_does_not_read_the_archives_again(tmp_path):
    a = make(tmp_path / "s.tar.xz", {"d/f.csv": b"1"}, "w:xz")
    out = archives.extract([a], tmp_path / "o", flatten=True)
    a.unlink()                                                    # a second call needs nothing from the archive
    assert archives.extract([a], tmp_path / "o", flatten=True) == out
    assert (out / "f.csv").read_bytes() == b"1"


def test_member_names_are_kept_without_flatten(tmp_path):
    a = make(tmp_path / "s.tar", {"01_qc/stats/x.csv": b"1", "02/y.csv": b"2"}, "w")
    out = archives.extract([a], tmp_path / "o", select=lambda n: n.startswith("01_qc/"))
    assert (out / "01_qc" / "stats" / "x.csv").is_file() and not (out / "02").exists()


def test_a_member_cannot_leave_the_target(tmp_path):
    a = make(tmp_path / "evil.tar", {"../escaped.txt": b"x"}, "w")
    with pytest.raises(SystemExit):
        archives.extract([a], tmp_path / "o")
    assert not (tmp_path / "escaped.txt").exists() and not (tmp_path / "o").exists()


def test_find_archives_lists_every_suffix(tmp_path):
    for n in ("01_qc.tar.xz", "01_qc.tar", "02_ambient.tar.xz", "01_qc.txt"):
        (tmp_path / n).write_bytes(b"")
    assert [p.name for p in archives.find_archives(tmp_path, "01_qc")] == ["01_qc.tar", "01_qc.tar.xz"]
    assert archives.find_archives(tmp_path, "09_consensus") == []


def test_strip_drops_leading_components(tmp_path):
    a = make(tmp_path / "s.tar.xz", {"01_qc/stats/x.csv": b"1"}, "w:xz")
    out = archives.extract([a], tmp_path / "o", strip=1)
    assert (out / "stats" / "x.csv").read_bytes() == b"1"


def test_several_archives_are_read_in_parallel(tmp_path):
    arcs = [make(tmp_path / f"s{i}.tar.xz", {f"S{i}/S{i}_hpv_quant.csv": str(i).encode(), f"S{i}/x.h5": b"h5"}, "w:xz") for i in range(4)]
    out = archives.extract(arcs, tmp_path / "o", select=lambda n: n.endswith("_hpv_quant.csv"), flatten=True, workers=3)
    assert sorted(p.name for p in out.glob("*.csv")) == [f"S{i}_hpv_quant.csv" for i in range(4)]
