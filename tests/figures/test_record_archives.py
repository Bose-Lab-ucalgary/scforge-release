"""figures/hnscope_style.py reads the stage statistics and the per-sample viral tables from the archives of the release record."""
from __future__ import annotations

import importlib
import io
import tarfile
from pathlib import Path

import pytest

VARS = ("HNSCOPE_RELEASE_DIR", "HNSCOPE_INPUTS_DIR", "HNSCOPE_CACHE_DIR")


def _tar(path: Path, members: dict, mode="w:xz") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, mode) as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


@pytest.fixture()
def S(monkeypatch, tmp_path):
    for v in VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("HNSCOPE_RELEASE_DIR", str(tmp_path / "rec"))
    monkeypatch.setenv("HNSCOPE_INPUTS_DIR", str(tmp_path / "rec"))
    monkeypatch.setenv("HNSCOPE_CACHE_DIR", str(tmp_path / "cache"))
    return importlib.import_module("figures.hnscope_style")


def test_stage_dir_prefers_the_unpacked_directory(S, tmp_path):
    (tmp_path / "rec" / "atlas" / "01_qc" / "stats").mkdir(parents=True)
    assert S.stage_dir("01_qc") == tmp_path / "rec" / "atlas" / "01_qc"


def test_stage_dir_unpacks_the_archive_once_into_the_cache(S, tmp_path):
    _tar(tmp_path / "rec" / "atlas" / "07_cluster.tar.xz",
         {"07_cluster/stats/cluster_membership.csv": b"a,b\n1,2\n", "07_cluster/figures/f.png": b"png"})
    d = S.stage_dir("07_cluster")
    assert d == tmp_path / "cache" / "atlas" / "07_cluster"
    assert (d / "stats" / "cluster_membership.csv").read_bytes() == b"a,b\n1,2\n"
    assert S.stage_dir("07_cluster") == d


def test_stage_dir_names_what_is_missing(S):
    with pytest.raises(FileNotFoundError, match="09_consensus"):
        S.stage_dir("09_consensus")


def test_hpv_quant_dir_collects_the_viral_tables_of_every_study(S, tmp_path):
    _tar(tmp_path / "rec" / "per_sample" / "GSE1.tar.xz", {"S1/S1_hpv_quant.csv": b"c\n1\n", "S1/filtered_feature_bc_matrix.h5": b"h5"})
    _tar(tmp_path / "rec" / "per_sample" / "GSE2.tar.xz", {"S2/S2_hpv_quant.csv": b"c\n2\n", "S2/metrics_summary.csv": b"m"})
    d = S.hpv_quant_dir()
    assert d == tmp_path / "cache" / "hpv_quantification"
    assert sorted(p.name for p in d.glob("*_hpv_quant.csv")) == ["S1_hpv_quant.csv", "S2_hpv_quant.csv"]
    assert not list(d.glob("*.h5")) and not (d / "metrics_summary.csv").exists()


def test_hpv_quant_dir_without_archives_says_where_they_belong(S):
    with pytest.raises(FileNotFoundError, match="per_sample"):
        S.hpv_quant_dir()
