"""Cache handling of bin/build_srr_metadata.py: private by default, never trusts a planted file."""
from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "bin" / "build_srr_metadata.py"


def _load():
    spec = importlib.util.spec_from_file_location("build_srr_metadata", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_srr_metadata"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def m():
    return _load()


def test_default_cache_dir_is_per_user_not_tmp(m, monkeypatch, tmp_path):
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    d = m.default_cache_dir()
    assert d == tmp_path / ".cache" / "scforge"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert m.default_cache_dir() == tmp_path / "xdg" / "scforge"
    assert not str(m.default_cache_dir()).startswith("/tmp/ncbi")


def test_prepare_cache_dir_creates_it_private(m, tmp_path):
    d = m.prepare_cache_dir(tmp_path / "a" / "cache")
    assert d.is_dir() and d.stat().st_mode & 0o777 == 0o700


def test_prepare_cache_dir_tightens_an_open_directory_we_own(m, tmp_path):
    d = tmp_path / "open"
    d.mkdir()
    d.chmod(0o777)
    m.prepare_cache_dir(d)
    assert d.stat().st_mode & 0o777 == 0o700


def test_prepare_cache_dir_refuses_symlink_and_foreign_owner(m, tmp_path, monkeypatch):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(m.CacheError, match="symlink"):
        m.prepare_cache_dir(link)
    monkeypatch.setattr(os, "getuid", lambda: os.stat(real).st_uid + 1)
    with pytest.raises(m.CacheError, match="owned"):
        m.prepare_cache_dir(real)


def test_cache_file_checks(m, tmp_path, monkeypatch):
    assert m.safe_cache_file(tmp_path / "missing.json") is False
    ok = tmp_path / "ok.json"
    ok.write_text("{}")
    assert m.safe_cache_file(ok) is True
    target = tmp_path / "target.json"
    target.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(m.CacheError, match="symlink"):
        m.safe_cache_file(link)
    monkeypatch.setattr(os, "getuid", lambda: os.stat(ok).st_uid + 1)
    with pytest.raises(m.CacheError, match="owned"):
        m.safe_cache_file(ok)


def test_write_cache_replaces_a_planted_symlink_instead_of_following_it(m, tmp_path):
    victim = tmp_path / "victim.json"
    victim.write_text("keep")
    cache = tmp_path / "c.json"
    cache.symlink_to(victim)
    m.write_json_cache(cache, {"a": 1})
    assert victim.read_text() == "keep"
    assert not cache.is_symlink() and json.loads(cache.read_text()) == {"a": 1}
    assert stat.S_IMODE(cache.stat().st_mode) == 0o600


def test_cli_refuses_a_planted_cache_symlink(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    victim = tmp_path / "poison.json"
    victim.write_text('{"SRR1": {"experiment": "SRX_EVIL"}}')
    (cache / "ncbi_fetch_cache.json").symlink_to(victim)
    ids = tmp_path / "ids.txt"
    ids.write_text("SRR1\n")
    proc = subprocess.run([sys.executable, str(SCRIPT), "--srr-ids-file", str(ids), "--cache-dir", str(cache),
                           "--out-csv", str(tmp_path / "o.csv"), "--out-groups-json", str(tmp_path / "g.json")],
                          capture_output=True, text=True)
    assert proc.returncode != 0
    assert "symlink" in proc.stderr
    assert not (tmp_path / "o.csv").exists()


RUNINFO = (b"<SraRunInfo><Row><Run>ERR1</Run><Experiment>ERX1</Experiment></Row>"
           b"<Row><Run>SRR2</Run><Experiment>SRX2</Experiment></Row></SraRunInfo>")


def test_runinfo_rows_of_every_archive_prefix_are_kept(m):
    cache = {}
    assert m._parse_runinfo_xml(RUNINFO, cache, ["ERR1", "SRR2", "DRR3"]) is True
    assert cache["ERR1"]["Experiment"] == "ERX1" and cache["SRR2"]["Experiment"] == "SRX2"
    assert cache["DRR3"] == {}                                 # not in the response: not at NCBI


def test_an_unparseable_response_is_not_cached(m):
    cache = {}
    assert m._parse_runinfo_xml(b"<html>busy", cache, ["SRR1"]) is False
    assert cache == {}


def test_a_failed_fetch_leaves_the_ids_out_of_the_cache(m, monkeypatch):
    def boom(*a, **k):
        raise OSError("network down")
    monkeypatch.setattr(m.urllib.request, "urlopen", boom)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    assert m.ncbi_fetch_srr_metadata(["SRR1", "SRR2"], {}) == {}
