"""figures/: inputs come from environment variables only, and a missing one is named.

The figure scripts are run, not imported (they draw on import), so what is tested here is the module they share
(figures/hnscope_style.py) and the source of every script: no site paths, the figure numbering of the names, and
no script that reads an input except through hnscope_style.
"""
from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FIG_DIR = REPO_ROOT / "figures"
VARS = ("HNSCOPE_RELEASE_DIR", "HNSCOPE_INPUTS_DIR", "HNSCOPE_CACHE_DIR", "HNSCOPE_OUT_DIR",
        "HNSCOPE_METADATA_DIR", "HNSCOPE_VALIDATION_STATS_DIR")


def _write_tables(directory: Path) -> Path:
    """The metadata tables, as small as scforge.release_tables.assert_tables lets them be."""
    from scforge import release_tables as rt
    directory.mkdir(parents=True, exist_ok=True)
    header = "\t".join(["sample_id", *rt.REQUIRED_COLUMNS])
    (directory / "metadata.tsv").write_text(header + "\n")
    (directory / "metadata_master_full.tsv").write_text(header + "\n")
    (directory / "study_summary.tsv").write_text("study\tn_donors\n")
    (directory / "hpv_expression_concordance.tsv").write_text("sample_id\n")
    return directory


@pytest.fixture()
def S(monkeypatch):
    for v in VARS:
        monkeypatch.delenv(v, raising=False)
    return importlib.import_module("figures.hnscope_style")


def test_missing_env_var_message(S):
    with pytest.raises(RuntimeError) as e:
        S.release_dir()
    assert "HNSCOPE_RELEASE_DIR" in str(e.value) and "README.md" in str(e.value)


@pytest.mark.parametrize("fn,var", [("inputs_dir", "HNSCOPE_INPUTS_DIR"),
                                    ("cache_dir", "HNSCOPE_CACHE_DIR"), ("out_dir", "HNSCOPE_OUT_DIR")])
def test_every_directory_names_its_variable(S, fn, var):
    with pytest.raises(RuntimeError, match=var):
        getattr(S, fn)()


def test_blank_variable_counts_as_unset(S, monkeypatch):
    monkeypatch.setenv("HNSCOPE_RELEASE_DIR", "   ")
    with pytest.raises(RuntimeError, match="HNSCOPE_RELEASE_DIR"):
        S.release_dir()


def test_importing_the_style_module_needs_no_environment(S):
    assert callable(S.use_style) and S.FONT_SCALE > 0


def test_meta_dir_is_the_release_metadata_and_is_resolved_on_first_use(S, tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="HNSCOPE_RELEASE_DIR"):
        S.meta_dir()
    monkeypatch.setenv("HNSCOPE_RELEASE_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="missing"):           # the tables are not there
        S.meta_dir()
    _write_tables(tmp_path / "metadata")
    assert S.meta_dir() == tmp_path / "metadata"
    assert S.atlas_path() == tmp_path / "atlas" / "final_atlas.h5ad"


def test_metadata_dir_overrides_the_release_metadata(S, tmp_path, monkeypatch):
    _write_tables(tmp_path / "other")
    monkeypatch.setenv("HNSCOPE_RELEASE_DIR", str(tmp_path / "release"))
    monkeypatch.setenv("HNSCOPE_METADATA_DIR", str(tmp_path / "other"))
    assert S.meta_dir() == tmp_path / "other"


def test_out_and_cache_dirs_are_created(S, tmp_path, monkeypatch):
    monkeypatch.setenv("HNSCOPE_OUT_DIR", str(tmp_path / "o" / "u"))
    monkeypatch.setenv("HNSCOPE_CACHE_DIR", str(tmp_path / "c"))
    assert S.out_dir().is_dir() and S.cache_dir().is_dir()


def test_input_file_names_the_fetch_command_when_missing(S, tmp_path, monkeypatch):
    monkeypatch.setenv("HNSCOPE_INPUTS_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="fetch_inputs.py"):
        S.input_file("code_inputs/figure_inputs/headneck_tract.png")
    (tmp_path / "code_inputs" / "figure_inputs").mkdir(parents=True)
    (tmp_path / "code_inputs" / "figure_inputs" / "headneck_tract.png").write_bytes(b"x")
    assert S.input_file("code_inputs/figure_inputs/headneck_tract.png").name == "headneck_tract.png"


def test_validation_stats_default_and_override(S, tmp_path, monkeypatch):
    monkeypatch.setenv("HNSCOPE_INPUTS_DIR", str(tmp_path))
    (tmp_path / "code_inputs" / "validation_stats").mkdir(parents=True)
    assert S.stats_dir() == tmp_path / "code_inputs" / "validation_stats"
    monkeypatch.setenv("HNSCOPE_VALIDATION_STATS_DIR", str(tmp_path / "mine"))
    assert S.stats_dir() == tmp_path / "mine"


# ------------------------------------------------------------------------------------ the scripts
def test_figure_numbering_of_the_file_names():
    stems = sorted(p.stem for p in FIG_DIR.glob("fig*.py"))
    assert stems == ["fig1_pipeline", "fig2_resource", "fig3_atlas", "fig4_hpv", "fig5_validation", "fig6_reuse",
                     "fig7_integration"]
    for p in FIG_DIR.glob("fig*.py"):
        n = p.stem[3]
        assert re.search(rf"Figure{n}_{p.stem.split('_', 1)[1]}", p.read_text()), f"{p.name} does not write Figure{n}_*"


SCRIPTS = sorted(FIG_DIR.glob("*.py"))


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_no_absolute_path_literal(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("/"):
            if re.match(r"/(work|home|project|scratch|data|mnt|tmp)\b", node.value):
                pytest.fail(f"{path.name}:{node.lineno} absolute path {node.value!r}")


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_inputs_only_through_the_environment(path):
    """No script reads a HNSCOPE_* variable itself except hnscope_style (and the optional switches)."""
    allowed = {"HNSCOPE_DRAFT", "HNSCOPE_FONT_SCALE", "HNSCOPE_TEXT_DUMP"}
    if path.name == "hnscope_style.py":
        return
    for var in re.findall(r"environ(?:\.get)?\(\s*[\"'](HNSCOPE_\w+)", path.read_text()):
        assert var in allowed, f"{path.name} reads {var} directly; add an accessor to hnscope_style.py"


def test_every_script_parses_under_the_declared_python():
    for path in SCRIPTS:
        ast.parse(path.read_text())
