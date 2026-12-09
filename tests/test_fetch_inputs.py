"""scripts/fetch_inputs.py: checksummed download of the hosted inputs.

Pinned: a download whose sha256 differs from the table fails with the input's name and both hashes and leaves nothing at
the final path (no partial file either); a good download lands at <dest>/<relpath>; selection by group; a row without a
URL stops the run before anything is fetched; archives are unpacked next to themselves; and the committed table
assets/hosted_inputs.tsv is well formed and covers what the figures and the validation read.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import re
import tarfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "fetch_inputs.py"
TABLE = REPO_ROOT / "assets" / "hosted_inputs.tsv"
COLUMNS = ["name", "relpath", "size_bytes", "sha256", "url", "needed_by"]


@pytest.fixture(scope="module")
def fi():
    spec = importlib.util.spec_from_file_location("fetch_inputs", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_table(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return path


def row(name, relpath, data: bytes, url, needed_by="figures", sha256=None):
    return {"name": name, "relpath": relpath, "size_bytes": str(len(data)), "sha256": sha256 or sha(data),
            "url": url, "needed_by": needed_by}


def served(tmp_path: Path, name: str, data: bytes) -> str:
    src = tmp_path / "served" / name
    src.parent.mkdir(exist_ok=True)
    src.write_bytes(data)
    return src.as_uri()


def leftovers(dest: Path) -> list[str]:
    return sorted(p.name for p in dest.rglob("*") if p.name.startswith(".part"))


# ------------------------------------------------------------------------------- checksum
def test_checksum_mismatch_leaves_no_file(fi, tmp_path):
    data = b"the real bytes"
    wrong = sha(b"something else")
    table = write_table(tmp_path / "t.tsv", [row("Stats table", "validation/stats/x.tsv", data,
                                                 served(tmp_path, "x.tsv", data), sha256=wrong)])
    dest = tmp_path / "dest"
    with pytest.raises(SystemExit) as e:
        fi.main(["--dest", str(dest), "--table", str(table)])
    msg = str(e.value)
    assert "Stats table" in msg and wrong in msg and sha(data) in msg
    assert not (dest / "validation" / "stats" / "x.tsv").exists()
    assert leftovers(dest) == []


def test_corrupt_existing_file_is_replaced_by_a_good_download(fi, tmp_path):
    data = b"good bytes"
    table = write_table(tmp_path / "t.tsv", [row("A", "a/b.txt", data, served(tmp_path, "b.txt", data))])
    dest = tmp_path / "dest"
    (dest / "a").mkdir(parents=True)
    (dest / "a" / "b.txt").write_bytes(b"corrupt")
    fi.main(["--dest", str(dest), "--table", str(table)])
    assert (dest / "a" / "b.txt").read_bytes() == data and leftovers(dest) == []


def test_failed_download_keeps_the_existing_copy(fi, tmp_path):
    """A copy that fails the check is replaced only once a new download has passed; a failing download deletes nothing."""
    data = b"good bytes"
    table = write_table(tmp_path / "t.tsv", [row("A", "a/b.txt", data, served(tmp_path, "b.txt", data), sha256=sha(b"other"))])
    dest = tmp_path / "dest"
    (dest / "a").mkdir(parents=True)
    (dest / "a" / "b.txt").write_bytes(b"old copy")
    with pytest.raises(SystemExit):
        fi.main(["--dest", str(dest), "--table", str(table)])
    assert (dest / "a" / "b.txt").read_bytes() == b"old copy" and leftovers(dest) == []


def test_directory_at_the_final_path_is_a_clear_error(fi, tmp_path):
    data = b"x"
    table = write_table(tmp_path / "t.tsv", [row("Dir", "a/b.txt", data, served(tmp_path, "b.txt", data))])
    dest = tmp_path / "dest"
    (dest / "a" / "b.txt").mkdir(parents=True)
    with pytest.raises(SystemExit) as e:
        fi.main(["--dest", str(dest), "--table", str(table)])
    assert "Dir" in str(e.value) and "directory" in str(e.value)


def test_stale_part_files_are_removed_at_start(fi, tmp_path):
    data = b"x"
    table = write_table(tmp_path / "t.tsv", [row("A", "a.txt", data, served(tmp_path, "a.txt", data))])
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / ".part-1234-a.txt").write_bytes(b"half")
    fi.main(["--dest", str(dest), "--table", str(table)])
    assert leftovers(dest) == [] and (dest / "a.txt").read_bytes() == data


def test_wrong_size_is_reported_with_the_name(fi, tmp_path):
    data = b"0123456789"
    r = row("Sized", "s.bin", data, served(tmp_path, "s.bin", data))
    r["size_bytes"] = "5"
    table = write_table(tmp_path / "t.tsv", [r])
    with pytest.raises(SystemExit) as e:
        fi.main(["--dest", str(tmp_path / "dest"), "--table", str(table)])
    assert "Sized" in str(e.value) and "size" in str(e.value)
    assert not (tmp_path / "dest" / "s.bin").exists() and leftovers(tmp_path / "dest") == []


# ------------------------------------------------------------------------------- success, selection, URLs
def test_download_lands_at_relpath_and_a_second_run_changes_nothing(fi, tmp_path, capsys):
    data = b"payload" * 1000
    table = write_table(tmp_path / "t.tsv", [row("P", "deep/dir/p.bin", data, served(tmp_path, "p.bin", data))])
    dest = tmp_path / "dest"
    fi.main(["--dest", str(dest), "--table", str(table)])
    target = dest / "deep" / "dir" / "p.bin"
    assert target.read_bytes() == data
    mtime = target.stat().st_mtime_ns
    (tmp_path / "served" / "p.bin").unlink()                  # a second download would now fail
    fi.main(["--dest", str(dest), "--table", str(table)])
    assert target.stat().st_mtime_ns == mtime
    assert "present" in capsys.readouterr().out


def test_only_selects_a_group(fi, tmp_path):
    a, b = b"figure input", b"validation input"
    table = write_table(tmp_path / "t.tsv", [
        row("F", "f.txt", a, served(tmp_path, "f.txt", a), needed_by="figures,fig4"),
        row("R", "r.txt", b, served(tmp_path, "r.txt", b), needed_by="validation"),
    ])
    dest = tmp_path / "dest"
    fi.main(["--dest", str(dest), "--table", str(table), "--only", "figures"])
    assert (dest / "f.txt").exists() and not (dest / "r.txt").exists()
    with pytest.raises(SystemExit) as e:
        fi.main(["--dest", str(dest), "--table", str(table), "--only", "nonsense"])
    assert "nonsense" in str(e.value)


def test_row_without_url_stops_before_any_download(fi, tmp_path):
    data = b"x"
    table = write_table(tmp_path / "t.tsv", [
        row("Has URL", "a.txt", data, served(tmp_path, "a.txt", data)),
        row("No URL yet", "b.txt", data, "<to be filled>"),
    ])
    dest = tmp_path / "dest"
    with pytest.raises(SystemExit) as e:
        fi.main(["--dest", str(dest), "--table", str(table)])
    assert "No URL yet" in str(e.value) and "Has URL" not in str(e.value)
    assert not (dest / "a.txt").exists()


def test_archive_is_verified_then_unpacked_next_to_itself(fi, tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        member = tarfile.TarInfo("hpv_quantification/S1_hpv_quant.csv")
        content = b"cell,umi\nA,3\n"
        member.size = len(content)
        tf.addfile(member, io.BytesIO(content))
    data = buf.getvalue()
    table = write_table(tmp_path / "t.tsv", [row("Quant", "release_inputs/hpv_quantification.tar", data,
                                                 served(tmp_path, "q.tar", data))])
    dest = tmp_path / "dest"
    fi.main(["--dest", str(dest), "--table", str(table)])
    assert (dest / "release_inputs" / "hpv_quantification.tar").is_file()
    assert (dest / "release_inputs" / "hpv_quantification" / "S1_hpv_quant.csv").read_bytes() == content


def test_verified_archive_is_not_unpacked_again_when_its_contents_are_there(fi, tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        member = tarfile.TarInfo("d/f.csv")
        member.size = 3
        tf.addfile(member, io.BytesIO(b"abc"))
    data = buf.getvalue()
    table = write_table(tmp_path / "t.tsv", [row("Q", "x/d.tar", data, served(tmp_path, "d.tar", data))])
    dest = tmp_path / "dest"
    fi.main(["--dest", str(dest), "--table", str(table)])
    (dest / "x" / "d" / "f.csv").write_bytes(b"edited")
    fi.main(["--dest", str(dest), "--table", str(table)])             # present and verified: contents are there, left alone
    assert (dest / "x" / "d" / "f.csv").read_bytes() == b"edited"
    (dest / "x" / "d" / "f.csv").unlink()
    fi.main(["--dest", str(dest), "--table", str(table)])             # a missing member is unpacked again
    assert (dest / "x" / "d" / "f.csv").read_bytes() == b"abc"


def test_archive_member_cannot_leave_the_destination(fi, tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        member = tarfile.TarInfo("../escaped.txt")
        member.size = 1
        tf.addfile(member, io.BytesIO(b"x"))
    data = buf.getvalue()
    table = write_table(tmp_path / "t.tsv", [row("Evil", "evil/e.tar", data, served(tmp_path, "e.tar", data))])
    dest = tmp_path / "dest"
    with pytest.raises(SystemExit):
        fi.main(["--dest", str(dest), "--table", str(table)])
    assert not (tmp_path / "escaped.txt").exists() and not (dest / "evil" / ".." / "escaped.txt").resolve().exists()


def test_relpath_cannot_escape_dest(fi, tmp_path):
    data = b"x"
    table = write_table(tmp_path / "t.tsv", [row("Esc", "../outside.txt", data, served(tmp_path, "o.txt", data))])
    with pytest.raises(SystemExit) as e:
        fi.main(["--dest", str(tmp_path / "dest"), "--table", str(table)])
    assert "Esc" in str(e.value)
    assert not (tmp_path / "outside.txt").exists()


# ------------------------------------------------------------------------------- the committed table
@pytest.fixture(scope="module")
def table_rows():
    with open(TABLE, newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        assert reader.fieldnames == COLUMNS
        return list(reader)


def test_committed_table_is_well_formed(table_rows):
    assert len(table_rows) >= 28          # the 36 read-level Cell Ranger rows of the Numbat panel are not hosted (docs/validation.md)
    for r in table_rows:
        assert re.fullmatch(r"[0-9a-f]{64}", r["sha256"]), r["name"]
        assert r["size_bytes"].isdigit() and int(r["size_bytes"]) > 0, r["name"]
        assert r["url"] == "<to be filled>" or r["url"].startswith(("https://", "http://", "file://")), r["name"]
        rel = Path(r["relpath"])
        assert not rel.is_absolute() and ".." not in rel.parts, r["name"]
        assert r["needed_by"].strip(), r["name"]
    assert len({r["relpath"] for r in table_rows}) == len(table_rows), "duplicate relpath"
    assert len({r["name"] for r in table_rows}) == len(table_rows), "duplicate name"


def test_committed_table_lists_what_the_figures_and_the_validation_read(table_rows):
    rels = {r["relpath"] for r in table_rows}
    need = {
        "code_inputs/celltypist_hnscc_coarse.pkl",                     # CellTypist HNSCC model (downstream step 08)
        "code_inputs/figure_inputs/headneck_tract.png", "code_inputs/figure_inputs/pipeline_steps.png",
        "code_inputs/figure_inputs/non10x_samples.tsv", "code_inputs/figure_inputs/sample_processing_summary.tsv",
        "code_inputs/figure_inputs/genome.fa.fai", "code_inputs/figure_inputs/hpv_genomes.fa",
        "code_inputs/validation_stats/hpv_percell_obs.parquet",
        "code_inputs/validation_stats/scib_metrics.csv",
        "code_inputs/validation_stats/v3_chemistry_per_sample.tsv",
        "code_inputs/validation_stats/v3_concordance_umi_sweep.tsv",
        "code_inputs/hnscc_harmonized_reference.h5ad",
    }
    # what `--only figures` and `--only validation` need besides code_inputs/ and per_sample/: metadata tables, atlas, stage archives
    for tag in ("figures", "validation"):
        tagged = {r["relpath"] for r in table_rows if tag in r["needed_by"].split(",")}
        assert {"metadata/metadata.tsv", "metadata/metadata_master_full.tsv", "metadata/study_summary.tsv",
                "metadata/hpv_expression_concordance.tsv", "atlas/final_atlas.h5ad"} <= tagged, tag
    figures = {r["relpath"] for r in table_rows if "figures" in r["needed_by"].split(",")}
    assert {f"atlas/{s}.tar.xz" for s in ("01_qc", "02_ambient", "03_doublets", "07_cluster")} <= figures
    assert len([r for r in rels if r.startswith("atlas/") and r.endswith(".tar.xz") and "bpcells" not in r]) == 13
    assert len([r for r in rels if r.startswith("per_sample/") and ".tar" in r]) == 13, "one archive of per-sample files per study"
    assert not [r for r in rels if r.endswith(".sif")], "container images are not hosted"
    assert need <= rels, sorted(need - rels)
    groups = {g.strip() for r in table_rows for g in r["needed_by"].split(",")}
    assert {"figures", "validation", "downstream"} <= groups
    assert "figure_cache/hpv_compartment_overlap.parquet" not in rels, "built by figures/extract_hpv_overlap.py, not hosted"


def test_validation_table_of_docs_is_not_a_second_source():
    """docs/validation.md points at the TSV instead of repeating sizes and checksums."""
    text = (REPO_ROOT / "docs" / "validation.md").read_text()
    assert "assets/hosted_inputs.tsv" in text
    assert not re.search(r"\b[0-9a-f]{64}\b", text), "a sha256 is repeated in docs/validation.md"
