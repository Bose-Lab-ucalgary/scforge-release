"""docs/validation.md lists the validation outputs; every listed file is written by the script the table names, and the
list of files the figures read is a subset of it; the hosted inputs are rows of assets/hosted_inputs.tsv."""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOC = REPO / "docs" / "validation.md"
VAL = REPO / "validation"


def section(text: str, heading: str) -> str:
    m = re.search(rf"^#{{2,3}} {re.escape(heading)}\n(.*?)(?=^#{{2,3}} |\Z)", text, re.S | re.M)
    assert m, f"no '## {heading}' section in docs/validation.md"
    return m.group(1)


def rows(block: str):
    for line in block.splitlines():
        if line.startswith("|") and not re.match(r"^\|[\s:|-]+\|$", line):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells and not cells[0].lower().startswith(("script", "file", "input")):
                yield cells


def ticks(cell: str) -> list[str]:
    return re.findall(r"`([^`]+)`", cell)


def literal(name: str) -> str:
    """The part of a listed name that must appear in the script source (a placeholder like <sample> is not a literal)."""
    return name.split("/")[-1].replace("<sample>", "")


def test_every_listed_output_is_written_by_the_script_that_the_table_names():
    block = section(DOC.read_text(), "Outputs")
    listed = []
    for cells in rows(block):
        scripts, files = ticks(cells[0]), ticks(cells[1])
        assert len(scripts) == 1 and (VAL / scripts[0]).is_file(), f"row names no script of validation/: {cells[0]}"
        src = (VAL / scripts[0]).read_text()
        assert files, f"row lists no file: {cells}"
        for f in files:
            assert literal(f) in src, f"{f} is listed for {scripts[0]} but its name is not in the script"
            listed.append(f)
    assert len(listed) == len(set(listed)), "a file is listed twice"
    assert len(listed) >= 30, listed


def test_every_script_of_the_directory_appears_in_the_outputs_table():
    block = section(DOC.read_text(), "Outputs")
    named = {s for cells in rows(block) for s in ticks(cells[0])}
    scripts = {p.name for p in VAL.glob("*.py")}
    assert scripts - named == set(), f"scripts without a row in the outputs table: {sorted(scripts - named)}"


def test_the_files_the_figures_read_are_listed_outputs():
    text = DOC.read_text()
    listed = {f for cells in rows(section(text, "Outputs")) for f in ticks(cells[1])}
    read = [f for cells in rows(section(text, "Files the figures read")) for f in ticks(cells[0])]
    assert read, "no files in the figures table"
    missing = [f for f in read if f not in listed]
    assert missing == [], f"read by a figure but not a listed output: {missing}"


def test_hosted_inputs_are_listed_once_in_the_tsv_with_a_size_and_a_sha256():
    """The hosted inputs of the validation are rows of assets/hosted_inputs.tsv (the one list); docs/validation.md names them."""
    import csv

    with open(REPO / "assets" / "hosted_inputs.tsv", newline="") as fh:
        rows_ = [r for r in csv.DictReader(fh, delimiter="\t") if "validation" in r["needed_by"].split(",")]
    rels = {r["relpath"] for r in rows_}
    for r in rows_:
        assert re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) and r["size_bytes"].isdigit(), r["name"]
    # the inputs the doc names: reference, image, per-sample Numbat outputs
    assert "code_inputs/hnscc_harmonized_reference.h5ad" in rels and not [r for r in rels if r.endswith(".sif")]
    samples = (REPO / "assets" / "numbat_validation_samples.txt").read_text().split()
    assert len(samples) == 12
    for s in samples:
        assert f"code_inputs/numbat_out/{s}.cnv.h5ad" in rels, s
    # the read-level Cell Ranger files of the panel are NOT hosted (regenerated with workflows/upstream.nf, docs/validation.md)
    assert not [r for r in rels if r.startswith("cellranger/") or r.endswith((".bam", ".bai"))]
    text = DOC.read_text()
    assert "assets/hosted_inputs.tsv" in text and not re.search(r"\b[0-9a-f]{64}\b", text)
    block = section(text, "Hosted inputs")
    assert sum(1 for _ in rows(block)) >= 3
