"""Repository hygiene gate.

Keeps site-specific identifiers, data and binaries out of the repository.
Extend the constants below rather than weakening the tests.

All scans read the git INDEX (what is staged or committed), never the working
tree, so symlinks and untracked or ignored files cannot hide anything.
Stage new files (`git add`) before running the suite.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
THIS_FILE = "tests/test_repo_hygiene.py"

# Substrings that must not appear in any tracked file (matched case-insensitively).
FORBIDDEN_PATTERNS: list[str] = [
    "/work/",
    "/home/",
    "/project/",
    "/scratch/",
    "bose_lab",
    "tahsin",
    "rahit",
    "ucalgary.ca",
    "cpu2023",
    "bigmem",
    "gpu-a100",
    "otterland",
    "arbutus",
]

# SLURM account strings (regexes, searched per file, MULTILINE).
ACCOUNT_REGEXES: list[str] = [
    r"(?i:--account\b)",
    r"#SBATCH[ \t]+-A\b",
    r"\bsbatch\b[^\n]*[ \t]-A\b",
    r"clusterOptions[^\n]*['\" \t]-A\b",
    r"SLURM_ACCOUNT",
]

# Scheduler partition names: allowed anywhere in the SLURM example config only.
PARTITION_PATTERNS: set[str] = {"cpu2023", "bigmem", "gpu-a100"}
SLURM_EXAMPLE = "conf/slurm.example.config"
# Files that may contain SLURM account strings (the example config documents the
# option; the profile test deliberately feeds one through Nextflow).
ACCOUNT_ALLOWED = {SLURM_EXAMPLE, "tests/test_nextflow_profiles.py"}

# Per-file pattern exemptions (author list lives in CITATION.cff).
PATTERN_EXEMPTIONS: dict[str, set[str]] = {
    "CITATION.cff": {"tahsin", "rahit"},
}

BINARY_SUFFIXES: set[str] = {
    ".h5ad",
    ".rds",
    ".pkl",
    ".sif",
    ".parquet",
    ".h5",
    ".bam",
    ".bai",
    ".png",
    ".pdf",
    ".svg",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".eps",
    ".fa",
    ".fasta",
    ".fastq",
    ".fq",
    ".mtx",
    ".npz",
    ".loom",
    ".rda",
    ".RData",
    ".xlsx",
}
_BINARY_LOWER = {s.lower() for s in BINARY_SUFFIXES}
COMPRESSION_SUFFIXES = {".gz", ".bz2", ".xz", ".zst"}

MAX_BYTES = 100 * 1024
SIZE_EXEMPT = {"uv.lock"}
# Small SVG vector figures are allowed under this folder only.
SVG_DIR = "figures/assets/"
# Small FASTA test fixtures are allowed under tests/**/fixtures/ only.
FASTA_SUFFIXES = {".fa", ".fasta"}


# ---------------------------------------------------------------------------
# Index access
# ---------------------------------------------------------------------------
def _git(repo: Path, *args: str, text: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=text
    )


def index_entries(repo: Path) -> list[tuple[str, str, str]]:
    """Return (mode, sha, path) for every entry in the git index."""
    out = _git(repo, "ls-files", "-s", "-z").stdout
    entries = []
    for rec in out.split("\0"):
        if not rec:
            continue
        meta, path = rec.split("\t", 1)
        mode, sha, _stage = meta.split()
        entries.append((mode, sha, path))
    return entries


def blob(repo: Path, sha: str) -> bytes:
    return _git(repo, "cat-file", "blob", sha, text=False).stdout


# ---------------------------------------------------------------------------
# Scans (each returns a list of offender strings)
# ---------------------------------------------------------------------------
def scan_links(repo: Path) -> list[str]:
    """Tracked symlinks (120000) and submodules (160000) are never allowed."""
    offenders = []
    for mode, sha, path in index_entries(repo):
        if mode == "120000":
            target = blob(repo, sha).decode("utf-8", errors="replace")
            offenders.append(f"{path}: tracked symlink -> {target}")
        elif mode == "160000":
            offenders.append(f"{path}: tracked submodule")
    return offenders


def scan_site_strings(repo: Path) -> list[str]:
    offenders = []
    for mode, sha, path in index_entries(repo):
        if path == THIS_FILE or mode in {"120000", "160000"}:
            continue
        text = blob(repo, sha).decode("utf-8", errors="ignore")
        lowered = text.lower()
        exempt = PATTERN_EXEMPTIONS.get(path, set())
        is_example = path == SLURM_EXAMPLE
        for pat in FORBIDDEN_PATTERNS:
            if pat in exempt or (is_example and pat in PARTITION_PATTERNS):
                continue
            if pat.lower() in lowered:
                offenders.append(f"{path}: {pat!r}")
        if path not in ACCOUNT_ALLOWED:
            for rx in ACCOUNT_REGEXES:
                if re.search(rx, text, flags=re.MULTILINE):
                    offenders.append(f"{path}: SLURM account string {rx!r}")
    return offenders


def _binary_suffix(name: str) -> str | None:
    """Matching forbidden suffix of a file name, looking through .gz/.bz2/...

    `reads.fastq.gz` -> `.fastq`; `a.v1.mtx.gz` -> `.mtx`; `x.svg` -> `.svg`.
    """
    suffixes = [s.lower() for s in PurePosixPath(name).suffixes]
    while suffixes and suffixes[-1] in COMPRESSION_SUFFIXES:
        suffixes.pop()
    if suffixes and suffixes[-1] in _BINARY_LOWER:
        return suffixes[-1]
    return None


def scan_binaries(repo: Path) -> list[str]:
    offenders = []
    for mode, sha, path in index_entries(repo):
        if mode in {"120000", "160000"}:
            continue
        name = PurePosixPath(path).name
        size = len(blob(repo, sha))
        suffix = _binary_suffix(name)
        small = size <= MAX_BYTES
        if suffix is not None:
            parts = PurePosixPath(path).parts
            svg_ok = (
                suffix == ".svg"
                and path.startswith(SVG_DIR)
                and name.lower().endswith(".svg")
                and small
            )
            fasta_ok = (
                suffix in FASTA_SUFFIXES
                and name.lower().endswith(suffix)  # plain .fa/.fasta, not .fa.gz
                and parts[0] == "tests"
                and "fixtures" in parts[1:-1]
                and small
            )
            if not (svg_ok or fasta_ok):
                offenders.append(f"{path}: forbidden suffix {suffix}")
        if not small and path not in SIZE_EXEMPT:
            offenders.append(f"{path}: {size} bytes > {MAX_BYTES}")
    return offenders


# ---------------------------------------------------------------------------
# Tests on this repository
# ---------------------------------------------------------------------------
def test_no_tracked_symlinks():
    offenders = scan_links(REPO_ROOT)
    assert not offenders, "symlinks/submodules tracked:\n" + "\n".join(offenders)


def test_no_site_paths():
    offenders = scan_site_strings(REPO_ROOT)
    assert not offenders, "site-specific strings in tracked files:\n" + "\n".join(offenders)


def test_no_binaries():
    offenders = scan_binaries(REPO_ROOT)
    assert not offenders, "data/binary files tracked:\n" + "\n".join(offenders)


needs_nextflow = pytest.mark.skipif(
    shutil.which("nextflow") is None, reason="nextflow not on PATH"
)


def nextflow_config(profile: str, parser: str | None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.pop("NXF_SYNTAX_PARSER", None)
    if parser:
        env["NXF_SYNTAX_PARSER"] = parser
    return subprocess.run(
        ["nextflow", "config", "-profile", profile],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )


@needs_nextflow
@pytest.mark.parametrize("parser", [None, "v2"], ids=["default-parser", "v2-parser"])
def test_local_profile_has_no_slurm(parser):
    proc = nextflow_config("local", parser)
    assert proc.returncode == 0, f"nextflow config failed:\n{proc.stdout}\n{proc.stderr}"
    assert "params" in proc.stdout, "nextflow config printed no params"
    assert "clusterOptions" not in proc.stdout
    assert "queue" not in proc.stdout


@needs_nextflow
@pytest.mark.parametrize("parser", [None, "v2"], ids=["default-parser", "v2-parser"])
@pytest.mark.parametrize("profile", ["local,test", "slurm", "apptainer"])
def test_every_profile_parses_on_fresh_clone(profile, parser):
    """Profiles must parse using only tracked files (no git-ignored includes)."""
    proc = nextflow_config(profile, parser)
    assert proc.returncode == 0, f"nextflow config failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# Container definitions
# ---------------------------------------------------------------------------
def _tracked(repo: Path) -> dict[str, str]:
    """path -> text of every tracked text file (index content)."""
    return {
        path: blob(repo, sha).decode("utf-8", errors="ignore")
        for mode, sha, path in index_entries(repo)
        if mode not in {"120000", "160000"}
    }


def sif_params(config_text: str) -> list[str]:
    """Names of the `*_sif` parameters set in a nextflow.config."""
    return re.findall(r"^\s*(\w+_sif)\s*=", config_text, flags=re.MULTILINE)


def image_name(param: str) -> str:
    """`downstream_cellbender_sif` -> `cellbender`; `downstream_seurat_sif` -> `seurat`."""
    return re.sub(r"^downstream_", "", re.sub(r"_sif$", "", param))


def test_every_container_has_def():
    """Each `*_sif` parameter of nextflow.config has a recipe in containers/, and no recipe is orphaned."""
    files = _tracked(REPO_ROOT)
    params = sif_params(files["nextflow.config"])
    assert params, "nextflow.config declares no *_sif parameter"
    wanted = {image_name(p) for p in params}
    present = {
        PurePosixPath(path).stem
        for path in files
        if path.startswith("containers/") and path.endswith(".def")
    }
    assert wanted - present == set(), f"*_sif parameters without containers/<name>.def: {sorted(wanted - present)}"
    assert present - wanted == set(), f"containers/*.def without a *_sif parameter: {sorted(present - wanted)}"


def test_container_defs_are_buildable_recipes_and_documented():
    files = _tracked(REPO_ROOT)
    readme = files.get("containers/README.md", "")
    assert readme, "containers/README.md is missing"
    for path, text in files.items():
        if not (path.startswith("containers/") and path.endswith(".def")):
            continue
        assert re.search(r"(?im)^bootstrap:\s*\S+", text), f"{path}: no Bootstrap line"
        assert re.search(r"(?im)^from:\s*\S+", text), f"{path}: no From line"
        assert not re.search(r"(?im)^bootstrap:\s*localimage", text), f"{path}: must not build on a local image"
        name = PurePosixPath(path).stem
        assert f"{name}.def" in readme, f"containers/README.md does not mention {name}.def"
        assert f"apptainer build" in readme


def test_image_parameters_resolve_from_one_containers_directory():
    """One `containers_dir` parameter; the *_sif parameters are unset by default, so the image is <containers_dir>/<name>.sif."""
    text = _tracked(REPO_ROOT)["nextflow.config"]
    assert re.search(r"^\s*containers_dir\s*=\s*null\b", text, flags=re.MULTILINE), "params.containers_dir is not defined"
    for param in sif_params(text):
        assert re.search(rf"^\s*{param}\s*=\s*null\b", text, flags=re.MULTILINE), f"{param} must default to null"


# ---------------------------------------------------------------------------
# Regression tests: the scans must catch what they claim to catch
# ---------------------------------------------------------------------------
def make_repo(root: Path, files: dict[str, bytes | str], links: dict[str, str] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q")
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
    for rel, target in (links or {}).items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, path)
    _git(root, "add", "-A", "-f")
    return root


def test_scan_links_flags_dangling_and_internal_symlinks(tmp_path):
    repo = make_repo(
        tmp_path / "r",
        {"ok.txt": "fine\n"},
        links={"data_link": "/work/lab/atlas.h5ad", "inner": "ok.txt"},
    )
    flagged = " ".join(scan_links(repo))
    assert "data_link" in flagged and "/work/lab/atlas.h5ad" in flagged
    assert "inner" in flagged
    # The other scans must not crash on (or follow) links.
    scan_site_strings(repo)
    scan_binaries(repo)


def test_site_strings_scans_staged_content_not_links(tmp_path):
    repo = make_repo(tmp_path / "r", {"a.txt": "see /scratch/x and /project/y\n"})
    flagged = " ".join(scan_site_strings(repo))
    assert "'/scratch/'" in flagged and "'/project/'" in flagged


def test_username_flagged_except_in_citation(tmp_path):
    repo = make_repo(
        tmp_path / "r",
        {"notes.md": "user rahit ran this\n", "CITATION.cff": "family-names: Rahit\nTahsin\n"},
    )
    flagged = scan_site_strings(repo)
    assert any(f.startswith("notes.md") and "rahit" in f for f in flagged)
    assert not any(f.startswith("CITATION.cff") for f in flagged)


@pytest.mark.parametrize(
    "text",
    ["#SBATCH -A foo\n", "#SBATCH --account=foo\n", "sbatch -A foo run.sh\n",
     "clusterOptions = '-A foo'\n", "export SLURM_ACCOUNT=foo\n", "--ACCOUNT bar\n"],
)
def test_slurm_account_flagged_outside_example(tmp_path, text):
    repo = make_repo(tmp_path / "r", {"run.sh": text, SLURM_EXAMPLE: text})
    flagged = scan_site_strings(repo)
    assert any(f.startswith("run.sh") and "account" in f for f in flagged)
    assert not any(f.startswith(SLURM_EXAMPLE) for f in flagged)


def test_partition_names_only_allowed_in_example(tmp_path):
    repo = make_repo(
        tmp_path / "r",
        {"a.txt": "queue gpu-a100\n", SLURM_EXAMPLE: "queue = 'gpu-a100'\n"},
    )
    flagged = scan_site_strings(repo)
    assert any(f.startswith("a.txt") for f in flagged)
    assert not any(f.startswith(SLURM_EXAMPLE) for f in flagged)


@pytest.mark.parametrize(
    "name",
    ["reads.fastq.gz", "reads.fq", "a.v1.mtx.gz", "genome.fa.gz", "x.fasta", "x.fa",
     "m.RData", "tbl.xlsx", "img.JPG", "img.jpeg", "s.tif", "s.TIFF", "f.eps",
     "c.npz", "c.loom", "c.rda", "p.h5ad", "p.pkl", "pic.png", "doc.pdf", "v.svg"],
)
def test_binary_suffixes_flagged(tmp_path, name):
    repo = make_repo(tmp_path / "r", {name: "x\n"})
    assert scan_binaries(repo), f"{name} was not flagged"


def test_fasta_fixture_allowance_is_narrow(tmp_path):
    repo = make_repo(
        tmp_path / "r",
        {
            "tests/unit/fixtures/tiny.fa": ">a\nACGT\n",
            "tests/unit/fixtures/tiny.fasta": ">a\nACGT\n",
            "tests/unit/fixtures/tiny.fa.gz": "x\n",
            "tests/unit/fixtures/big.fa": ">a\n" + "A" * (MAX_BYTES + 1),
            "tests/unit/tiny.fa": ">a\nACGT\n",
            "data/tiny.fa": ">a\nACGT\n",
        },
    )
    flagged = " ".join(scan_binaries(repo))
    assert "tests/unit/fixtures/tiny.fa:" not in flagged
    assert "tests/unit/fixtures/tiny.fasta:" not in flagged
    assert "tests/unit/fixtures/tiny.fa.gz" in flagged
    assert "tests/unit/fixtures/big.fa" in flagged
    assert "tests/unit/tiny.fa:" in flagged
    assert "data/tiny.fa:" in flagged


def test_svg_allowed_only_small_under_figures_assets(tmp_path):
    repo = make_repo(
        tmp_path / "r",
        {
            "figures/assets/ok.svg": "<svg/>",
            "figures/assets/big.svg": "<svg>" + "a" * (MAX_BYTES + 1) + "</svg>",
            "other/bad.svg": "<svg/>",
        },
    )
    flagged = " ".join(scan_binaries(repo))
    assert "figures/assets/ok.svg" not in flagged
    assert "figures/assets/big.svg" in flagged
    assert "other/bad.svg" in flagged


def test_oversize_flagged_but_uv_lock_exempt(tmp_path):
    big = "a" * (MAX_BYTES + 1)
    repo = make_repo(tmp_path / "r", {"big.txt": big, "uv.lock": big})
    flagged = " ".join(scan_binaries(repo))
    assert "big.txt" in flagged and "uv.lock" not in flagged
