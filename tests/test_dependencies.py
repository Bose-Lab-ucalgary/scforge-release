"""pyproject.toml declares exactly what the kept Python imports.

An import scan of the tracked Python files (git index) against the declared dependencies, so that a new
import cannot go undeclared and a removed one cannot linger. Heavy packages are never imported here.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

#: directories whose Python is scanned
SCANNED = ("bin/", "scforge/", "metadata/", "release/", "validation/", "figures/", "scripts/", "tests/")

#: import name -> distribution name, where they differ
IMPORT_TO_DIST = {
    "sklearn": "scikit-learn",
    "igraph": "python-igraph",
    "faiss": "faiss-cpu",
    "umap": "umap-learn",
    "scvi": "scvi-tools",
    "skmisc": "scikit-misc",
    "PIL": "pillow",
    "Bio": "biopython",
}

#: imported only inside try/except or inside a container: not declared on purpose
NOT_DECLARED = {
    "cellbender",  # runs inside the CellBender image; bin/02_ambient_rna.py falls back to scanpy's reader
    "scib",  # optional fallback of scib-metrics (bin/06_integration_eval.py, validation/v2_scib.py)
}

#: declared although nothing imports it by name: why
USED_WITHOUT_IMPORT = {
    "scikit-misc": "scanpy's seurat_v3 highly-variable-gene flavour (bin/04_normalize_hvg.py) needs skmisc",
    "kaleido": "plotly's write_image (bin/09_consensus.py) needs it",
    "pyarrow": "pandas to_parquet / read_parquet (validation/*.py) needs it",
}


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def declared() -> set[str]:
    cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    names = set()
    for spec in cfg["project"]["dependencies"]:
        names.add(norm(re.split(r"[<>=!~\[; ]", spec.strip(), maxsplit=1)[0]))
    return names


def extras_and_dev() -> set[str]:
    cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    specs = [s for group in cfg["project"].get("optional-dependencies", {}).values() for s in group]
    specs += [s for group in cfg.get("dependency-groups", {}).values() for s in group]
    return {norm(re.split(r"[<>=!~\[; ]", s.strip(), maxsplit=1)[0]) for s in specs}


def tracked_python() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z", "*.py"], cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    return [REPO_ROOT / p for p in out.stdout.split("\0") if p.startswith(SCANNED)]


def third_party_imports() -> dict[str, set[str]]:
    """top-level module -> files importing it (stdlib and the repository's own modules left out)."""
    files = tracked_python()
    local = {"scforge", "conftest"} | {p.stem for p in files}
    found: dict[str, set[str]] = {}
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module]
            else:
                continue
            for mod in mods:
                top = mod.split(".")[0]
                if top not in sys.stdlib_module_names and top not in local:
                    found.setdefault(top, set()).add(str(path.relative_to(REPO_ROOT)))
    return found


def test_no_script_shadows_a_dependency():
    """Every tracked .py stem counts as a local module in the scan; none may hide an import of a real package."""
    names = {norm(n) for n in declared() | extras_and_dev()} | {norm(m) for m in IMPORT_TO_DIST} | {norm(m) for m in NOT_DECLARED}
    shadowing = sorted({p.stem for p in tracked_python() if norm(p.stem) in names})
    assert not shadowing, f"scripts named like a package they could shadow in the import scan: {shadowing}"


def test_scan_sees_the_code():
    assert len(tracked_python()) > 50 and "scanpy" in third_party_imports()


def _allowed_for(path: str) -> set[str]:
    """Core code may import only the declared dependencies; figures/ may also use the extras, tests/ also the dev group."""
    cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    extras = {norm(re.split(r"[<>=!~\[; ]", s.strip(), maxsplit=1)[0])
              for group in cfg["project"].get("optional-dependencies", {}).values() for s in group}
    if path.startswith("figures/"):
        return declared() | extras
    if path.startswith("tests/"):
        return extras_and_dev() | declared()
    return declared()


def test_every_import_is_declared():
    missing = {}
    for mod, files in third_party_imports().items():
        if mod in NOT_DECLARED:
            continue
        dist = norm(IMPORT_TO_DIST.get(mod, mod))
        bad = sorted(f for f in files if dist not in _allowed_for(f))
        if bad:
            missing[mod] = bad[:2]
    assert not missing, f"imported without being declared for that code (core: dependencies; figures/: also the extras): {missing}"


def test_core_code_does_not_import_an_extra():
    extras_only = extras_and_dev() - declared()
    leaking = {mod: sorted(f for f in files if not f.startswith(("figures/", "tests/")))[:2]
               for mod, files in third_party_imports().items()
               if norm(IMPORT_TO_DIST.get(mod, mod)) in extras_only and any(not f.startswith(("figures/", "tests/")) for f in files)}
    assert not leaking, f"core code imports a package that only an extra or the dev group provides: {leaking}"


def test_no_dependency_is_unused():
    imported = {norm(IMPORT_TO_DIST.get(m, m)) for m in third_party_imports()}
    unused = sorted(d for d in declared() - imported if d not in USED_WITHOUT_IMPORT)
    assert not unused, f"declared in pyproject.toml but imported nowhere: {unused}"


def test_optional_imports_are_not_declared():
    assert not (NOT_DECLARED & {norm(m) for m in declared()})
