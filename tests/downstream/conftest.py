"""Shared test fixtures + the effect-level / heavy-dep gating harness.

Purpose: a downstream E2E can go green while stages are silent no-ops (ambient not
run, scANVI absent, bio-score a constant) when tests use synthetic data + mocks and
assert "ran / file exists" rather than EFFECT, and missing heavy deps are skipped
(so green could mean "skipped"). This harness adds two guards:

  * `@pytest.mark.effect` real-run tests read an ACTUAL completed run dir
    (`SCFORGE_DOWNSTREAM_RUN`) and assert produced-state == configured-method.
    Skipped (not failed) when no run dir is provided, so unit CI stays fast.
  * `@pytest.mark.heavydep` tests skip when the dep is absent — UNLESS
    `SCFORGE_REQUIRE_HEAVYDEPS=1`, which turns absence into a hard failure so a
    validation run can never be "green" by silently skipping scvi/scib/popv.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

# The bin/ scripts import `scforge`; tests that run them as subprocesses need the repository on PYTHONPATH
# (the workflow sets it the same way).
_REPO = str(Path(__file__).resolve().parents[2])
os.environ["PYTHONPATH"] = _REPO + os.pathsep + os.environ.get("PYTHONPATH", "")

_HEAVY_DEPS = {
    "scvi": "scvi-tools",
    "scib": "scib",
    "popv": "popv",
    "cellbender": "cellbender",
    "scrublet": "scrublet",
}


def _have(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def pytest_collection_modifyitems(config, items):
    """Enforce heavydep policy: skip if absent (normal), hard-fail the whole
    session if SCFORGE_REQUIRE_HEAVYDEPS=1 — so a validation run can never be
    'green' by silently skipping scvi/scib/popv/cellbender."""
    require = os.environ.get("SCFORGE_REQUIRE_HEAVYDEPS") == "1"
    missing_report: list[tuple[str, list[str]]] = []
    for item in items:
        mark = item.get_closest_marker("heavydep")
        if mark is None:
            continue
        # which dep(s) this test needs — from marker args, else infer from nodeid
        needed = list(mark.args) or [d for d in _HEAVY_DEPS if d in item.nodeid.lower()]
        missing = [d for d in needed if not _have(d)]
        if not missing:
            continue
        if require:
            missing_report.append((item.nodeid, missing))
        else:
            item.add_marker(pytest.mark.skip(reason=f"heavy dep(s) missing: {missing}"))
    if require and missing_report:
        lines = "\n".join(f"  {nid}: missing {m}" for nid, m in missing_report)
        raise pytest.UsageError(
            "SCFORGE_REQUIRE_HEAVYDEPS=1 but heavy deps are missing — refusing to "
            f"report green on a partial run:\n{lines}"
        )


@pytest.fixture(scope="session")
def downstream_run() -> Path:
    """Path to a COMPLETED downstream run dir for @pytest.mark.effect real-run tests.

    Set SCFORGE_DOWNSTREAM_RUN=/path/to/run. The dir must contain the per-stage
    output subdirs (01_qc/, 02_ambient/, ...). Effect tests that need it are
    skipped when it is unset (keeps fast unit CI green) — they only assert when a
    real run is supplied (Validation Layer 2).
    """
    p = os.environ.get("SCFORGE_DOWNSTREAM_RUN")
    if not p:
        pytest.skip("SCFORGE_DOWNSTREAM_RUN not set (real-run effect test)")
    path = Path(p)
    if not path.is_dir():
        pytest.fail(f"SCFORGE_DOWNSTREAM_RUN={p} is not a directory")
    return path


@pytest.fixture(scope="session")
def require_heavydeps() -> bool:
    return os.environ.get("SCFORGE_REQUIRE_HEAVYDEPS") == "1"
