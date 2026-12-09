"""figures/render.sh: argument handling and the preflight of the environment (dry runs only)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RENDER = REPO / "figures" / "render.sh"
BASE = {"HNSCOPE_RELEASE_DIR": "/r", "HNSCOPE_INPUTS_DIR": "/i", "HNSCOPE_CACHE_DIR": "/c", "HNSCOPE_OUT_DIR": "/o"}


def _run(*args, env=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("HNSCOPE_", "SBATCH"))}
    e.update(env or {})
    return subprocess.run(["bash", str(RENDER), *args], capture_output=True, text=True, env=e)


def test_the_script_parses_as_bash():
    assert subprocess.run(["bash", "-n", str(RENDER)]).returncode == 0


def test_a_missing_required_variable_is_named():
    r = _run("--dry-run", "fig3", env={k: v for k, v in BASE.items() if k != "HNSCOPE_CACHE_DIR"})
    assert r.returncode == 2 and "HNSCOPE_CACHE_DIR" in r.stderr


def test_every_step_needs_only_the_four_directories():
    r = _run("--dry-run", "everything", env=BASE)
    assert r.returncode == 0 and "compute_hpv_identity.py" in r.stdout and "fig1_pipeline.py" in r.stdout


def test_sbatch_dry_run_chains_the_cache_steps_before_the_figures():
    r = _run("--dry-run", "--sbatch", "cache", "fig3", env=BASE)
    assert r.returncode == 0
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("sbatch")]
    assert lines[-1].count("--dependency=afterok:DRYRUN_compute_hpv_identity") == 1 and "fig3_atlas.py" in lines[-1]
