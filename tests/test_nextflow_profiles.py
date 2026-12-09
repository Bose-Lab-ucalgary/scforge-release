"""Resolved-configuration tests for the Nextflow profiles.

Exit-code-only parsing is not enough: a `withLabel` block in a profile
replaces (default parser) or merges with (v2 parser) the one in
conf/base.config, which silently changes the resources jobs get. These tests
compare what Nextflow actually resolves, on both config parsers.

Run under Java 17+ (e.g. `module load java/openjdk-23.0.1`).
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PARSERS = [None, "v2"]
PARSER_IDS = ["default-parser", "v2-parser"]
LABELS = ["low_memory", "high_memory", "cellranger", "gpu"]
RESOURCES = ("cpus", "memory", "time")

pytestmark = pytest.mark.skipif(shutil.which("nextflow") is None, reason="nextflow not on PATH")

_LINE = re.compile(r"^process\.(?:'withLabel:(?P<label>\w+)'\.)?(?P<key>\w+) = (?P<value>.*)$")


def _env(parser: str | None) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("NXF_SYNTAX_PARSER", None)
    if parser:
        env["NXF_SYNTAX_PARSER"] = parser
    return env


def flat_config(profile: str, parser: str | None) -> dict[tuple[str | None, str], str]:
    proc = subprocess.run(
        ["nextflow", "config", "-profile", profile, "-flat"],
        cwd=REPO_ROOT, capture_output=True, text=True, env=_env(parser),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = {}
    for line in proc.stdout.splitlines():
        m = _LINE.match(line)
        if m:
            out[(m["label"], m["key"])] = m["value"]
    return out


def resolve(cfg: dict, label: str, key: str) -> str | None:
    """Label-level value if set, else the process-level default."""
    return cfg.get((label, key), cfg.get((None, key)))


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_slurm_profile_keeps_base_resources(parser):
    base = flat_config("local", parser)
    slurm = flat_config("slurm", parser)
    for label in LABELS:
        for key in RESOURCES:
            assert resolve(slurm, label, key) == resolve(base, label, key), (label, key)
    # Literal values for the two labels that carry scheduler settings.
    assert [resolve(slurm, "high_memory", k) for k in RESOURCES] == ["16", "'128 GB'", "'8h'"]
    assert [resolve(slurm, "gpu", k) for k in RESOURCES] == ["16", "'256 GB'", "'12h'"]
    assert resolve(slurm, "high_memory", "queue") == "'cpu_partition'"
    assert resolve(slurm, "gpu", "queue") == "'gpu_partition'"
    assert resolve(slurm, "high_memory", "clusterOptions") is None
    assert resolve(slurm, "gpu", "clusterOptions") == "'--gres=gpu:1'"


# ---------------------------------------------------------------------------
# What SLURM would actually be asked for: #SBATCH headers of real task scripts
# (sbatch/squeue/scancel are replaced by stubs, nothing is submitted).
# ---------------------------------------------------------------------------
MAIN_NF = """\
process HI {
    label 'high_memory'

    output:
    stdout

    script:
    \"\"\"
    echo hi
    \"\"\"
}

process GP {
    label 'gpu'

    output:
    stdout

    script:
    \"\"\"
    echo gp
    \"\"\"
}

workflow {
    HI()
    GP()
}
"""

SITE_CONFIG = """\
profiles {
    site {
        process {
            executor       = 'slurm'
            queue          = 'my_cpu'
            clusterOptions = '--account=acct1'
            withLabel: 'gpu' {
                cpus           = 16
                memory         = '256 GB'
                time           = '12h'
                queue          = 'my_gpu'
                clusterOptions = '--account=acct1 --gres=gpu:1'
            }
        }
    }
}
"""


def sbatch_headers(tmp_path: Path, parser: str | None, extra: list[str], profile: str) -> dict[str, list[str]]:
    proj = tmp_path / "proj"
    shutil.copytree(REPO_ROOT / "conf", proj / "conf")
    shutil.copy(REPO_ROOT / "nextflow.config", proj / "nextflow.config")
    (proj / "main.nf").write_text(MAIN_NF)
    (tmp_path / "site.config").write_text(SITE_CONFIG)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "sbatch": 'echo "Submitted batch job 12345"\n',
        "squeue": "exit 0\n",
        "scancel": "exit 0\n",
    }
    for name, body in stubs.items():
        f = bin_dir / name
        f.write_text("#!/bin/bash\n" + body)
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    env = _env(parser)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    cmd = ["nextflow", "run", "main.nf", "-profile", profile, *[a.replace("@SITE@", str(tmp_path / "site.config")) for a in extra]]
    proc = subprocess.Popen(cmd, cwd=proj, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + 90
        runs: list[Path] = []
        while time.time() < deadline and proc.poll() is None:
            runs = list(proj.glob("work/*/*/.command.run"))
            if len(runs) >= 2:
                break
            time.sleep(0.5)
        runs = list(proj.glob("work/*/*/.command.run"))
        if len(runs) < 2:
            out = proc.stdout.read() if proc.poll() is not None else ""
            pytest.fail(f"expected 2 task scripts, found {len(runs)}\n{out}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
    result = {}
    for run in runs:
        lines = run.read_text().splitlines()
        name = next(l for l in lines if l.startswith("#SBATCH -J")).split()[-1]
        result[name] = [l for l in lines if l.startswith("#SBATCH")]
    return result


def directive(headers: list[str], flag: str) -> str | None:
    for h in headers:
        if h.startswith(f"#SBATCH {flag} "):
            return h[len(f"#SBATCH {flag} "):]
    return None


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_slurm_profile_sbatch_directives(tmp_path, parser):
    h = sbatch_headers(tmp_path, parser, [], "slurm")
    hi, gp = h["nf-HI"], h["nf-GP"]
    assert (directive(hi, "-c"), directive(hi, "--mem"), directive(hi, "-t"), directive(hi, "-p")) == (
        "16", "131072M", "08:00:00", "cpu_partition")
    assert (directive(gp, "-c"), directive(gp, "--mem"), directive(gp, "-t"), directive(gp, "-p")) == (
        "16", "262144M", "12:00:00", "gpu_partition")
    assert "#SBATCH --gres=gpu:1" in gp
    assert not any("--gres" in x for x in hi)


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_site_profile_via_dash_c_applies_on_both_parsers(tmp_path, parser):
    """The documented site.config recipe: own profile + -c; account on all jobs, gres on GPU only."""
    h = sbatch_headers(tmp_path, parser, ["-c", "@SITE@"], "site")
    hi, gp = h["nf-HI"], h["nf-GP"]
    # Resources still come from base.config, queues/options from the site profile.
    assert (directive(hi, "-c"), directive(hi, "--mem"), directive(hi, "-t"), directive(hi, "-p")) == (
        "16", "131072M", "08:00:00", "my_cpu")
    assert "#SBATCH --account=acct1" in hi
    assert not any("--gres" in x for x in hi)
    assert (directive(gp, "-c"), directive(gp, "--mem"), directive(gp, "-t"), directive(gp, "-p")) == (
        "16", "262144M", "12:00:00", "my_gpu")
    assert "#SBATCH --account=acct1 --gres=gpu:1" in gp


@pytest.mark.parametrize("parser", PARSERS, ids=PARSER_IDS)
def test_hdf5_file_locking_is_off_for_every_task(parser):
    """Several steps read consensus.h5ad concurrently, and some shared file systems refuse the HDF5 lock: file locking is off for every task."""
    proc = subprocess.run(["nextflow", "config", "-profile", "local", "-flat"], cwd=REPO_ROOT, capture_output=True, text=True, env=_env(parser))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "env.HDF5_USE_FILE_LOCKING = 'FALSE'" in proc.stdout
