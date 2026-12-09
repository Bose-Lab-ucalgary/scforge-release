"""validation/run_validation.sh: one launcher for every validation step, locally or as SLURM jobs.

Run with --dry-run: the commands it would execute are printed, nothing is run or submitted.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
LAUNCHER = REPO / "validation" / "run_validation.sh"

STEP_SCRIPT = {
    "consensus_tiers": "v1_consensus_tiers.py", "immune_subtypes": "v1_immune_subtypes.py", "marker_auroc": "v2_marker_auroc.py",
    "per_study": "v2_per_study.py", "loso": "v2_loso.py", "puram_transfer": "v2_puram_transfer.py", "scib": "v2_scib.py",
    "concordance": "v3_concordance.py", "percell_tag": "v3_percell_tag.py", "gsa_recheck": "v3_gsa_recheck.py",
    "tme_contrast": "v3_tme_contrast.py", "chemistry": "v3_chemistry.py", "strain": "v3_strain_pc.py", "tropism": "v3_tropism.py",
    "numbat": "numbat_12.py", "append": "append_validation_obs.py", "report": "build_validation_report.py",
}


def run(*args, env=None, ok=0):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("HNSCOPE_", "SCFORGE_", "SBATCH", "PYTHON"))}
    e.update(env or {})
    r = subprocess.run(["bash", str(LAUNCHER), *args], capture_output=True, text=True, env=e)
    assert r.returncode == ok, r.stdout[-800:] + r.stderr[-800:]
    return r


def test_every_step_maps_to_an_existing_script():
    for step, script in STEP_SCRIPT.items():
        assert (REPO / "validation" / script).is_file(), script
        r = run("--dry-run", step, env={"SCFORGE_NUMBAT_SIF": "x.sif"})
        assert script in r.stdout, (step, r.stdout)


def test_the_launcher_covers_every_script_of_the_directory():
    scripts = {p.name for p in (REPO / "validation").glob("*.py")}
    assert scripts == set(STEP_SCRIPT.values())


def test_local_dry_run_prints_the_python_command_with_the_repository_on_the_path():
    r = run("--dry-run", "concordance", env={"PYTHON": "py3"})
    line = next(ln for ln in r.stdout.splitlines() if "v3_concordance.py" in ln)
    assert line.startswith("py3 ") or " py3 " in line
    assert f"PYTHONPATH={REPO}" in r.stdout or str(REPO) in r.stdout


def test_extra_arguments_are_passed_after_a_double_dash():
    r = run("--dry-run", "concordance", "--", "--meta-dir", "/m", "--atlas", "/a.h5ad")
    line = next(ln for ln in r.stdout.splitlines() if "v3_concordance.py" in ln)
    assert line.endswith("--meta-dir /m --atlas /a.h5ad")


def test_groups_expand_in_dependency_order():
    r = run("--dry-run", "annotation")
    order = [m for ln in r.stdout.splitlines() for m in re.findall(r"validation/(v\d_\w+)\.py", ln)]
    assert order == ["v1_consensus_tiers", "v1_immune_subtypes", "v2_marker_auroc", "v2_per_study", "v2_loso", "v2_puram_transfer", "v2_scib"]
    r = run("--dry-run", "hpv")
    order = [m for ln in r.stdout.splitlines() for m in re.findall(r"validation/(v\d_\w+)\.py", ln)]
    assert order == ["v3_concordance", "v3_percell_tag", "v3_gsa_recheck", "v3_tme_contrast", "v3_chemistry", "v3_strain_pc"]


def test_all_leaves_out_the_numbat_panel_and_what_depends_on_it():
    r = run("--dry-run", "all")
    assert "numbat_12" not in r.stdout and "v3_tropism" not in r.stdout and "append_validation_obs" not in r.stdout
    assert "build_validation_report" in r.stdout and r.stdout.index("build_validation_report") > r.stdout.index("v3_strain_pc")


def test_unknown_step_is_refused_with_the_list():
    r = run("--dry-run", "nonsense", ok=2)
    assert "unknown step" in r.stderr and "consensus_tiers" in r.stderr


def test_sbatch_dry_run_chains_steps_and_takes_site_options_from_the_environment():
    r = run("--dry-run", "--sbatch", "loso", "scib", env={"SBATCH_ARGS": "--partition=PART"})
    jobs = [ln for ln in r.stdout.splitlines() if ln.startswith("sbatch")]
    assert len(jobs) == 2
    assert "--partition=PART" in jobs[0] and "--mem=360G" in jobs[0] and "--cpus-per-task=16" in jobs[0] and "--time=" in jobs[0]
    assert "--dependency" not in jobs[0] and "--dependency=afterany:dry-loso" in jobs[1]
    assert "v2_loso.py" in jobs[0] and "v2_scib.py" in jobs[1]
    assert "--output=" in jobs[0] and "%j" in jobs[0]


def test_numbat_is_an_array_of_the_panel_and_needs_the_image():
    r = run("--dry-run", "--sbatch", "numbat", env={"SCFORGE_NUMBAT_SIF": "/img/numbat.sif"})
    job = next(ln for ln in r.stdout.splitlines() if ln.startswith("sbatch"))
    assert "--array=1-12%3" in job and "numbat_12.py" in job and "--index $SLURM_ARRAY_TASK_ID" in job and "/img/numbat.sif" in job
    r = run("--dry-run", "numbat", ok=2)
    assert "SCFORGE_NUMBAT_SIF" in r.stderr


def test_numbat_image_defaults_to_the_containers_directory(tmp_path):
    (tmp_path / "numbat.sif").write_bytes(b"")
    r = run("--dry-run", "--sbatch", "numbat", env={"SCFORGE_CONTAINERS_DIR": str(tmp_path)})
    assert f"--sif {tmp_path}/numbat.sif" in r.stdout
    # an explicit image wins over the directory
    r = run("--dry-run", "--sbatch", "numbat", env={"SCFORGE_CONTAINERS_DIR": str(tmp_path), "SCFORGE_NUMBAT_SIF": "/img/n.sif"})
    assert "--sif /img/n.sif" in r.stdout and "numbat.sif" not in r.stdout.split("--sif")[1].split()[0]


def test_a_real_numbat_run_needs_the_image_to_exist(tmp_path):
    missing = tmp_path / "gone.sif"
    for args in (("numbat",), ("--sbatch", "numbat")):
        r = run(*args, env={"SCFORGE_NUMBAT_SIF": str(missing), "HNSCOPE_OUT_DIR": str(tmp_path)}, ok=2)
        assert "numbat image not found" in r.stderr and str(missing) in r.stderr
    # a dry run only prints, so it does not need the file
    run("--dry-run", "numbat", env={"SCFORGE_NUMBAT_SIF": str(missing)})


def test_the_array_size_follows_the_panel_file():
    n = len((REPO / "assets" / "numbat_validation_samples.txt").read_text().split())
    r = run("--dry-run", "--sbatch", "numbat", env={"SCFORGE_NUMBAT_SIF": "x.sif"})
    assert f"--array=1-{n}%" in r.stdout


def test_help_lists_steps_and_variables():
    r = run("--help")
    for word in ("consensus_tiers", "numbat", "HNSCOPE_OUT_DIR", "SBATCH_ARGS", "SCFORGE_NUMBAT_SIF"):
        assert word in r.stdout


def test_a_local_run_executes_the_steps_and_returns_the_highest_exit_status(tmp_path):
    ad = pytest.importorskip("anndata")
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    obs = pd.DataFrame({"sample_id": ["S1", "S1", "S2", "S2"], "study_accession": ["A", "A", "B", "B"],
                        "consensus_coarse": ["T_cell", "Myeloid", "T_cell", "Epithelial"]}, index=list("wxyz"))
    for c in obs.columns:
        obs[c] = obs[c].astype("category")
    ad.AnnData(X=sp.csr_matrix(np.ones((4, 2), dtype=np.float32)), obs=obs, var=pd.DataFrame(index=["g0", "g1"])).write_h5ad(tmp_path / "a.h5ad")
    import sys
    # two studies cannot meet the five-study gate: the step writes every output, then exits 1 and the launcher passes that on
    r = run("per_study", "--", "--atlas", str(tmp_path / "a.h5ad"), "--out-dir", str(tmp_path / "o"), env={"PYTHON": sys.executable}, ok=1)
    assert "GATE per_study: FAIL" in r.stdout + r.stderr and "=== per_study: exit 1" in r.stderr
    assert (tmp_path / "o" / "validation" / "stats" / "compartment_study_robustness.csv").is_file()
    # a step that fails (no atlas option, no environment) makes the launcher exit with a non-zero status
    r = run("per_study", "--", "--out-dir", str(tmp_path / "o2"), env={"PYTHON": sys.executable}, ok=1)
    assert "HNSCOPE_RELEASE_DIR" in r.stderr and "=== per_study: exit 1" in r.stderr


def test_the_wrap_keeps_the_exit_status_of_the_step(tmp_path):
    r = run("--dry-run", "--sbatch", "concordance")
    job = next(ln for ln in r.stdout.splitlines() if ln.startswith("sbatch"))
    assert "rc=" not in job and "exit 0" not in job


def test_the_repository_goes_in_front_of_an_existing_pythonpath():
    r = run("--dry-run", "concordance", env={"PYTHONPATH": "/other/lib"})
    line = next(ln for ln in r.stdout.splitlines() if "v3_concordance.py" in ln)
    assert f"PYTHONPATH={REPO}:/other/lib " in line
    r = run("--dry-run", "--sbatch", "concordance", env={"PYTHONPATH": "/other/lib"})
    assert f"PYTHONPATH={REPO}:/other/lib " in r.stdout


def _doc_step_table():
    text = (REPO / "docs" / "validation.md").read_text()
    out = {}
    for line in text.splitlines():
        m = re.match(r"^\| `(\w+)` \| `[\w.]+\.py` \| .*? \| (\d+) \| (\w+) \| ([\d.]+) h \|", line)
        if m:
            out[m.group(1)] = (m.group(2), m.group(3), float(m.group(4)))
    return out


def _launcher_resources():
    text = LAUNCHER.read_text()
    block = text[text.index("declare -A RES=("):text.index("declare -A GROUP=(")]
    out = {}
    for step, cpus, mem, wall in re.findall(r'\[(\w+)\]="(\d+) (\w+) (\d+:\d+:\d+)"', block):
        h, m, sec = (int(x) for x in wall.split(":"))
        out[step] = (cpus, mem, h + m / 60 + sec / 3600)
    return out


def test_the_resource_table_of_the_docs_is_the_one_of_the_launcher():
    doc, launcher = _doc_step_table(), _launcher_resources()
    assert set(launcher) == set(STEP_SCRIPT) and set(doc) == set(STEP_SCRIPT), (set(doc) ^ set(STEP_SCRIPT))
    for step in STEP_SCRIPT:
        assert doc[step] == launcher[step], (step, doc[step], launcher[step])


def test_the_resource_table_of_the_slurm_example_config_is_the_one_of_the_launcher():
    text = "\n".join(ln for ln in (REPO / "conf" / "slurm.example.config").read_text().splitlines() if ln.startswith("//   "))
    launcher = _launcher_resources()
    found = re.findall(r"\b([a-z_]+)(?: \(per task\))?\s+(\d+)\s+(\d+G)\s+([\d.]+) h", text)
    assert {f[0] for f in found} >= set(launcher) - {"append", "report"}, sorted({f[0] for f in found})
    for name, cpus, mem, t in found:
        assert launcher[name] == (cpus, mem, float(t)), (name, launcher[name], (cpus, mem, t))


def test_extra_arguments_go_only_to_the_steps_that_take_them():
    """`-- --atlas X --meta-dir M` over a group: tropism and report take no --atlas, only the metadata steps take --meta-dir."""
    r = run("--dry-run", "all", "--", "--atlas", "/a.h5ad", "--meta-dir", "/m")
    lines = {s: next(ln for ln in r.stdout.splitlines() if f"/{script}" in ln) for s, script in STEP_SCRIPT.items() if s in
             ("concordance", "per_study", "report")}
    assert "--atlas /a.h5ad --meta-dir /m" in lines["concordance"]
    assert lines["per_study"].endswith("--atlas /a.h5ad")
    assert "--atlas" not in lines["report"] and "--meta-dir" not in lines["report"]
    t = run("--dry-run", "tropism", "--", "--atlas", "/a.h5ad", "--out-dir", "/o")
    assert "--atlas" not in t.stdout and t.stdout.rstrip().endswith("--out-dir /o")


def test_a_local_numbat_run_takes_every_panel_index_in_order():
    n = len((REPO / "assets" / "numbat_validation_samples.txt").read_text().split())
    r = run("--dry-run", "numbat", env={"SCFORGE_NUMBAT_SIF": "x.sif"})
    idx = [int(re.search(r"--index (\d+)", ln).group(1)) for ln in r.stdout.splitlines() if "numbat_12.py" in ln]
    assert idx == list(range(1, n + 1))
