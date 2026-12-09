"""bin/08_annotate.py run_marker_scoring: the Unknown gate of the marker voter.

``floor`` (the default) labels a cell Unknown when its winning module score is below that module's own empirical cutoff.
``margin`` additionally demotes cells whose winning score is not positive or whose gap to the runner-up is small.
The tests run both gates on one synthetic atlas whose cell types differ in the expression of their marker sets.
"""
from __future__ import annotations

import importlib.util
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sc = pytest.importorskip("scanpy")
ad = pytest.importorskip("anndata")
import scipy.sparse as sp  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "bin"))


def _load():
    spec = importlib.util.spec_from_file_location("annotate_gate", REPO / "bin" / "08_annotate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ann = _load()
TYPES = ["Epithelial_Tumor", "T_cell", "B_cell"]
PINNED_FLOOR_UNKNOWN = 0.1183         # 71 of 600 cells of the fixture


def _atlas(n_per=200, n_genes=400, seed=0):
    """Cells of three types: the markers of a cell's own type are expressed at a higher rate than the background."""
    rng = np.random.default_rng(seed)
    markers = {t: [g for g in ann.HNSCC_MARKERS[t]] for t in TYPES}
    var = list(dict.fromkeys(g for t in TYPES for g in markers[t]))
    i = 0
    while len(var) < n_genes:
        var.append(f"filler_{i}")
        i += 1
    col = {g: j for j, g in enumerate(var)}
    X = rng.poisson(1.0, size=(n_per * len(TYPES), len(var))).astype("float32")
    for k, t in enumerate(TYPES):
        rows = slice(k * n_per, (k + 1) * n_per)
        # the own markers rise with a per-cell strength, so some cells are weak and fall below their module's floor
        strength = rng.uniform(0.0, 6.0, size=n_per)
        for g in markers[t]:
            X[rows, col[g]] += rng.poisson(strength)
    a = ad.AnnData(X=sp.csr_matrix(X))
    a.obs_names = [f"c{i}" for i in range(a.n_obs)]
    a.var_names = var
    a.layers["counts"] = a.X.copy()
    return a


@pytest.fixture(scope="module")
def results():
    a = _atlas()
    return {g: ann.run_marker_scoring(a, unknown_gate=g) for g in ann.MARKER_UNKNOWN_GATES}, a


def test_the_default_gate_is_the_floor():
    assert inspect.signature(ann.run_marker_scoring).parameters["unknown_gate"].default == "floor"
    assert ann.MARKER_UNKNOWN_GATES == ("floor", "margin")


def test_an_unknown_gate_name_is_refused():
    with pytest.raises(ValueError, match="unknown_gate"):
        ann.run_marker_scoring(_atlas(n_per=20), unknown_gate="positivity")


def test_the_floor_gate_is_exactly_the_per_module_cutoff(results):
    res, a = results
    r = res["floor"]
    scores = r[[c for c in r.columns if c.startswith("score_")]]
    best = scores.idxmax(axis=1)
    cutoff = {c: ann.empirical_score_cutoff(scores[c].to_numpy()) for c in scores.columns}
    below = scores.max(axis=1).to_numpy() < best.map(cutoff).to_numpy()
    assert ((r["marker_label"] == "Unknown").to_numpy() == below).all()
    assert 0 < below.mean() < 1


def test_the_floor_unknown_fraction_on_the_fixture_is_pinned(results):
    res, _ = results
    frac = (res["floor"]["marker_label"] == "Unknown").mean()
    assert round(float(frac), 4) == pytest.approx(PINNED_FLOOR_UNKNOWN, abs=1e-4)


def test_the_margin_gate_only_adds_unknowns(results):
    res, _ = results
    floor_unknown = res["floor"]["marker_label"] == "Unknown"
    margin_unknown = res["margin"]["marker_label"] == "Unknown"
    assert (margin_unknown | ~floor_unknown).all()                 # every floor Unknown is a margin Unknown
    assert margin_unknown.sum() > floor_unknown.sum()
    assert (res["margin"]["marker_label"][~margin_unknown] == res["floor"]["marker_label"][~margin_unknown]).all()


def test_the_cli_takes_the_gate_and_the_workflow_passes_it():
    help_text = subprocess.run([sys.executable, str(REPO / "bin" / "08_annotate.py"), "--help"],
                               capture_output=True, text=True).stdout
    assert "--marker-unknown-gate" in help_text and "floor" in help_text and "margin" in help_text
    nf = (REPO / "workflows" / "downstream.nf").read_text()
    assert "--marker-unknown-gate ${params.downstream_marker_unknown_gate}" in nf
    assert 'downstream_marker_unknown_gate = "floor"' in (REPO / "nextflow.config").read_text()
