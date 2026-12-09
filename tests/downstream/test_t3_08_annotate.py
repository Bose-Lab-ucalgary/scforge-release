"""Cohort-scale memory of 08_annotate.py.

run_celltypist, run_popv, and run_marker_scoring use ONE shared lightweight builder
that constructs an AnnData with ONLY the counts (raw for celltypist/popv; log-normed
markers for marker scoring) plus the obs needed, never carrying X+layers+raw+obsm
and never calling a full ``adata.copy()`` of the 1.86M-cell cohort object.

These tests assert:
  1. the builder drops .raw, .obsm, .obsp and extra layers and preserves obs_names;
  2. the three functions do not call ``adata.copy()`` (static source check);
  3. outputs (celltypist_label, popv_label/popv_uncertainty, marker_label) are
     preserved by the lightweight path.

Run: .venv/bin/python -m pytest tests/downstream/test_t3_08_annotate.py -q
"""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sc = pytest.importorskip("scanpy")
ad = pytest.importorskip("anndata")
import scipy.sparse as sp  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
_DS = REPO / "bin"
sys.path.insert(0, str(_DS))


def _load(mod_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(mod_name, _DS / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


ann = _load("annotate", "08_annotate.py")
SRC = (_DS / "08_annotate.py").read_text()


def _heavy_adata(n=12, n_genes=200):
    """An adata carrying everything that would blow up a full copy: X, a counts
    layer, .raw, .obsm, .obsp — and marker genes so marker scoring has signal.

    n_genes is generous so sc.tl.score_genes has a real control gene pool.
    """
    rng = np.random.default_rng(0)
    counts = sp.csr_matrix(rng.poisson(2.0, size=(n, n_genes)).astype("float32"))
    a = ad.AnnData(X=counts.copy())
    a.obs_names = [f"cell{i}" for i in range(n)]
    # real HNSCC marker genes first, then filler, so run_marker_scoring scores something
    markers = []
    for genes in ann.HNSCC_MARKERS.values():
        markers.extend(genes)
    var_names = list(dict.fromkeys(markers))
    i = 0
    while len(var_names) < n_genes:
        filler = f"filler_gene_{i}"
        if filler not in var_names:
            var_names.append(filler)
        i += 1
    a.var_names = var_names[:n_genes]
    a.layers["counts"] = counts.copy()
    a.layers["decontaminated"] = counts.copy()
    a.raw = a.copy()
    a.obsm["X_pca"] = rng.standard_normal((n, 30)).astype("float32")
    a.obsm["X_umap"] = rng.standard_normal((n, 2)).astype("float32")
    a.obsp["distances"] = sp.csr_matrix((n, n), dtype="float32")
    a.obs["sample_id"] = (["s1", "s2"] * n)[:n]
    return a


# ---------------------------------------------------------------------------
# 1. The shared lightweight builder must exist and be lean.
# ---------------------------------------------------------------------------

def test_lightweight_builder_exists():
    assert hasattr(ann, "_build_counts_adata"), (
        "expected a shared lightweight builder `_build_counts_adata`"
    )


def test_lightweight_builder_drops_raw_obsm_obsp_and_extra_layers():
    a = _heavy_adata()
    light = ann._build_counts_adata(a)

    # nothing heavy carried over
    assert light.raw is None, ".raw must be dropped"
    assert len(light.obsm) == 0, "obsm (X_pca/X_umap) must be dropped"
    assert len(light.obsp) == 0, "obsp (distances) must be dropped"
    assert "decontaminated" not in light.layers, "extra layers must be dropped"

    # it is NOT the same object / not a view onto the full object's heavy parts
    assert light is not a
    # cell identity preserved (downstream joins by obs_names)
    assert list(light.obs_names) == list(a.obs_names)
    assert light.n_obs == a.n_obs


def test_lightweight_builder_raw_counts_mode_carries_integer_counts():
    a = _heavy_adata()
    light = ann._build_counts_adata(a)  # default: raw counts
    X = light.X.toarray() if sp.issparse(light.X) else np.asarray(light.X)
    orig = a.layers["counts"].toarray()
    assert np.allclose(X, orig), "raw-counts mode must carry the raw counts in X"
    # popV reads layers['counts'] explicitly
    assert "counts" in light.layers


def test_lightweight_builder_lognorm_mode_normalizes_counts():
    a = _heavy_adata()
    light = ann._build_counts_adata(a, lognorm=True)
    X = light.X.toarray() if sp.issparse(light.X) else np.asarray(light.X)
    orig = a.layers["counts"].toarray()
    # log1p(CP10k) is bounded and != raw integer counts
    assert not np.allclose(X, orig), "lognorm mode must transform the counts"
    assert float(X.max()) < 12.0, "log1p(CP10k) values must be bounded"


# ---------------------------------------------------------------------------
# 2. None of the three stage functions calls adata.copy().
# ---------------------------------------------------------------------------

def _calls_adata_copy(func_name: str) -> bool:
    tree = ast.parse(SRC)
    fn = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == func_name
    )
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "copy"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "adata"
        ):
            return True
    return False


@pytest.mark.parametrize("fn", ["run_celltypist", "run_popv", "run_marker_scoring"])
def test_stage_functions_do_not_full_copy_adata(fn):
    assert not _calls_adata_copy(fn), (
        f"{fn} must use the lightweight builder, not adata.copy()"
    )


@pytest.mark.parametrize("fn", ["run_celltypist", "run_popv", "run_marker_scoring"])
def test_stage_functions_use_lightweight_builder(fn):
    tree = ast.parse(SRC)
    node = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == fn
    )
    uses = any(
        isinstance(c, ast.Call)
        and isinstance(c.func, ast.Name)
        and c.func.id == "_build_counts_adata"
        for c in ast.walk(node)
    )
    assert uses, f"{fn} must call _build_counts_adata"


# ---------------------------------------------------------------------------
# 3. Output preservation: marker scoring still returns a marker_label per cell.
#    (celltypist/popv outputs are exercised by test_t2_popv.py regression.)
# ---------------------------------------------------------------------------

def test_run_marker_scoring_preserves_marker_label_contract():
    a = _heavy_adata(n=30)
    out = ann.run_marker_scoring(a)
    assert "marker_label" in out.columns
    assert "marker_score_max" in out.columns
    assert list(out.index) == list(a.obs_names)
