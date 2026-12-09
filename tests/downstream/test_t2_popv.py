"""run_popv (08_annotate.py) against the popv 0.6.0 API.

Fast & isolated: NO live popV. We monkeypatch popv.preprocessing.Process_Query
and popv.annotation.annotate_data to (a) capture the kwargs run_popv passes and
(b) stamp fake consensus columns onto the combined adata, then assert run_popv
returns the downstream contract columns (real labels and an uncertainty column).

Run: .venv/bin/python -m pytest tests/downstream/test_t2_popv.py -q
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sc = pytest.importorskip("scanpy")
ad = pytest.importorskip("anndata")
popv = pytest.importorskip("popv")
import popv.preprocessing  # noqa: E402
import popv.annotation  # noqa: E402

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


def _tiny_query(n=6):
    X = np.random.default_rng(0).poisson(1.0, size=(n, 5)).astype("float32")
    a = ad.AnnData(X=X)
    a.obs_names = [f"cell{i}" for i in range(n)]
    a.var_names = [f"g{i}" for i in range(5)]
    a.layers["counts"] = X.copy()
    return a


def _tiny_ref(tmp_path, n=8):
    X = np.random.default_rng(1).poisson(1.0, size=(n, 5)).astype("float32")
    r = ad.AnnData(X=X)
    r.var_names = [f"g{i}" for i in range(5)]
    r.layers["counts"] = X.copy()  # raw integer counts (what popV/scVI need)
    r.obs["harmonized_coarse"] = (["T_cell", "Myeloid"] * n)[:n]
    r.obs["batch_study"] = (["GSE164690", "GSE103322"] * n)[:n]
    p = tmp_path / "ref.h5ad"
    r.write_h5ad(p)
    return str(p)


def _tiny_ref_nonint(tmp_path, n=8):
    """A reference with log-normalized (non-integer) X AND counts."""
    X = (np.random.default_rng(2).random((n, 5)).astype("float32") * 5.0)  # non-integer
    r = ad.AnnData(X=X)
    r.var_names = [f"g{i}" for i in range(5)]
    r.layers["counts"] = X.copy()  # also non-integer
    r.obs["harmonized_coarse"] = (["T_cell", "Myeloid"] * n)[:n]
    r.obs["batch_study"] = (["A", "B"] * n)[:n]
    p = tmp_path / "ref_nonint.h5ad"
    r.write_h5ad(p)
    return str(p)


def test_run_popv_uses_0_6_0_api_and_returns_contract(tmp_path, monkeypatch):
    captured = {}

    class FakeProcessQuery:
        def __init__(self, *args, **kwargs):
            # accept positional or keyword; normalize the two we assert on
            captured["pq_args"] = args
            captured["pq_kwargs"] = kwargs
            q = kwargs.get("query_adata", args[0] if args else None)
            ref = kwargs.get("ref_adata", args[1] if len(args) > 1 else None)
            n_q, n_r = q.n_obs, ref.n_obs
            combined = ad.concat({"query": q, "ref": ref}, label="_dataset",
                                 join="outer", index_unique=None)
            combined.obs["_dataset"] = ["query"] * n_q + ["ref"] * n_r
            self.adata = combined

    def fake_annotate(adata, methods=None, save_path=None, methods_kwargs=None):
        captured["methods"] = methods
        adata.obs["popv_prediction"] = "T_cell"
        adata.obs["popv_prediction_score"] = 0.75  # -> uncertainty 0.25

    monkeypatch.setattr(popv.preprocessing, "Process_Query", FakeProcessQuery, raising=True)
    monkeypatch.setattr(popv.annotation, "annotate_data", fake_annotate, raising=True)

    q = _tiny_query()
    ref_path = _tiny_ref(tmp_path)

    out = ann.run_popv(q, ref_path)

    # 1. The 0.6.0 class is invoked.
    assert "pq_kwargs" in captured or "pq_args" in captured

    # 2. ref_labels_key must be 'harmonized_coarse' (kw or positional pos 2).
    kw = captured["pq_kwargs"]
    args = captured["pq_args"]
    ref_labels = kw.get("ref_labels_key", args[2] if len(args) > 2 else None)
    assert ref_labels == "harmonized_coarse"

    # 3. A non-empty ref_batch_key must be supplied.
    ref_batch = kw.get("ref_batch_key", args[3] if len(args) > 3 else None)
    assert ref_batch in ("batch_study", "study") and ref_batch

    # 4. Methods are valid 0.6.0 names (uppercase canonical).
    valid = {"CELLTYPIST", "KNN_BBKNN", "KNN_HARMONY", "KNN_SCVI",
             "ONCLASS", "SCANVI_POPV", "Support_Vector", "XGboost"}
    assert captured["methods"] and set(captured["methods"]).issubset(valid)
    assert "celltypist" not in captured["methods"]  # no lowercase names

    # 5. Downstream contract: real labels + uncertainty in [0,1], indexed to query.
    assert list(out.index) == list(q.obs_names)
    assert (out["popv_label"] == "T_cell").all()
    assert np.allclose(out["popv_uncertainty"].to_numpy(dtype=float), 0.25)

    # 6. popV must be told where the RAW COUNTS live (else it reads .X = normalized
    #    and fails "Make sure input reference adata contains raw_counts").
    assert kw.get("query_layer_key") == "counts"
    assert kw.get("ref_layer_key") == "counts"


def test_run_popv_guards_noninteger_reference_counts(tmp_path, monkeypatch):
    """A reference with NO raw-integer-counts cells (all log-TPM) must short-circuit
    to Unknown WITHOUT invoking popV — fail informatively, not via popV's cryptic
    raw_counts error."""
    called = {"pq": False}

    class BoomPQ:
        def __init__(self, *a, **k):
            called["pq"] = True
            raise AssertionError("Process_Query must NOT run for non-integer-counts ref")

    monkeypatch.setattr(popv.preprocessing, "Process_Query", BoomPQ, raising=True)

    q = _tiny_query()
    out = ann.run_popv(q, _tiny_ref_nonint(tmp_path))

    assert called["pq"] is False, "guard should short-circuit before popV"
    assert (out["popv_label"] == "Unknown").all()
    assert (out["popv_uncertainty"] == 1.0).all()
    assert list(out.index) == list(q.obs_names)


def _tiny_ref_mixed(tmp_path, n_int=5, n_float=4):
    """Mimics the real HNSCC reference: some cells raw-integer (10x), some log-TPM.
    Float cells are placed FIRST (like Puram preceding Kürten in the concat) so a
    head-sample guard would wrongly reject the whole thing."""
    rng = np.random.default_rng(7)
    Xf = rng.random((n_float, 5)).astype("float32") * 5.0       # non-integer, first
    Xi = rng.poisson(2.0, size=(n_int, 5)).astype("float32")    # raw integers, after
    X = np.vstack([Xf, Xi])
    r = ad.AnnData(X=X)
    r.var_names = [f"g{i}" for i in range(5)]
    r.layers["counts"] = X.copy()
    r.obs["harmonized_coarse"] = (["T_cell", "Myeloid"] * (n_int + n_float))[: n_int + n_float]
    r.obs["batch_study"] = (["A", "B"] * (n_int + n_float))[: n_int + n_float]
    p = tmp_path / "ref_mixed.h5ad"
    r.write_h5ad(p)
    return str(p), n_int, n_float


def test_run_popv_subsets_mixed_reference_to_raw_counts_cells(tmp_path, monkeypatch):
    """A MIXED reference must run popV on the raw-integer-counts subset (drop the
    log-TPM cells), NOT reject wholesale on a head-sample."""
    captured = {}

    class FakePQ:
        def __init__(self, *a, **k):
            ref = k.get("ref_adata", a[1] if len(a) > 1 else None)
            captured["ref_n_obs"] = ref.n_obs
            q = k.get("query_adata", a[0] if a else None)
            combined = ad.concat({"query": q, "ref": ref}, label="_dataset",
                                 join="outer", index_unique=None)
            combined.obs["_dataset"] = ["query"] * q.n_obs + ["ref"] * ref.n_obs
            self.adata = combined

    def fake_annotate(adata, methods=None, save_path=None, methods_kwargs=None):
        adata.obs["popv_prediction"] = "Myeloid"
        adata.obs["popv_prediction_score"] = 0.8

    monkeypatch.setattr(popv.preprocessing, "Process_Query", FakePQ, raising=True)
    monkeypatch.setattr(popv.annotation, "annotate_data", fake_annotate, raising=True)

    q = _tiny_query()
    ref_path, n_int, n_float = _tiny_ref_mixed(tmp_path)
    out = ann.run_popv(q, ref_path)

    # popV ran on ONLY the raw-integer subset (the log-TPM cells were dropped).
    assert captured["ref_n_obs"] == n_int
    assert (out["popv_label"] == "Myeloid").all()
    assert list(out.index) == list(q.obs_names)


def test_run_popv_uncertainty_is_ensemble_disagreement(tmp_path, monkeypatch):
    """popv_uncertainty must reflect per-method DISAGREEMENT with the consensus
    (popV's own prediction_score is degenerate ~1.0), so a 3-of-4 agreement => 0.25,
    NOT 0. Otherwise popV votes at max confidence everywhere and dominates consensus."""

    class FakePQ:
        def __init__(self, *a, **k):
            q = k.get("query_adata", a[0] if a else None)
            ref = k.get("ref_adata", a[1] if len(a) > 1 else None)
            combined = ad.concat({"query": q, "ref": ref}, label="_dataset",
                                 join="outer", index_unique=None)
            combined.obs["_dataset"] = ["query"] * q.n_obs + ["ref"] * ref.n_obs
            self.adata = combined

    def fake_annotate(adata, methods=None, save_path=None, methods_kwargs=None):
        n = adata.n_obs
        adata.obs["popv_prediction"] = "T_cell"
        adata.obs["popv_majority_vote_prediction"] = "T_cell"  # must be ignored
        adata.obs["popv_celltypist_prediction"] = "T_cell"
        adata.obs["popv_knn_bbknn_prediction"] = "T_cell"
        adata.obs["popv_svm_prediction"] = "T_cell"
        adata.obs["popv_xgboost_prediction"] = "B_cell"        # 1 of 4 dissents
        adata.obs["popv_prediction_score"] = 1.0               # degenerate -> must be ignored

    monkeypatch.setattr(popv.preprocessing, "Process_Query", FakePQ, raising=True)
    monkeypatch.setattr(popv.annotation, "annotate_data", fake_annotate, raising=True)

    q = _tiny_query()
    out = ann.run_popv(q, _tiny_ref(tmp_path))
    # 3/4 base methods agree with consensus T_cell -> uncertainty 0.25 (not 0 from score).
    assert np.allclose(out["popv_uncertainty"].to_numpy(dtype=float), 0.25), \
        f"got {out['popv_uncertainty'].unique()}"


def test_run_popv_missing_reference_falls_back_to_unknown(tmp_path):
    q = _tiny_query()
    out = ann.run_popv(q, str(tmp_path / "does_not_exist.h5ad"))
    assert (out["popv_label"] == "Unknown").all()
    assert (out["popv_uncertainty"] == 1.0).all()
    assert list(out.index) == list(q.obs_names)
