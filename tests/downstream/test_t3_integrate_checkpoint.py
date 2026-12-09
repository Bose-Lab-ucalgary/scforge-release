"""Stage 05 INTEGRATE is walltime-robust at cohort scale.

scVI's ``early_stopping_min_delta`` defaults to 0.0, so a sub-nat val-ELBO wiggle
on 1.86M cells would reset patience and early stopping would never fire; the
400-epoch ceiling would become the de-facto stop. These tests pin the robustness
contract (keep max_epochs=400, but):
  1. config exposes a non-zero early-stopping min_delta for scVI + scANVI;
  2. run_scvi actually passes early_stopping_min_delta>0 + the right monitor;
  3. method-boundary resume helpers persist/load latents to a stable dir and
     skip recompute on restart;
  4. run_scvi resumes from a saved model dir without retraining.

Fast: tiny synthetic data + a fake scvi module. No real scVI, no 52GB h5ad.
Run: .venv/bin/python -m pytest tests/downstream/test_t3_integrate_checkpoint.py -q
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
ad = pytest.importorskip("anndata")
sp = pytest.importorskip("scipy.sparse")

REPO = Path(__file__).resolve().parents[2]
_DS = REPO / "bin"
sys.path.insert(0, str(_DS))


def _load(mod_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(mod_name, _DS / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


integ = _load("integrate", "05_integrate.py")


# ---------------------------------------------------------------------------
# Fake scvi module: captures train() kwargs, records resume loads.
# ---------------------------------------------------------------------------
_CAPTURE: dict = {}


def _install_fake_scvi(monkeypatch):
    _CAPTURE.clear()
    m = types.ModuleType("scvi")
    model_mod = types.ModuleType("scvi.model")
    train_mod = types.ModuleType("scvi.train")

    class FakeSCVI:
        def __init__(self, adata, n_latent=10, n_layers=1, n_hidden=128, **kw):
            self._n_obs = adata.n_obs
            self._n_latent = n_latent

        @classmethod
        def setup_anndata(cls, adata, layer=None, batch_key=None,
                          continuous_covariate_keys=None, **kw):
            _CAPTURE["setup"] = True

        def train(self, **kw):
            _CAPTURE["train_kwargs"] = kw

        def get_latent_representation(self):
            return np.zeros((self._n_obs, self._n_latent), dtype="float32")

        def save(self, path, overwrite=False, **kw):
            Path(path).mkdir(parents=True, exist_ok=True)
            _CAPTURE["saved"] = str(path)

        @classmethod
        def load(cls, path, adata=None, **kw):
            _CAPTURE["loaded"] = str(path)
            return cls(adata, n_latent=kw.get("n_latent", 10))

    class SaveCheckpoint:
        def __init__(self, *a, **k):
            _CAPTURE["save_checkpoint"] = k

    model_mod.SCVI = FakeSCVI
    train_mod.SaveCheckpoint = SaveCheckpoint
    m.model = model_mod
    m.train = train_mod
    monkeypatch.setitem(sys.modules, "scvi", m)
    monkeypatch.setitem(sys.modules, "scvi.model", model_mod)
    monkeypatch.setitem(sys.modules, "scvi.train", train_mod)
    return m


@pytest.fixture
def tiny_adata():
    n, g = 60, 40
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.poisson(0.5, size=(n, g)).astype("float32"))
    obs = pd.DataFrame({"sample": (["a"] * 30 + ["b"] * 30)})
    var = pd.DataFrame(index=[f"g{i}" for i in range(g)])
    var["highly_variable"] = ([True] * 20 + [False] * 20)
    a = ad.AnnData(X=X, obs=obs, var=var)
    a.layers["counts"] = X.copy()
    a.obs_names = [f"c{i}" for i in range(n)]
    return a


# ---------------------------------------------------------------------------
# 1. config: non-zero early-stopping min_delta
# ---------------------------------------------------------------------------
def test_config_has_effective_early_stop_min_delta():
    from scforge import config
    assert getattr(config, "SCVI_ES_MIN_DELTA", 0) > 0, \
        "SCVI_ES_MIN_DELTA must be > 0 so early stopping can fire at scale"
    assert getattr(config, "SCANVI_ES_MIN_DELTA", 0) > 0


# ---------------------------------------------------------------------------
# 2. run_scvi passes a non-zero min_delta + correct monitor
# ---------------------------------------------------------------------------
def test_run_scvi_passes_nonzero_min_delta(monkeypatch, tiny_adata):
    _install_fake_scvi(monkeypatch)
    integ.run_scvi(tiny_adata, batch_key="sample", n_latent=10, n_epochs=400)
    kw = _CAPTURE["train_kwargs"]
    assert kw.get("early_stopping") is True
    assert kw.get("early_stopping_monitor") == "elbo_validation"
    assert kw.get("early_stopping_min_delta", 0) > 0, \
        "min_delta must be > 0; default 0.0 makes early stopping un-fireable"
    assert kw.get("max_epochs") == 400  # ceiling preserved


# ---------------------------------------------------------------------------
# 3. method-boundary resume helpers
# ---------------------------------------------------------------------------
def test_latent_save_load_roundtrip(tmp_path):
    arr = np.arange(12, dtype="float32").reshape(4, 3)
    integ._save_latent(str(tmp_path), "X_scVI", arr)
    out = integ._load_latent(str(tmp_path), "X_scVI")
    assert out is not None and np.allclose(out, arr)
    assert integ._load_latent(str(tmp_path), "X_absent") is None


def test_integrate_or_resume_computes_then_skips(tmp_path):
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return np.ones((5, 3), dtype="float32")

    emb1, resumed1 = integ.integrate_or_resume("X_harmony", str(tmp_path), compute)
    assert resumed1 is False and calls["n"] == 1
    emb2, resumed2 = integ.integrate_or_resume("X_harmony", str(tmp_path), compute)
    assert resumed2 is True and calls["n"] == 1, "must not recompute when cached"
    assert np.allclose(emb1, emb2)


def test_integrate_or_resume_no_ckpt_dir_always_computes():
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return np.ones((5, 3), dtype="float32")

    emb, resumed = integ.integrate_or_resume("X_harmony", None, compute)
    assert resumed is False and calls["n"] == 1


# ---------------------------------------------------------------------------
# 4. run_scvi resumes from a saved model dir without retraining
# ---------------------------------------------------------------------------
def test_run_scvi_resumes_from_saved_model(monkeypatch, tiny_adata, tmp_path):
    _install_fake_scvi(monkeypatch)
    (tmp_path / "scvi_model").mkdir()
    emb, log, model = integ.run_scvi(
        tiny_adata, batch_key="sample", n_latent=10,
        n_epochs=400, checkpoint_dir=str(tmp_path),
    )
    assert _CAPTURE.get("loaded", "").endswith("scvi_model")
    assert "train_kwargs" not in _CAPTURE, "must NOT retrain when a model ckpt exists"
    assert emb.shape == (tiny_adata.n_obs, 10)


def test_run_scvi_saves_model_when_checkpoint_dir(monkeypatch, tiny_adata, tmp_path):
    _install_fake_scvi(monkeypatch)
    integ.run_scvi(tiny_adata, batch_key="sample", n_latent=10,
                   n_epochs=400, checkpoint_dir=str(tmp_path))
    assert _CAPTURE.get("saved", "").endswith("scvi_model"), \
        "trained model must be persisted for method-boundary resume"
