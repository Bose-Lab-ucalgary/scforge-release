"""CellBender ambient-RNA correction path in step 02.

bin/02_ambient_rna.py runs a REAL ambient-RNA correction (CellBender remove-background,
run inside the prebuilt apptainer sif), gated by the
``--ambient-method cellbender|none`` flag (default ``none`` is the no-op).

These tests exercise the PURE logic only -- no CellBender / apptainer is run:

  (a) build_cellbender_command -> a correct
      ``apptainer exec --cleanenv -B <binds> <sif> cellbender remove-background
      --input ... --output ... --expected-cells N --epochs M [--cuda]`` invocation.
  (b) align_cellbender_to_filtered maps a CellBender corrected matrix (arbitrary
      barcode set) onto the QC-filtered object's barcodes -- preserves cell order,
      handles barcodes present/absent, sets layers["decontaminated"] +
      layers["counts_raw"], and carries the per-cell background estimate into .obs.
  (c) after a (mocked) CellBender run, uns["ambient_correction"] is
      {applied: True, method: "cellbender", ...}.
  (d) default ``none`` path leaves applied=False and raw counts untouched.

Run: .venv/bin/python -m pytest tests/downstream/test_cellbender_ambient.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
ad = pytest.importorskip("anndata")
sparse = pytest.importorskip("scipy.sparse")
csr_matrix = sparse.csr_matrix

REPO = Path(__file__).resolve().parents[2]
DS = REPO / "bin"
sys.path.insert(0, str(DS))


def _load_module(name: str, filename: str):
    path = DS / filename
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _mk_adata(barcodes, genes, fill=2, seed=0):
    rng = np.random.RandomState(seed)
    n, g = len(barcodes), len(genes)
    X = csr_matrix((rng.poisson(fill, (n, g)) + 1).astype("float32"))
    obs = pd.DataFrame(index=list(barcodes))
    obs["sample_id"] = "S1"
    var = pd.DataFrame(index=list(genes))
    return ad.AnnData(X=X, obs=obs, var=var)


# ---------------------------------------------------------------------------
# (a) apptainer command builder
# ---------------------------------------------------------------------------

def test_build_cellbender_command_cpu():
    amb = _load_module("ambient_rna", "02_ambient_rna.py")
    cmd = amb.build_cellbender_command(
        sif="/c/cellbender_0.3.0.sif",
        raw_h5="/data/in/raw_feature_bc_matrix.h5",
        out_h5="/data/out/S1_cellbender.h5",
        expected_cells=10214,
        epochs=150,
        cuda=False,
    )
    # Accept either a list (argv) or a single string.
    s = " ".join(cmd) if isinstance(cmd, (list, tuple)) else cmd

    assert "apptainer exec" in s
    assert "--cleanenv" in s
    assert "-B " in s  # at least one bind mount
    assert "/c/cellbender_0.3.0.sif" in s
    assert "cellbender remove-background" in s
    assert "--input" in s and "raw_feature_bc_matrix.h5" in s
    assert "--output" in s and "S1_cellbender.h5" in s
    assert "--expected-cells 10214" in s
    assert "--epochs 150" in s
    # CPU default -> NO --cuda
    assert "--cuda" not in s
    # input/output dirs must be bound
    assert "/data/in" in s and "/data/out" in s


def test_build_cellbender_command_cuda_flag():
    amb = _load_module("ambient_rna", "02_ambient_rna.py")
    cmd = amb.build_cellbender_command(
        sif="/c/cb.sif",
        raw_h5="/data/raw.h5",
        out_h5="/data/out.h5",
        expected_cells=500,
        epochs=50,
        cuda=True,
    )
    s = " ".join(cmd) if isinstance(cmd, (list, tuple)) else cmd
    assert "--cuda" in s


# ---------------------------------------------------------------------------
# (b) corrected-matrix -> QC-cell alignment
# ---------------------------------------------------------------------------

def test_align_preserves_order_and_sets_layers():
    genes = ["A", "B", "C"]
    filtered = _mk_adata(["bc1", "bc2", "bc3"], genes, seed=1)
    raw_before = filtered.X.toarray().copy()

    # CellBender corrected matrix: barcodes in a DIFFERENT order, superset,
    # genes in a different order too. All-1 corrected counts so we can verify
    # the right values land in the right cells.
    cb = _mk_adata(["bc3", "bcX", "bc1", "bc2"], ["C", "A", "B"], seed=2)
    cb.X = csr_matrix(np.arange(1, cb.n_obs * cb.n_vars + 1, dtype="float32").reshape(cb.shape))
    cb.obs["cell_probability"] = np.linspace(0.9, 1.0, cb.n_obs)

    out = amb_align = _load_module("ambient_rna", "02_ambient_rna.py").align_cellbender_to_filtered(
        filtered, cb
    )

    # cell order preserved (the filtered object's barcodes, in its order)
    assert list(out.obs_names) == ["bc1", "bc2", "bc3"]
    # gene order preserved (filtered object's var order)
    assert list(out.var_names) == genes
    # decontaminated layer set, aligned to filtered cells x filtered genes
    assert "decontaminated" in out.layers
    assert out.layers["decontaminated"].shape == (3, 3)
    # raw counts preserved untouched in counts_raw and X
    assert "counts_raw" in out.layers
    cr = out.layers["counts_raw"]
    cr = cr.toarray() if sparse.issparse(cr) else cr
    np.testing.assert_array_equal(cr, raw_before)
    np.testing.assert_array_equal(out.X.toarray(), raw_before)

    # verify a specific cell/gene value pulled from cb: cb["bc1","A"]
    cb_arr = cb.X.toarray()
    bc1_row = list(cb.obs_names).index("bc1")
    a_col = list(cb.var_names).index("A")
    dec = out.layers["decontaminated"]
    dec = dec.toarray() if sparse.issparse(dec) else dec
    assert dec[0, 0] == cb_arr[bc1_row, a_col]


def test_align_handles_missing_barcode():
    genes = ["A", "B"]
    filtered = _mk_adata(["bc1", "bc2", "bcMISSING"], genes, seed=3)
    cb = _mk_adata(["bc1", "bc2"], genes, seed=4)  # bcMISSING absent from CB output

    out = _load_module("ambient_rna", "02_ambient_rna.py").align_cellbender_to_filtered(
        filtered, cb
    )
    assert list(out.obs_names) == ["bc1", "bc2", "bcMISSING"]
    dec = out.layers["decontaminated"]
    dec = dec.toarray() if sparse.issparse(dec) else dec
    # missing barcode -> zero-filled row (no correction info), order preserved
    np.testing.assert_array_equal(dec[2], np.zeros(len(genes)))


def test_align_carries_background_estimate():
    genes = ["A", "B"]
    filtered = _mk_adata(["bc1", "bc2"], genes, seed=5)
    cb = _mk_adata(["bc1", "bc2"], genes, seed=6)
    cb.obs["cell_probability"] = np.array([0.95, 0.80])

    out = _load_module("ambient_rna", "02_ambient_rna.py").align_cellbender_to_filtered(
        filtered, cb
    )
    # a per-cell CellBender estimate is carried onto the filtered object
    carried = [c for c in out.obs.columns if "cellbender" in c.lower() or "cell_prob" in c.lower()]
    assert carried, f"no cellbender per-cell estimate carried; cols={list(out.obs.columns)}"


# ---------------------------------------------------------------------------
# (c) uns flag after a mocked CellBender correction
# ---------------------------------------------------------------------------

def test_run_cellbender_sets_applied_true(tmp_path, monkeypatch):
    amb = _load_module("ambient_rna", "02_ambient_rna.py")
    genes = ["A", "B", "C"]
    filtered = _mk_adata(["bc1", "bc2"], genes, seed=7)

    # Mock the actual subprocess + the load of CellBender's corrected output.
    corrected = _mk_adata(["bc1", "bc2"], genes, seed=8)
    corrected.X = csr_matrix(np.full(corrected.shape, 0.5, dtype="float32"))
    corrected.obs["cell_probability"] = np.array([0.99, 0.97])

    monkeypatch.setattr(amb, "_invoke_cellbender", lambda *a, **k: None)
    monkeypatch.setattr(amb, "_load_cellbender_output", lambda *a, **k: corrected)

    out = amb.run_cellbender(
        filtered,
        raw_h5_path=tmp_path / "raw_feature_bc_matrix.h5",
        output_dir=tmp_path,
        sample_id="S1",
        sif="/c/cb.sif",
        epochs=150,
        cuda=False,
    )
    prov = out.uns["ambient_correction"]
    assert prov["applied"] is True
    assert prov["method"] == "cellbender"
    assert prov["epochs"] == 150
    # --expected-cells is never the post-QC n_obs (2 here); CellBender auto-estimates.
    assert prov["expected_cells"] is None
    assert prov["expected_cells_provenance"]["expected_cells_method"] == "auto-no-cr-metric"
    assert "version" in prov
    assert "decontaminated" in out.layers


# ---------------------------------------------------------------------------
# (d) default 'none' path is the no-op
# ---------------------------------------------------------------------------

def test_none_method_is_noop():
    amb = _load_module("ambient_rna", "02_ambient_rna.py")
    filtered = _mk_adata(["bc1", "bc2"], ["A", "B"], seed=9)
    raw_before = filtered.X.toarray().copy()

    out = amb.run_ambient_correction(
        filtered, adata_raw=filtered.copy(), sample_id="S1", method="none"
    )
    prov = out.uns["ambient_correction"]
    assert prov["applied"] is False
    assert prov["method"] == "none"
    np.testing.assert_array_equal(out.X.toarray(), raw_before)
    # downstream still finds the layer (uncorrected copy)
    assert "decontaminated" in out.layers


def test_align_matches_on_gene_ids_with_duplicate_symbols():
    """Duplicate gene SYMBOLS (deduped differently per object) must still align by gene_id,
    not get silently zeroed."""
    import scipy.sparse as sp
    amb = _load_module("ambient_rna", "02_ambient_rna.py")
    # filtered: symbols A,A,B (make_unique -> A, A-1, B); gene_ids unique
    fvar = pd.DataFrame({"gene_ids": ["ENSG1", "ENSG2", "ENSG3"]}, index=["A", "A", "B"])
    filt = ad.AnnData(X=sp.csr_matrix(np.ones((2, 3), dtype="float32")),
                      obs=pd.DataFrame(index=["c1", "c2"]), var=fvar)
    filt.var_names_make_unique()  # -> A, A-1, B
    # cellbender: same genes, raw symbols A,A,B (NOT deduped); distinct corrected values
    cvar = pd.DataFrame({"gene_ids": ["ENSG1", "ENSG2", "ENSG3"]}, index=["A", "A", "B"])
    cb = ad.AnnData(X=sp.csr_matrix(np.array([[10, 20, 30], [40, 50, 60]], dtype="float32")),
                    obs=pd.DataFrame(index=["c1", "c2"]), var=cvar)
    cb.var_names_make_unique()
    out = amb.align_cellbender_to_filtered(filt, cb)
    dec = out.layers["decontaminated"].toarray()
    # gene_id matching -> all three genes mapped (ENSG2 = the deduped "A-1" too); none zeroed
    np.testing.assert_array_equal(dec, np.array([[10, 20, 30], [40, 50, 60]], dtype="float32"))


# ---------------------------------------------------------------------------
# (e) CellBender auto expected-cells + training retries

# ---------------------------------------------------------------------------

def _write_raw_h5(path, umi_per_barcode):
    """Minimal 10x-style raw h5 (CSC: indptr over barcodes) holding one gene with the given UMI per barcode."""
    h5py = pytest.importorskip("h5py")
    n = len(umi_per_barcode)
    with h5py.File(path, "w") as fh:
        grp = fh.create_group("matrix")
        grp["data"] = np.asarray(umi_per_barcode, dtype="int32")
        grp["indices"] = np.zeros(n, dtype="int32")
        grp["indptr"] = np.arange(n + 1, dtype="int64")


def test_command_omits_expected_cells_when_none():
    amb = _load_module("ambient_rna", "02_ambient_rna.py")
    cmd = amb.build_cellbender_command(
        sif="/c/cb.sif", raw_h5="/d/raw.h5", out_h5="/d/out.h5",
        expected_cells=None, epochs=150,
    )
    assert "--expected-cells" not in cmd
    assert "--total-droplets-included" not in cmd  # window stays auto-sized


def test_command_training_tries_default_and_override():
    amb = _load_module("ambient_rna", "02_ambient_rna.py")
    base = dict(sif="/c/cb.sif", raw_h5="/d/raw.h5", out_h5="/d/out.h5", expected_cells=None, epochs=150)
    cmd = amb.build_cellbender_command(**base)
    assert cmd[cmd.index("--num-training-tries") + 1] == "2"
    cmd = amb.build_cellbender_command(**base, num_training_tries=4)
    assert cmd[cmd.index("--num-training-tries") + 1] == "4"


def test_resolve_expected_cells_always_auto_and_never_n_obs(tmp_path):
    amb = _load_module("ambient_rna", "02_ambient_rna.py")
    raw = tmp_path / "raw.h5"
    _write_raw_h5(raw, [900, 800, 700, 600, 500, 400, 3, 2, 1, 1])  # healthy: rank-4 barcode has 600 UMI
    filt = _mk_adata(["bc1", "bc2"], ["A", "B"], seed=10)           # post-QC n_obs = 2
    filt.uns["cellranger_metrics"] = {"Estimated Number of Cells": "4"}
    expected, prov = amb._resolve_expected_cells(raw, filt)
    assert expected is None                       # CellBender auto-estimates; the post-QC n_obs (2) is never forced
    assert prov["expected_cells_method"] == "auto"
    assert prov["cr_estimated_cells"] == 4
    assert prov["umi_at_rank_cr"] == 600
    assert prov["low_confidence"] is False


def test_resolve_expected_cells_flags_shallow_library(tmp_path):
    amb = _load_module("ambient_rna", "02_ambient_rna.py")
    raw = tmp_path / "raw.h5"
    _write_raw_h5(raw, [900, 800, 100, 90, 80, 70, 3, 2, 1, 1])
    filt = _mk_adata(["bc1", "bc2"], ["A", "B"], seed=11)
    filt.uns["cellranger_metrics"] = {"Estimated Number of Cells": "5"}   # rank-5 barcode: 80 UMI < floor 150
    expected, prov = amb._resolve_expected_cells(raw, filt)
    assert expected is None
    assert prov["umi_at_rank_cr"] == 80
    assert prov["low_confidence"] is True


def test_resolve_expected_cells_without_metric_or_with_unreadable_raw(tmp_path):
    amb = _load_module("ambient_rna", "02_ambient_rna.py")
    filt = _mk_adata(["bc1", "bc2"], ["A", "B"], seed=12)
    expected, prov = amb._resolve_expected_cells(tmp_path / "missing.h5", filt)
    assert expected is None and prov["expected_cells_method"] == "auto-no-cr-metric"
    filt.uns["cellranger_metrics"] = {"Estimated Number of Cells": "1,047"}
    expected, prov = amb._resolve_expected_cells(tmp_path / "missing.h5", filt)
    assert expected is None
    assert prov["cr_estimated_cells"] == 1047     # thousands separator parsed
    assert prov["expected_cells_method"] == "auto-raw-unreadable"


def test_run_cellbender_command_has_no_expected_cells_and_has_retries(tmp_path, monkeypatch):
    amb = _load_module("ambient_rna", "02_ambient_rna.py")
    genes = ["A", "B", "C"]
    filtered = _mk_adata(["bc1", "bc2"], genes, seed=13)
    filtered.uns["cellranger_metrics"] = {"Estimated Number of Cells": "2"}
    corrected = _mk_adata(["bc1", "bc2"], genes, seed=14)
    seen = {}
    monkeypatch.setattr(amb, "_invoke_cellbender", lambda cmd, cwd: seen.setdefault("cmd", cmd))
    monkeypatch.setattr(amb, "_load_cellbender_output", lambda *a, **k: corrected)
    _write_raw_h5(tmp_path / "raw.h5", [900, 800, 5, 1])
    out = amb.run_cellbender(filtered, raw_h5_path=tmp_path / "raw.h5", output_dir=tmp_path,
                             sample_id="S1", sif="/c/cb.sif", epochs=150, cuda=True)
    cmd = seen["cmd"]
    assert "--expected-cells" not in cmd
    assert "--num-training-tries" in cmd and "--cuda" in cmd
    assert out.uns["ambient_correction"]["expected_cells"] is None
    assert out.uns["ambient_correction"]["low_confidence"] is False


# ---------------------------------------------------------------------------
# The corrected matrix is always read with scanpy, whatever is installed
# ---------------------------------------------------------------------------

def test_cellbender_output_is_always_read_with_scanpy(tmp_path, monkeypatch):
    """CellBender's own loader (present in the CellBender image / some venvs) adds cellbender_* obs columns, so the
    loader must not depend on what is installed: the output never has them."""
    import types

    amb = _load_module("ambient_rna_loader", "02_ambient_rna.py")
    called = {}

    def fake_anndata_from_h5(path):  # would add a column if it were ever used
        called["cellbender"] = path
        a = _mk_adata(["bc1"], ["A", "B"])
        a.obs["cell_probability"] = [1.0]
        return a

    pkg = types.ModuleType("cellbender")
    sub = types.ModuleType("cellbender.remove_background")
    down = types.ModuleType("cellbender.remove_background.downstream")
    down.anndata_from_h5 = fake_anndata_from_h5
    for name, mod in (("cellbender", pkg), ("cellbender.remove_background", sub),
                      ("cellbender.remove_background.downstream", down)):
        monkeypatch.setitem(sys.modules, name, mod)

    def fake_read_10x_h5(path):
        called["scanpy"] = path
        return _mk_adata(["bc1", "bc2"], ["A", "B"])

    monkeypatch.setattr(amb.sc, "read_10x_h5", fake_read_10x_h5)
    out_h5 = tmp_path / "S1_cellbender.h5"
    (tmp_path / "S1_cellbender_filtered.h5").write_bytes(b"")
    adata = amb._load_cellbender_output(out_h5)
    assert "cellbender" not in called, "CellBender's loader must never be used"
    assert called["scanpy"].endswith("S1_cellbender_filtered.h5")
    assert not [c for c in adata.obs.columns if c.startswith("cellbender_") or c == "cell_probability"]
