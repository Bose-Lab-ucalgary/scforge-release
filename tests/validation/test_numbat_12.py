"""Numbat CNV / malignant-cell-calling on the validation panel (validation/numbat_12.py).

Numbat is the AUTHORITATIVE malignant discriminator for the ScForge downstream
pipeline: it infers allele-specific copy-number from the Cell Ranger BAM
(pileup + Eagle2 phasing) and an expression count matrix, then classifies each
cell as aneuploid (CNV-bearing) vs diploid. The cell-type classifiers
(08_annotate / 09_consensus) describe the NORMAL compartments; numbat decides
malignancy on top of them.

These tests cover the PURE logic only -- nothing here runs numbat, cellsnp-lite,
Eagle2, or apptainer. The heavy steps are validated separately on real data via
sbatch.

Pure-logic units under test:

  (a) count_mat extraction: a gene x cell integer UMI matrix is pulled from a
      Cell-Ranger-like AnnData (raw counts, NOT normalized log1p).

  (b) internal diploid-reference cell selection: the methodologically-correct
      reference is THIS dataset's non-malignant cells (immune + stromal, from the
      compartment call in obs). Falls back to the built-in numbat reference
      (ref_hca) only when too few internal normal cells exist.

  (c) malignant_call integration: epithelial + aneuploid -> "malignant";
      epithelial + diploid -> "normal_epithelial"; non-epithelial cells keep
      their compartment label (an immune cell that numbat flags aneuploid is NOT
      relabelled malignant -- compartment identity wins for non-epithelial).

  (d) apptainer command builder: produces a correct
      `apptainer exec --cleanenv -B ... numbat.sif Rscript ...` invocation.

Run: python -m pytest tests/validation/test_numbat_12.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
sparse = pytest.importorskip("scipy.sparse")
ad = pytest.importorskip("anndata")

REPO = Path(__file__).resolve().parents[2]
VAL = REPO / "validation"


def _load_cnv():
    """Import validation/numbat_12.py (validation/ is not a package)."""
    spec = importlib.util.spec_from_file_location("cnv_mod", VAL / "numbat_12.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cnv = _load_cnv()


def _make_adata(n_cells=6, n_genes=4, compartment=None):
    """A tiny Cell-Ranger-like AnnData: integer counts in a layer, log1p in X."""
    rng = np.random.default_rng(0)
    counts = sparse.csr_matrix(
        rng.integers(0, 30, size=(n_cells, n_genes)).astype(np.float32)
    )
    X = counts.copy()
    X.data = np.log1p(X.data)  # X is normalized-ish, must NOT be used for count_mat
    obs = pd.DataFrame(index=[f"CELL{i}" for i in range(n_cells)])
    if compartment is not None:
        obs["marker_coarse"] = compartment
    var = pd.DataFrame(index=[f"GENE{j}" for j in range(n_genes)])
    a = ad.AnnData(X=X, obs=obs, var=var)
    a.layers["counts"] = counts
    return a


# ===========================================================================
# (a) count_mat extraction
# ===========================================================================

def test_count_mat_is_gene_by_cell():
    a = _make_adata(n_cells=6, n_genes=4)
    mat = cnv.extract_count_mat(a)
    # numbat wants genes as rows, cells as columns
    assert mat.shape == (4, 6)
    assert list(mat.columns) == list(a.obs_names)
    assert list(mat.index) == list(a.var_names)


def test_count_mat_is_integer_raw_counts_not_log():
    a = _make_adata(n_cells=5, n_genes=3)
    mat = cnv.extract_count_mat(a)
    expected = np.asarray(a.layers["counts"].todense()).T  # gene x cell
    assert np.array_equal(mat.to_numpy(), expected.astype(int))
    # integer dtype, and values match raw counts (not the log1p in X)
    assert np.issubdtype(mat.to_numpy().dtype, np.integer)


def test_count_mat_falls_back_to_X_when_no_counts_layer():
    a = _make_adata(n_cells=4, n_genes=2)
    # integer counts placed in X, no counts layer
    raw = sparse.csr_matrix(np.array([[1, 2], [3, 0], [0, 5], [7, 1]], dtype=np.float32))
    b = ad.AnnData(X=raw, obs=a.obs.iloc[:4].copy(), var=a.var.iloc[:2].copy())
    mat = cnv.extract_count_mat(b)
    assert mat.shape == (2, 4)
    assert np.array_equal(mat.to_numpy(), np.asarray(raw.todense()).T.astype(int))


# ===========================================================================
# (b) internal diploid-reference cell selection
# ===========================================================================

def test_normal_reference_selects_immune_and_stromal():
    comp = pd.Series(
        ["Epithelial", "T_cell", "Fibroblast", "Epithelial", "Myeloid", "Endothelial"]
    )
    mask, used_fallback = cnv.select_normal_reference_cells(comp, min_normal_cells=2)
    # immune (T_cell, Myeloid) + stromal (Fibroblast, Endothelial) selected;
    # epithelial cells excluded (they may be malignant).
    assert list(mask) == [False, True, True, False, True, True]
    assert used_fallback is False


def test_normal_reference_excludes_unknown():
    comp = pd.Series(["Unknown", "T_cell", "Unknown", "Fibroblast"])
    mask, used_fallback = cnv.select_normal_reference_cells(comp, min_normal_cells=2)
    assert list(mask) == [False, True, False, True]
    assert used_fallback is False


def test_normal_reference_falls_back_when_too_few():
    # Only one non-epithelial normal cell, threshold is 5 -> fall back to builtin.
    comp = pd.Series(["Epithelial", "Epithelial", "T_cell", "Epithelial"])
    mask, used_fallback = cnv.select_normal_reference_cells(comp, min_normal_cells=5)
    assert used_fallback is True
    # When falling back, no internal cells are selected as reference.
    assert mask.sum() == 0


# ===========================================================================
# (c) malignant_call integration
# ===========================================================================

def test_malignant_call_epithelial_aneuploid_is_malignant():
    comp = pd.Series(["Epithelial", "Epithelial"])
    aneu = pd.Series([True, False])
    calls = cnv.integrate_malignant_call(comp, aneu)
    assert list(calls) == ["malignant", "normal_epithelial"]


def test_malignant_call_nonepithelial_keeps_compartment():
    # An immune cell flagged aneuploid by numbat is NOT relabelled malignant:
    # compartment identity wins for non-epithelial cells.
    comp = pd.Series(["T_cell", "Fibroblast", "Myeloid"])
    aneu = pd.Series([True, False, True])
    calls = cnv.integrate_malignant_call(comp, aneu)
    assert list(calls) == ["T_cell", "Fibroblast", "Myeloid"]


def test_malignant_call_precedence_full_mix():
    comp = pd.Series(["Epithelial", "Epithelial", "T_cell", "Unknown", "Endothelial"])
    aneu = pd.Series([True, False, True, True, False])
    calls = cnv.integrate_malignant_call(comp, aneu)
    assert list(calls) == [
        "malignant",
        "normal_epithelial",
        "T_cell",
        "Unknown",
        "Endothelial",
    ]


def test_malignant_call_handles_missing_aneuploid_as_diploid():
    # Cells numbat could not classify (NaN) are treated as diploid (conservative:
    # do not call malignant without positive CNV evidence).
    comp = pd.Series(["Epithelial", "Epithelial"])
    aneu = pd.Series([np.nan, True])
    calls = cnv.integrate_malignant_call(comp, aneu)
    assert list(calls) == ["normal_epithelial", "malignant"]


# ===========================================================================
# (c2) per-sample subsetting of the cohort object
# ===========================================================================

def test_subset_to_sample_filters_by_sample_id():
    a = _make_adata(n_cells=6, n_genes=3)
    a.obs["sample_id"] = ["S1", "S1", "S2", "S1", "S2", "S2"]
    sub = cnv.subset_to_sample(a, "S1")
    assert sub.n_obs == 3
    assert set(sub.obs["sample_id"]) == {"S1"}


def test_subset_to_sample_noop_when_no_sample_column():
    a = _make_adata(n_cells=4, n_genes=2)  # no sample_id column
    sub = cnv.subset_to_sample(a, "S1")
    assert sub.n_obs == 4  # returns object unchanged


# ===========================================================================
# (d) apptainer command builder
# ===========================================================================

def test_build_pileup_command_structure():
    cmd = cnv.build_pileup_command(
        sif="/c/numbat.sif",
        label="S1",
        bam="/data/S1/possorted_genome_bam.bam",
        barcodes="/data/S1/barcodes.tsv.gz",
        outdir="/out/S1",
        ncores=8,
        binds=["/data", "/out"],
    )
    cmd_str = " ".join(cmd)
    assert cmd[0] == "apptainer"
    assert "exec" in cmd
    assert "--cleanenv" in cmd
    # the sif must precede Rscript and the pileup script
    assert "/c/numbat.sif" in cmd
    assert "Rscript" in cmd
    assert "/numbat/inst/bin/pileup_and_phase.R" in cmd_str
    # in-sif bundled reference paths
    assert "--gmap /Eagle_v2.4.1/tables/genetic_map_hg38_withX.txt.gz" in cmd_str
    assert "--snpvcf /data/genome1K.phase3.SNP_AF5e2.chr1toX.hg38.vcf" in cmd_str
    assert "--paneldir /data/1000G_hg38" in cmd_str
    # sample wiring
    assert "--label S1" in cmd_str
    assert "--samples S1" in cmd_str
    assert "--bams /data/S1/possorted_genome_bam.bam" in cmd_str
    assert "--barcodes /data/S1/barcodes.tsv.gz" in cmd_str
    assert "--ncores 8" in cmd_str


def test_build_pileup_command_binds_each_path():
    cmd = cnv.build_pileup_command(
        sif="/c/numbat.sif",
        label="S1",
        bam="/x/a.bam",
        barcodes="/y/bc.tsv.gz",
        outdir="/z/out",
        ncores=4,
        binds=["/x", "/y", "/z"],
    )
    # every bind path appears after a -B flag
    for b in ["/x", "/y", "/z"]:
        i = cmd.index(b)
        assert cmd[i - 1] == "-B"


def test_build_pileup_command_cleanenv_before_sif():
    cmd = cnv.build_pileup_command(
        sif="/c/numbat.sif", label="S", bam="/a.bam",
        barcodes="/bc.gz", outdir="/o", ncores=1, binds=[],
    )
    assert cmd.index("--cleanenv") < cmd.index("/c/numbat.sif")
    assert cmd.index("/c/numbat.sif") < cmd.index("Rscript")


# ---------------------------------------------------------------------------
# Index alignment + h5ad-safe malignant_call: integrate_malignant_call keeps the
# barcode index, so reindex(obs_names) matches, and the column is a uniform string
# (no object+NaN).
# ---------------------------------------------------------------------------

def test_integrate_malignant_call_preserves_barcode_index():
    bc = pd.Index([f"cell{i}" for i in range(4)])
    compartment = pd.Series(["Epithelial", "Epithelial", "T_cell", "Fibroblast"], index=bc)
    aneuploid = pd.Series([True, False, True, False], index=bc)  # T_cell aneuploid: must NOT become malignant
    out = cnv.integrate_malignant_call(compartment, aneuploid)
    # index preserved (barcodes), so a downstream reindex(obs_names) aligns
    assert list(out.index) == list(bc)
    assert out["cell0"] == cnv.MALIGNANT             # epithelial + aneuploid
    assert out["cell1"] == cnv.NORMAL_EPITHELIAL     # epithelial + diploid
    assert out["cell2"] == "T_cell"                  # immune aneuploid keeps compartment
    assert out["cell3"] == "Fibroblast"
    # reindex onto the SAME barcodes yields NO NaN
    assert out.reindex(bc).notna().all()


def test_malignant_call_obs_is_h5ad_writable(tmp_path):
    """A malignant_call assigned with uncovered cells must write to h5ad (no object+NaN)."""
    bc = pd.Index([f"c{i}" for i in range(3)])
    compartment = pd.Series(["Epithelial", "T_cell", "Epithelial"], index=bc)
    aneuploid = pd.Series([True, False, np.nan], index=bc)
    mc = cnv.integrate_malignant_call(compartment, aneuploid)
    # mimic the stage's assignment incl. an extra uncovered cell -> "unknown"
    obs_names = pd.Index(["c0", "c1", "c2", "c_extra"])
    col = mc.reindex(obs_names).where(lambda s: s.notna(), "unknown").astype(str)
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.ones((4, 2), dtype="float32")),
        obs=pd.DataFrame({"malignant_call": col.values}, index=obs_names),
    )
    out = tmp_path / "mc.h5ad"
    adata.write_h5ad(out)  # must NOT raise the object->string TypeError
    back = ad.read_h5ad(out)
    assert back.obs.loc["c_extra", "malignant_call"] == "unknown"
    assert back.obs.loc["c0", "malignant_call"] == cnv.MALIGNANT


# ---------------------------------------------------------------------------
# merge_samples() calls obs_names_make_unique(), so non-first samples' barcodes get a
# '-<int>' suffix (AAAC-1 -> AAAC-1-1). numbat's pileup uses the RAW barcodes.tsv.gz
# (AAAC-1), so count_mat columns are de-mangled back to the raw CR barcode.
# ---------------------------------------------------------------------------

def test_raw_cr_barcode_strips_make_unique_suffix():
    assert cnv.raw_cr_barcode("AAACCCAAGAAACABC-1") == "AAACCCAAGAAACABC-1"
    assert cnv.raw_cr_barcode("AAACCCAAGAAACABC-1-1") == "AAACCCAAGAAACABC-1"
    assert cnv.raw_cr_barcode("AAACCCAAGAAACABC-1-2") == "AAACCCAAGAAACABC-1"


def test_count_mat_uses_raw_barcodes_when_cell_ids_given():
    np = pytest.importorskip("numpy"); ad = pytest.importorskip("anndata")
    sparse = pytest.importorskip("scipy.sparse")
    # mangled obs_names (a non-first sample after make_unique)
    obs = pd.DataFrame(index=["AAAC-1-1", "TTTT-1-1"])
    var = pd.DataFrame(index=["g1", "g2"])
    a = ad.AnnData(X=sparse.csr_matrix(np.array([[1, 2], [3, 4]], dtype="float32")), obs=obs, var=var)
    raw = [cnv.raw_cr_barcode(n) for n in a.obs_names]
    cm = cnv.extract_count_mat(a, cell_ids=raw)
    assert list(cm.columns) == ["AAAC-1", "TTTT-1"]   # raw, match numbat pileup barcodes


def test_raw_cr_barcode_handles_double_mangle_and_multigem():
    # looped de-mangle: a hypothetical double-mangle resolves fully
    assert cnv.raw_cr_barcode("AAAC-1-1-1") == "AAAC-1"
    # multi-gem raw barcodes (end in -2/-3) are NOT over-stripped
    assert cnv.raw_cr_barcode("AAAC-2") == "AAAC-2"
    assert cnv.raw_cr_barcode("AAAC-2-1") == "AAAC-2"


# ===========================================================================
# (e) the validation panel and the command-line plumbing
# ===========================================================================
def test_panel_is_the_twelve_listed_samples_in_array_order():
    ids = cnv.panel_samples()
    assert len(ids) == 12 and len(set(ids)) == 12
    assert ids[0] == "SRX11787945" and ids[-1] == "SRX10654366"
    assert cnv.SAMPLES_TXT.read_text().split() == ids                       # one id per line, nothing else


def test_sample_for_index_is_one_based_and_checks_the_range():
    ids = cnv.panel_samples()
    assert cnv.sample_for_index(1) == ids[0] and cnv.sample_for_index(12) == ids[-1]
    for bad in (0, 13, -1):
        with pytest.raises(ValueError, match="1 to 12"):
            cnv.sample_for_index(bad)


def _atlas_file(path, samples=("S1", "S2", "S3"), cells=4):
    n = len(samples) * cells
    rng = np.random.default_rng(1)
    counts = sparse.csr_matrix(rng.integers(0, 9, size=(n, 5)).astype(np.float32))
    obs = pd.DataFrame({"sample_id": pd.Categorical(np.repeat(samples, cells)),
                        "consensus_coarse": pd.Categorical(["T_cell", "Epithelial"] * (n // 2))},
                       index=[f"{s}_{i}" for s in samples for i in range(cells)])
    a = ad.AnnData(X=counts.copy(), obs=obs, var=pd.DataFrame(index=[f"G{j}" for j in range(5)]))
    a.layers["counts"] = counts
    a.write_h5ad(path)
    return a


def test_load_sample_returns_the_same_cells_as_reading_the_whole_atlas(tmp_path):
    full = _atlas_file(tmp_path / "a.h5ad")
    got = cnv.load_sample(tmp_path / "a.h5ad", "S2")
    want = cnv.subset_to_sample(full, "S2")
    assert list(got.obs_names) == list(want.obs_names) and got.n_obs == 4
    assert (got.layers["counts"].toarray() == want.layers["counts"].toarray()).all()
    assert (got.X.toarray() == want.X.toarray()).all()
    assert not got.isbacked


def test_load_sample_refuses_a_sample_that_is_not_in_the_atlas(tmp_path):
    _atlas_file(tmp_path / "a.h5ad")
    with pytest.raises(SystemExit, match="NOPE"):
        cnv.load_sample(tmp_path / "a.h5ad", "NOPE")


def test_resolve_inputs_finds_the_bam_and_the_barcodes(tmp_path):
    outs = tmp_path / "cr" / "S1" / "outs"
    (outs / "filtered_feature_bc_matrix").mkdir(parents=True)
    (outs / "possorted_genome_bam.bam").write_bytes(b"")
    (outs / "filtered_feature_bc_matrix" / "barcodes.tsv.gz").write_bytes(b"")
    bam, bc = cnv.resolve_inputs(tmp_path / "cr", "S1")
    assert bam == outs / "possorted_genome_bam.bam" and bc == outs / "filtered_feature_bc_matrix" / "barcodes.tsv.gz"


def test_resolve_inputs_names_the_missing_file(tmp_path):
    (tmp_path / "cr" / "S1" / "outs").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="possorted_genome_bam.bam"):
        cnv.resolve_inputs(tmp_path / "cr", "S1")


def _cli(*args, env=None):
    import os
    import subprocess
    e = {k: v for k, v in os.environ.items() if not k.startswith("HNSCOPE_")}
    e["PYTHONPATH"] = str(REPO)
    e.update(env or {})
    return subprocess.run([sys.executable, str(VAL / "numbat_12.py"), *args], capture_output=True, text=True, env=e)


def test_cli_needs_one_of_sample_and_index_and_the_sif(tmp_path):
    r = _cli("--out-dir", str(tmp_path / "o"), "--atlas", str(tmp_path / "a.h5ad"))
    assert r.returncode != 0 and "--sample" in r.stderr and "--index" in r.stderr and "Traceback" not in r.stderr
    r = _cli("--index", "1", "--out-dir", str(tmp_path / "o"), "--atlas", str(tmp_path / "a.h5ad"))
    assert r.returncode != 0 and "--sif" in r.stderr and "Traceback" not in r.stderr


def test_cli_names_the_variable_when_the_inputs_directory_is_missing(tmp_path):
    _atlas_file(tmp_path / "a.h5ad")
    r = _cli("--index", "1", "--sif", "x.sif", "--out-dir", str(tmp_path / "o"), "--atlas", str(tmp_path / "a.h5ad"))
    assert r.returncode != 0 and "HNSCOPE_INPUTS_DIR" in r.stderr and "--cellranger-dir" in r.stderr and "Traceback" not in r.stderr


# ===========================================================================
# (f) one panel sample end to end, with a stand-in for the apptainer image
# ===========================================================================
FAKE_APPTAINER = '''#!/usr/bin/env python3
"""Stand-in for `apptainer exec --cleanenv -B ... numbat.sif Rscript ...`: writes what the two R steps would."""
import gzip, sys
a = sys.argv[1:]
def opt(name):
    return a[a.index(name) + 1]
if "/numbat/inst/bin/pileup_and_phase.R" in a:
    cells = [l.strip() for l in gzip.open(opt("--barcodes"), "rt") if l.strip()]
    with gzip.open(f"{opt('--outdir')}/{opt('--label')}_allele_counts.tsv.gz", "wt") as fh:
        fh.write("cell\\tsnp\\n" + "".join(f"{c}\\trs1\\n" for c in cells))
else:                                                       # the run_numbat.R runner
    runner = next(x for x in a if x.endswith("run_numbat.R"))
    count_mat, _allele, _annot, out_dir = a[a.index(runner) + 1:a.index(runner) + 5]
    cells = gzip.open(count_mat, "rt").readline().rstrip("\\n").split("\\t")[1:]
    with open(f"{out_dir}/clone_post_2.tsv", "w") as fh:
        fh.write("cell\\tp_cnv\\n" + "".join(f"{c}\\t{0.9 if i % 2 == 0 else 0.1}\\n" for i, c in enumerate(cells)))
'''


def test_one_sample_end_to_end_with_a_stand_in_for_the_image(tmp_path, monkeypatch):
    import gzip
    import json
    samples = ["S1", "S2"]
    cells = 6
    # make_unique-style names: a barcode seen in an earlier sample carries a "-1-1" style suffix in this one
    raw = [f"AAAC{i:02d}-1" for i in range(cells)]
    names = raw[:5] + [raw[5] + "-1"]                      # the last cell is mangled; its raw barcode is raw[5]
    n_obs = cells
    counts = sparse.csr_matrix(np.arange(n_obs * 4).reshape(n_obs, 4).astype(np.float32))
    comp = ["T_cell", "T_cell", "T_cell", "Epithelial", "Epithelial", "Epithelial"]
    obs = pd.DataFrame({"sample_id": pd.Categorical(["S1"] * n_obs), "consensus_coarse": pd.Categorical(comp)}, index=names)
    obs2 = pd.DataFrame({"sample_id": pd.Categorical(["S2"] * 2), "consensus_coarse": pd.Categorical(["T_cell", "Epithelial"])},
                        index=["ZZZ-1", "YYY-1"])
    a1 = ad.AnnData(X=counts.copy(), obs=obs, var=pd.DataFrame(index=[f"G{j}" for j in range(4)]))
    a1.layers["counts"] = counts
    a2 = ad.AnnData(X=sparse.csr_matrix((2, 4), dtype=np.float32), obs=obs2, var=a1.var)
    a2.layers["counts"] = sparse.csr_matrix((2, 4), dtype=np.float32)
    ad.concat([a1, a2], join="outer", index_unique=None).write_h5ad(tmp_path / "atlas.h5ad")
    outs = tmp_path / "cr" / "S1" / "outs"
    (outs / "filtered_feature_bc_matrix").mkdir(parents=True)
    (outs / "possorted_genome_bam.bam").write_bytes(b"")
    with gzip.open(outs / "filtered_feature_bc_matrix" / "barcodes.tsv.gz", "wt") as fh:
        fh.write("\n".join(raw) + "\n")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "apptainer").write_text(FAKE_APPTAINER)
    (bindir / "apptainer").chmod(0o755)
    import os
    r = _cli("--sample", "S1", "--allow-any-sample", "--atlas", str(tmp_path / "atlas.h5ad"), "--out-dir", str(tmp_path / "o"),
             "--cellranger-dir", str(tmp_path / "cr"), "--sif", "img.sif", "--ncores", "1",
             env={"PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}"})
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    out = ad.read_h5ad(tmp_path / "o" / "validation" / "numbat_out" / "S1.cnv.h5ad")
    assert out.n_obs == cells and set(out.obs.sample_id.astype(str)) == {"S1"}
    mc = out.obs["malignant_call"].astype(str).tolist()
    # cells 0..5 -> p_cnv 0.9 (aneuploid) at even positions of the de-mangled barcode order; only epithelial cells can be malignant
    assert mc[:3] == ["T_cell"] * 3
    assert mc[3:] == ["normal_epithelial", "malignant", "normal_epithelial"]     # positions 3, 4, 5 -> odd, even, odd
    assert out.obs["cnv_aneuploid"].tolist() == [True, False, True, False, True, False]
    rep = tmp_path / "o" / "validation" / "numbat_work" / "numbat" / "S1" / "report" / "stats"
    info = json.loads((rep / "cnv_run_info.json").read_text())
    assert info["sample"] == "S1" and info["n_malignant"] == 1 and info["n_internal_reference_cells"] == 0
    assert info["used_builtin_reference_fallback"] is True                       # 3 non-epithelial cells < 50
    assert not (tmp_path / "o" / "validation" / "stats").exists()               # nothing lands in stats/


def test_a_sample_outside_the_panel_is_refused_unless_allowed(tmp_path):
    _atlas_file(tmp_path / "a.h5ad")
    r = _cli("--sample", "S1", "--sif", "x.sif", "--atlas", str(tmp_path / "a.h5ad"), "--out-dir", str(tmp_path / "o"),
             "--cellranger-dir", str(tmp_path / "cr"))
    assert r.returncode != 0 and "not in the validation panel" in r.stderr and "--allow-any-sample" in r.stderr
    assert "Traceback" not in r.stderr and not (tmp_path / "o").exists()
    # a panel sample passes that check (it then stops on the missing Cell Ranger files)
    r = _cli("--sample", cnv.panel_samples()[0], "--sif", "x.sif", "--atlas", str(tmp_path / "a.h5ad"), "--out-dir", str(tmp_path / "o"),
             "--cellranger-dir", str(tmp_path / "cr"))
    assert "not in the validation panel" not in r.stderr and "missing BAM" in r.stderr
