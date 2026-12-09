"""The heavy validation steps (CellTypist, scib-metrics, faiss + Leiden, AUROC on X) run end to end on a small synthetic atlas.

This checks that each step reads the atlas through scforge.validation_io, writes its outputs under <out>/validation/stats and
finishes; it does not check the biology (the synthetic data has an easy, planted structure). Skipped when a heavy
dependency is not installed.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

ad = pytest.importorskip("anndata")
pytest.importorskip("celltypist")
pytest.importorskip("scib_metrics")
pytest.importorskip("faiss")
pytest.importorskip("leidenalg")

REPO = Path(__file__).resolve().parents[2]
VAL = REPO / "validation"
COMPS = np.array(["T_cell", "Myeloid", "Epithelial", "B_cell", "Fibroblast", "Endothelial", "NK", "Mast"])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from scforge.config import COARSE_CELL_TYPES, HNSCC_MARKERS
    root = tmp_path_factory.mktemp("heavy")
    rng = np.random.default_rng(0)
    genes = sorted({g for v in HNSCC_MARKERS.values() for g in v})[:300] + [f"X{i}" for i in range(100)]

    def expression(labels, comps):
        x = rng.poisson(0.3, size=(len(labels), len(genes))).astype(np.float32)
        for c in comps:
            for ct, mk in HNSCC_MARKERS.items():
                if COARSE_CELL_TYPES.get(ct) == c:
                    ix = [genes.index(g) for g in mk if g in genes]
                    x[np.ix_(labels == c, ix)] += rng.poisson(3, size=((labels == c).sum(), len(ix)))
        return sp.csr_matrix(np.log1p(x))

    n = 3000
    lab = COMPS[rng.integers(0, len(COMPS), n)]
    study = np.array([f"GSE{i % 5}" for i in range(n)])
    obs = pd.DataFrame({"sample_id": [f"S{i % 20}" for i in range(n)], "study_accession": study, "geo_series": study,
                        "consensus_coarse": lab, "marker_coarse": lab, "celltypist_coarse": lab,
                        "celltypist_HNSCC_predicted_labels": lab, "popv_coarse": "Unknown"}, index=[f"c{i}" for i in range(n)])
    for c in obs.columns:
        obs[c] = obs[c].astype("category")
    a = ad.AnnData(X=expression(lab, COMPS), obs=obs, var=pd.DataFrame(index=genes))
    a.obsm["X_scVI"] = rng.normal(size=(n, 10)).astype(np.float32) + np.eye(len(COMPS), 10)[[list(COMPS).index(x) for x in lab]] * 3
    a.obsm["X_harmony"] = rng.normal(size=(n, 10)).astype(np.float32)
    a.write_h5ad(root / "atlas.h5ad")
    m = 2000
    ref_lab = np.array(["Epithelial", "Fibroblast", "T_cell"])[rng.integers(0, 3, m)]
    ref = ad.AnnData(X=expression(ref_lab, ["Epithelial", "Fibroblast", "T_cell"]),
                     obs=pd.DataFrame({"study": "GSE103322", "harmonized_coarse": ref_lab}, index=[f"r{i}" for i in range(m)]),
                     var=pd.DataFrame(index=genes))
    ref.write_h5ad(root / "ref.h5ad")
    return dict(atlas=root / "atlas.h5ad", ref=root / "ref.h5ad", out=root / "out")


def run(script, world, *extra, ok=(0, 1)):
    env = {k: v for k, v in os.environ.items() if not k.startswith("HNSCOPE_")}
    env["PYTHONPATH"] = str(REPO)
    r = subprocess.run([sys.executable, str(VAL / f"{script}.py"), "--atlas", str(world["atlas"]), "--out-dir", str(world["out"]), *extra],
                       capture_output=True, text=True, env=env)
    assert r.returncode in ok and "Traceback" not in r.stderr, r.stdout[-600:] + r.stderr[-1500:]
    return r


def stats(world):
    return world["out"] / "validation" / "stats"


def test_marker_auroc(world):
    run("v2_marker_auroc", world)
    df = pd.read_csv(stats(world) / "marker_auroc.csv")
    assert {"celltype", "level", "coarse", "auroc"} <= set(df.columns) and df.auroc.max() > 0.9


def test_loso_scores_every_held_out_study(world):
    run("v2_loso", world)
    conc = pd.read_csv(stats(world) / "loso_concordance.csv")
    assert sorted(conc.study) == [f"GSE{i}" for i in range(5)] and (conc.accuracy > 0.9).all()
    assert (stats(world) / "loso_per_compartment.csv").exists()


def test_puram_transfer_with_a_reference_option(world):
    run("v2_puram_transfer", world, "--reference", str(world["ref"]))
    df = pd.read_csv(stats(world) / "puram_transfer_concordance.csv")
    assert set(df.reference) == {"consensus_coarse", "marker_coarse_INDEPENDENT"} and (stats(world) / "puram_transfer_summary.json").exists()


def test_puram_transfer_without_the_reference_names_the_variable(world):
    env = {k: v for k, v in os.environ.items() if not k.startswith("HNSCOPE_")}
    env["PYTHONPATH"] = str(REPO)
    r = subprocess.run([sys.executable, str(VAL / "v2_puram_transfer.py"), "--atlas", str(world["atlas"]), "--out-dir", str(world["out"] / "x")],
                       capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "HNSCOPE_INPUTS_DIR" in r.stderr and "Traceback" not in r.stderr


def test_scib_scores_both_embeddings(world):
    run("v2_scib", world)
    df = pd.read_csv(stats(world) / "scib_metrics.csv")
    assert set(df.embedding) == {"X_scVI", "X_harmony"} and "NMI" in set(df.metric)
    assert df[df.metric == "kBET"]["value"].notna().any()                # the acceptance rate of scib_metrics.kbet is read from its tuple


def test_immune_subtypes_write_a_positional_label_table(world):
    run("v1_immune_subtypes", world)
    l2 = pd.read_parquet(stats(world) / "l2_subtype.parquet")
    assert len(l2) == 3000 and {"l2_subtype", "l2_compartment"} <= set(l2.columns)
    assert (stats(world) / "l2_subtype_gate.csv").exists() and (stats(world) / "l2_composition.csv").exists()
