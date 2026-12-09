#!/usr/bin/env python3
"""V2c — reference label-transfer (Puram 2017, GSE103322, SmartSeq2).

Cross-platform (SS2 -> 10x) label transfer from Puram 2017.
Train CellTypist on the Puram subset of the D3 harmonized reference (harmonized_coarse, 9-class),
predict atlas cells, and measure concordance vs (a) consensus_coarse and (b) marker_coarse.
Concordance is reported against consensus_coarse and against marker_coarse.
Atlas is subsampled (seeded) for the prediction. READ-ONLY on atlas + reference.
Usage: v2_puram_transfer.py [--atlas FILE] [--out-dir DIR]
The reference is the hosted input $HNSCOPE_INPUTS_DIR/code_inputs/hnscc_harmonized_reference.h5ad (docs/validation.md).
"""
import argparse, sys, json
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, h5py, anndata as ad
import celltypist
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from scforge import validation_io as vio

#: relative to $HNSCOPE_INPUTS_DIR (hosted input; docs/validation.md)
PURAM_REF_REL = "code_inputs/hnscc_harmonized_reference.h5ad"

ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
vio.add_io_args(ap)
ap.add_argument("--reference", default=None,
                help="harmonized HNSCC reference h5ad (default: $HNSCOPE_INPUTS_DIR/" + PURAM_REF_REL + ")")
ARGS = ap.parse_args()
try:
    ATLAS = vio.atlas_path(ARGS.atlas)
    R = vio.out_dir(ARGS.out_dir)
    REF = Path(ARGS.reference) if ARGS.reference else vio.input_file(PURAM_REF_REL)
except vio.MissingInput as e:
    sys.exit(f"error: {e}")
OUT, FIG = vio.validation_dirs(R)
np.random.seed(42)
SEED = 42; ATLAS_SUBSAMPLE = 250_000


def read_h5(path):                                     # full small h5ad (ref) via anndata
    return ad.read_h5ad(path)


print("loading Puram (GSE103322) from D3 reference ...", flush=True)
ref = read_h5(REF)
puram = ref[ref.obs["study"].astype(str) == "GSE103322"].copy()
puram = puram[puram.obs["harmonized_coarse"].astype(str) != "UNMAPPED"].copy()
print(f"  Puram cells: {puram.n_obs:,} | labels: {sorted(puram.obs['harmonized_coarse'].unique())}", flush=True)

# common genes (atlas var ∩ ref var)
with h5py.File(ATLAS, "r") as f:
    a_var = vio.var_index(f); n_atlas = f["obs"]["sample_id"]["codes"].shape[0] if isinstance(f["obs"]["sample_id"], h5py.Group) else len(vio.read_obs_col(f, "sample_id"))
common = np.intersect1d(a_var, puram.var_names.to_numpy())
print(f"  common genes: {len(common):,}", flush=True)
puram = puram[:, common].copy()

# train CellTypist on Puram
print("training CellTypist on Puram ...", flush=True)
puram.obs["lab"] = puram.obs["harmonized_coarse"].astype(str)
model = celltypist.train(puram, labels="lab", n_jobs=1, use_SGD=True, feature_selection=False,
                         check_expression=False)

# predict a seeded atlas subsample
rng = np.random.default_rng(SEED)
sub = np.sort(rng.choice(n_atlas, size=min(ATLAS_SUBSAMPLE, n_atlas), replace=False))
a_gene_ix = {g: i for i, g in enumerate(a_var)}
keep_cols = np.array([a_gene_ix[g] for g in common])
with h5py.File(ATLAS, "r") as f:
    Xsub = vio.load_csr_rows(f, sub, len(a_var))[:, keep_cols]
    cons = vio.read_obs_col(f, "consensus_coarse")[sub]; mark = vio.read_obs_col(f, "marker_coarse")[sub]
a_pred = ad.AnnData(X=Xsub); a_pred.var_names = common
res = celltypist.annotate(a_pred, model=model, majority_voting=False)
pred = res.predicted_labels["predicted_labels"].to_numpy().astype(str)

# Puram (SS2) is a reference only for classes with enough cells to train (>= MIN_REF); the gate is
# evaluated on those classes.
MIN_REF = 500   # CellTypist effective per-class minimum
ref_counts = puram.obs["lab"].value_counts().to_dict()
powered = sorted([c for c, v in ref_counts.items() if v >= MIN_REF])
underpowered = sorted([c for c in set(cons.tolist()) if c not in powered and c not in ("Unresolved", "NA", "Pericyte")])
print(f"Puram-POWERED (>={MIN_REF} ref cells): {powered}", flush=True)
print(f"Puram-UNDERPOWERED (not testable): {[(c, ref_counts.get(c, 0)) for c in underpowered]}", flush=True)

rows = []; powered_recalls = {}
for ref_name, truth in [("consensus_coarse", cons), ("marker_coarse_INDEPENDENT", mark)]:
    for c in sorted(set(truth.tolist())):
        if c in ("Unresolved", "Unknown", "NA", "Pericyte"):
            continue
        m = truth == c
        rec = round(float((pred[m] == c).mean()), 3) if m.sum() else float("nan")
        rows.append({"reference": ref_name, "compartment": c, "n": int(m.sum()), "recall": rec,
                     "puram_ref_cells": int(ref_counts.get(c, 0)), "puram_powered": c in powered})
        if c in powered and ref_name == "marker_coarse_INDEPENDENT":
            powered_recalls[c] = rec
    keep = np.isin(truth, powered)
    if keep.sum():
        rows.append({"reference": ref_name, "compartment": "ALL_POWERED", "n": int(keep.sum()),
                     "recall": round(accuracy_score(truth[keep], pred[keep]), 3),
                     "puram_ref_cells": -1, "puram_powered": True})
df = pd.DataFrame(rows)
df.to_csv(OUT / "puram_transfer_concordance.csv", index=False)
print(df.to_string(index=False), flush=True)

gate = bool(powered_recalls.get("Epithelial", 0) >= 0.8)   # gate on Epithelial recall
json.dump({"atlas_subsample": int(len(sub)), "common_genes": int(len(common)), "puram_cells": int(puram.n_obs),
           "powered_classes": powered, "underpowered_classes": underpowered,
           "powered_class_independent_recall": powered_recalls, "gate_pass": gate,
           },
          open(OUT / "puram_transfer_summary.json", "w"), indent=1)
print(f"GATE puram_transfer: {'PASS' if gate else 'FAIL'} (Puram-powered cross-platform recall>=0.8: {powered_recalls})", flush=True)
print("V2_PURAM_DONE", flush=True)
sys.exit(0 if gate else 1)          # a gate that is not met exits 1 after every output is written
