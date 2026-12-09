#!/usr/bin/env python3
"""V1a — consensus confidence tiers of the marker score and the custom HNSCC CellTypist model.

Three coarse label sets are compared per cell:
  1. marker_coarse                        (marker-score voter)
  2. celltypist_coarse                    (custom HNSCC CellTypist model: probability-gated, majority-voted label)
  3. celltypist_HNSCC_predicted_labels    (custom HNSCC CellTypist model: raw per-cell prediction)
popV is excluded when popv_coarse is constant ('Unknown' for every cell): it carries no label.

Per cell: agreement among the three label sets -> HIGH (3/3 agree), MEDIUM (2/3), LOW (no majority).
Per compartment: % of cells reaching HIGH and % reaching at least MEDIUM; overall: a Fleiss-type kappa across the label sets.

Reads obs ONLY (no X). Writes validation/stats/consensus_tiers_{per_compartment.csv,summary.json} and an obs-ready
parquet of (consensus3_label, consensus3_conf, consensus3_nagree) for the X-safe obs append.
Usage: v1_consensus_tiers.py [--atlas FILE] [--out-dir DIR]
"""
import argparse, sys, json
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd, h5py

from scforge import validation_io as vio

ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
vio.add_io_args(ap)
ARGS = ap.parse_args()
try:
    H5 = vio.atlas_path(ARGS.atlas)
    R = vio.out_dir(ARGS.out_dir)
except vio.MissingInput as e:
    sys.exit(f"error: {e}")
OUT, FIG = vio.validation_dirs(R)
COARSE_UNK = {"Unknown", "Unresolved", "NA", "nan", ""}


with h5py.File(H5, "r") as f:
    voters = {
        "marker": vio.read_obs_col(f, "marker_coarse"),
        "hnscc_celltypist_gated": vio.read_obs_col(f, "celltypist_coarse"),
        "hnscc_celltypist_raw": vio.read_obs_col(f, "celltypist_HNSCC_predicted_labels"),
    }
    compartment = vio.read_obs_col(f, "consensus_coarse")          # reference grouping
    popv = vio.read_obs_col(f, "popv_coarse")
n = len(compartment)
print(f"{n:,} cells | popV informative? {len(set(popv.tolist()))>1} (excluded if degenerate)", flush=True)

# --- vectorized agreement via a single (n, n_cat) scatter-add counts matrix ---
cats = sorted({x for x in np.concatenate(list(voters.values())) if x not in COARSE_UNK})
cat_ix = {c: i for i, c in enumerate(cats)}
ncat = len(cats)


def codes(arr):                                        # label array -> int code (-1 for unknown)
    return np.array([cat_ix.get(x, -1) for x in arr], dtype=np.int64)


code_arrs = [codes(voters[k]) for k in ("marker", "hnscc_celltypist_gated", "hnscc_celltypist_raw")]
counts = np.zeros((n, ncat), dtype=np.int16)
rng = np.arange(n)
for ca in code_arrs:
    ok = ca >= 0
    np.add.at(counts, (rng[ok], ca[ok]), 1)
nagree = counts.max(1).astype(int)                     # votes for the modal informative label
modal = counts.argmax(1)
labels = np.where(nagree > 0, np.array(cats + ["NA"])[np.where(nagree > 0, modal, ncat)], "NA")
tier = np.where(nagree >= 3, "high", np.where(nagree == 2, "medium", "low"))
print("tier counts:", dict(Counter(tier.tolist())), flush=True)


def fleiss_kappa(mat):                                 # mat: (n_items, n_categories) counts
    n_items, n_cat = mat.shape; n_raters = mat.sum(1)
    valid = n_raters > 1
    mat = mat[valid]; n_raters = n_raters[valid]
    if len(mat) == 0:
        return float("nan")
    p_j = mat.sum(0) / mat.sum()
    P_i = ((mat ** 2).sum(1) - n_raters) / (n_raters * (n_raters - 1))
    P_bar = P_i.mean(); P_e = (p_j ** 2).sum()
    return float((P_bar - P_e) / (1 - P_e)) if P_e < 1 else float("nan")


# Per-compartment reliability = AGREEMENT RATE (NOT within-compartment Fleiss: labels are ~constant
# inside a compartment so chance-agreement ~1 and Fleiss is undefined/negative — a category error).
# The chance-corrected headline is the OVERALL Fleiss across all categories (summary.json). Per
# compartment we report the % of cells where all-3 / >=2 voters concur on that compartment's call.
rows = []
for comp in sorted(set(compartment.tolist())):
    if comp in COARSE_UNK:
        continue
    m = compartment == comp
    rows.append({"compartment": comp, "n_cells": int(m.sum()),
                 "pct_high_3of3": round(float((tier[m] == "high").mean()) * 100, 1),
                 "pct_medium_plus_2of3": round(float((tier[m] != "low").mean()) * 100, 1)})
df = pd.DataFrame(rows).sort_values("pct_high_3of3")    # weakest compartments first
df.to_csv(OUT / "consensus_tiers_per_compartment.csv", index=False)
print(df.to_string(index=False), flush=True)

summary = {"n_cells": n, "voters": list(voters), "popv_excluded_degenerate": bool(len(set(popv.tolist())) <= 1),
           "tier_counts": {k: int(v) for k, v in Counter(tier.tolist()).items()},
           "overall_fleiss_kappa": round(fleiss_kappa(counts), 3),
           "kappa_method": ("Fleiss-type κ with a VARIABLE rater count per cell (UNK/degenerate "
                            "votes dropped, so n_raters is 2 or 3) — the Conger generalization, not "
                            "textbook constant-n Fleiss; report as 'Fleiss-type κ (variable raters)'.")}
json.dump(summary, open(OUT / "consensus_tiers_summary.json", "w"), indent=1)
# obs-ready table for the X-safe append
pd.DataFrame({"consensus3_label": labels.astype(str), "consensus3_conf": tier,
              "consensus3_nagree": nagree}).to_parquet(OUT / "consensus3_obs.parquet")
print("WROTE consensus_tiers_per_compartment.csv + summary.json + consensus3_obs.parquet", flush=True)
print("V1A_DONE", flush=True)
