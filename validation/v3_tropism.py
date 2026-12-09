#!/usr/bin/env python3
"""V3b — HPV-infected cells by Numbat group.

Crosses per-cell HPV infection (v3_percell_tag -> hpv_percell_obs.parquet) with Numbat
malignant/normal-epithelial calls (validation/numbat_out/*.cnv.h5ad), restricted to
the 12 CNV-profiled samples. Cells are grouped malignant / normal_epithelial / immune_stroma.

Reports, within the Numbat-profiled cells:
  * tropism: of HPV-infected cells, the % that are malignant vs normal-epi vs immune/stroma
  * % of malignant cells infected vs % of non-malignant cells infected -> enrichment (odds ratio)
  * HPV UMI density (mean hpv_umi_percell) per group
GATE PASS iff infected cells are enriched in malignant over non-malignant (OR>1, Fisher p<0.05)
AND the malignant group carries the majority of infected epithelial cells.
READ-ONLY. Usage: v3_tropism.py [--out-dir DIR]
Reads <out-dir>/validation/stats/hpv_percell_obs.parquet (v3_percell_tag.py) and <out-dir>/validation/numbat_out/*.cnv.h5ad (numbat_12.py).
"""
import argparse, sys, json
from pathlib import Path
import numpy as np, pandas as pd, h5py
from scipy.stats import fisher_exact

from scforge import validation_io as vio

ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
vio.add_io_args(ap, atlas=False)
ARGS = ap.parse_args()
try:
    R = vio.out_dir(ARGS.out_dir)
except vio.MissingInput as e:
    sys.exit(f"error: {e}")
NUMBAT = R / "validation/numbat_out"
PARQUET = R / "validation/stats/hpv_percell_obs.parquet"
for _needed in (PARQUET, NUMBAT):
    if not _needed.exists():
        sys.exit(f"error: {_needed} not found; run v3_percell_tag.py and numbat_12.py first (docs/validation.md)")
OUT, FIG = vio.validation_dirs(R)


# --- per-cell HPV (atlas-wide) -------------------------------------------------
hp = pd.read_parquet(PARQUET)  # cell_id, sample_id, hpv_umi_percell, hpv_cell_infected
hp_key = hp.set_index(["sample_id", "cell_id"])
print(f"per-cell HPV rows: {len(hp):,}", flush=True)

# --- Numbat malignant calls for the 12 profiled samples ------------------------
rows = []
for p in sorted(NUMBAT.glob("*.cnv.h5ad")):
    with h5py.File(p, "r") as f:
        names = vio.obs_index(f); mc = vio.read_obs_col(f, "malignant_call"); sid = vio.read_obs_col(f, "sample_id")
    rows.append(pd.DataFrame({"sample_id": sid, "cell_id": names, "malignant_call": mc}))
nb = pd.concat(rows, ignore_index=True)
print(f"Numbat-profiled cells: {len(nb):,} across {nb.sample_id.nunique()} samples", flush=True)

# --- join on (sample_id, cell_id) ---------------------------------------------
nb = nb.set_index(["sample_id", "cell_id"])
j = nb.join(hp_key[["hpv_umi_percell", "hpv_cell_infected"]], how="inner").reset_index()
match_rate = len(j) / len(nb)
print(f"joined (sample,cell): {len(j):,} cells ({100*match_rate:.1f}% of Numbat cells matched HPV table)", flush=True)
if match_rate < 0.8:
    print(f"WARNING: low join match rate {match_rate:.2f} — barcode-suffix mismatch?", flush=True)

# --- group into malignant / normal_epithelial / immune_stroma ------------------
def group(mc):
    if mc == "malignant": return "malignant"
    if mc == "normal_epithelial": return "normal_epithelial"
    return "immune_stroma"
j["grp"] = j["malignant_call"].map(group)
j["infected"] = j["hpv_cell_infected"].astype(bool)

# tropism: where do infected cells live?
inf = j[j.infected]
tropism = (inf.grp.value_counts(normalize=True) * 100).round(1).to_dict()
inf_counts = inf.grp.value_counts().to_dict()

# enrichment: malignant vs non-malignant infection rate
mal = j[j.grp == "malignant"]; nonmal = j[j.grp != "malignant"]
a = int(mal.infected.sum()); b = int((~mal.infected).sum())
c = int(nonmal.infected.sum()); d = int((~nonmal.infected).sum())
OR, p = fisher_exact([[a, b], [c, d]])
mal_rate = 100 * a / (a + b) if (a + b) else 0.0
nonmal_rate = 100 * c / (c + d) if (c + d) else 0.0

# epithelial split: of infected EPITHELIAL cells, % malignant
epi = inf[inf.grp.isin(["malignant", "normal_epithelial"])]
pct_inf_epi_malignant = 100 * (epi.grp == "malignant").mean() if len(epi) else float("nan")

# UMI density per group
umi_density = j.groupby("grp")["hpv_umi_percell"].mean().round(3).to_dict()

gate = bool(OR > 1 and p < 0.05 and (pct_inf_epi_malignant >= 50))

summary = {
    "n_numbat_cells": int(len(nb)), "n_joined": int(len(j)), "join_match_rate": round(match_rate, 4),
    "n_infected_cells_in_panel": int(j.infected.sum()),
    "tropism_pct_of_infected_cells": tropism, "infected_cell_counts_by_group": inf_counts,
    "malignant_infection_rate_pct": round(mal_rate, 3),
    "nonmalignant_infection_rate_pct": round(nonmal_rate, 3),
    "odds_ratio_malignant_vs_not": round(float(OR), 3), "fisher_p": float(p),
    "pct_infected_epithelial_that_are_malignant": round(float(pct_inf_epi_malignant), 1),
    "hpv_umi_density_per_cell_by_group": umi_density,
    "GATE_PASS": gate,
}
json.dump(summary, open(OUT / "v3_tropism_summary.json", "w"), indent=1)
pd.DataFrame([{"group": g, "n_cells": int((j.grp == g).sum()),
               "n_infected": int(j[j.grp == g].infected.sum()),
               "infection_rate_pct": round(100 * j[j.grp == g].infected.mean(), 3),
               "mean_hpv_umi_percell": round(j[j.grp == g].hpv_umi_percell.mean(), 3)}
              for g in ["malignant", "normal_epithelial", "immune_stroma"]]).to_csv(
    OUT / "v3_tropism_by_group.tsv", sep="\t", index=False)

print(json.dumps(summary, indent=1), flush=True)
print(f"GATE v3_tropism: {'PASS' if gate else 'FAIL'}", flush=True)
print("V3_TROPISM_DONE", flush=True)
sys.exit(0 if gate else 1)          # a gate that is not met exits 1 after every output is written
