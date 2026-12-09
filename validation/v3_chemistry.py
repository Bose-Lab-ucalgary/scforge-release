#!/usr/bin/env python3
"""V3 — HPV detection among author-positive samples by kit, saturation and depth.

Reports HPV detection among author-positive samples (the fraction showing detectable HPV
expression), by kit, saturation and depth, broken down by:

  * chemistry: the 10x kit (3prime_v2, 3prime_v3, 5prime) and its class (3' vs 5'),
    from the release metadata `chemistry_kit`, i.e. the chemistry Cell
    Ranger itself used for each released matrix; the script does not read the atlas obs
    `chemistry` column.
  * sequencing_saturation bins (obs `sequencing_saturation`, a '%' string)
  * sequencing depth proxy (per-sample median obs `n_genes_by_counts`)

Obs supplies the measurements (saturation, genes, viral UMIs); the release metadata
supplies the labels (hpv_status, chemistry_kit), joined on sample_id. "Detectable
HPV" = sample-level hpv_total_umis > 0 (the ANY gate).

Metadata: metadata_master_full.tsv of the release ($HNSCOPE_METADATA_DIR, --meta-dir,
or $HNSCOPE_RELEASE_DIR/metadata). The script stops if that directory lacks the tables it reads
(scforge.release_tables.assert_tables) or if an atlas sample lacks a
kit or is missing from the master, so a stale link cannot produce a plausible table.

Writes (under <out-dir>/validation):
  stats/v3_chemistry_by_chemistry.tsv   (level chem_class | kit; every kit listed)
  stats/v3_chemistry_by_saturation.tsv
  stats/v3_chemistry_by_depth.tsv
  stats/v3_chemistry_per_sample.tsv     (one row per atlas sample: label, kit, bins, detection)
  stats/v3_chemistry_summary.json       (incl. the metadata path and its sha256)
  figures/v3_chemistry_sensitivity.png

GATE: PASS iff the script runs and reports per-chemistry sensitivity for the
clinically-positive samples (it is descriptive; there is no pass/fail biology
threshold — failure means it could not compute the stratification).

Usage:  v3_chemistry.py [--atlas FILE] [--out-dir DIR] [--meta-dir DIR]

Fig. 1e reads the by_depth / by_saturation / per_sample tables.
"""
import argparse
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import h5py

from scforge import validation_io as vio
from scforge.utils import sha256_file

KIT_CLASS = {"3prime_v2": "3prime", "3prime_v3": "3prime", "5prime": "5prime"}
SAT_BINS = [0, 30, 50, 70, 85, 100]
SAT_LABELS = ["<30", "30-50", "50-70", "70-85", "85-100"]
DEPTH_BINS = [0, 500, 1000, 1500, 2000, 1e9]
DEPTH_LABELS = ["<500", "500-1k", "1k-1.5k", "1.5k-2k", ">2k"]


def pct_to_float(s):
    try:
        return float(str(s).replace("%", "").replace(",", "").strip())
    except Exception:
        return np.nan


def main(atlas=None, out_dir=None, meta_dir=None):
    # ---- labels: the release master, checked before anything is read ----
    meta, META_TSV = vio.load_master(meta_dir)
    meta = meta.dropna(subset=["sample_id"])
    if meta.sample_id.duplicated().any():
        sys.exit(f"{META_TSV}: duplicated sample_id "
                 f"{meta.sample_id[meta.sample_id.duplicated()].tolist()[:5]}")
    meta_sha = sha256_file(META_TSV)
    print(f"metadata: {META_TSV.resolve()}  sha256 {meta_sha[:16]}", flush=True)
    h5 = vio.atlas_path(atlas)
    out_root = vio.out_dir(out_dir)

    with h5py.File(h5, "r") as f:
        sid = vio.read_obs_col(f, "sample_id").astype(str)
        sat = vio.read_obs_col(f, "sequencing_saturation").astype(str)
        ngenes = vio.read_obs_col(f, "n_genes_by_counts").astype(float)
        umis = vio.read_obs_col(f, "hpv_total_umis").astype(float)

    cell = pd.DataFrame({"sample_id": sid,
                         "saturation": [pct_to_float(s) for s in sat],
                         "n_genes": ngenes, "hpv_total_umis": umis})
    # per-sample collapse (saturation/umis are sample-broadcast; n_genes is per-cell -> median)
    samp = cell.groupby("sample_id").agg(
        saturation=("saturation", "first"),
        hpv_total_umis=("hpv_total_umis", "first"),
        median_n_genes=("n_genes", "median"),
    ).reset_index()
    samp["hpv_detected"] = samp["hpv_total_umis"] > 0

    clin = meta[["sample_id", "hpv_status", "chemistry_kit"]]
    samp = samp.merge(clin, on="sample_id", how="left", indicator=True)
    absent = samp.loc[samp["_merge"] != "both", "sample_id"].tolist()
    if absent:
        sys.exit(f"{len(absent)} atlas sample(s) are not in {META_TSV.name}: {absent[:5]}")
    samp = samp.drop(columns="_merge")
    nokit = samp.loc[~samp["chemistry_kit"].isin(KIT_CLASS), "sample_id"].tolist()
    if nokit:
        # no silent 'other' class: a sample without a known kit stops the run
        sys.exit(f"{len(nokit)} atlas sample(s) have no known chemistry_kit "
                 f"({sorted(set(samp.chemistry_kit.dropna()) - set(KIT_CLASS))}): {nokit[:5]}")
    samp["chem_class"] = samp["chemistry_kit"].map(KIT_CLASS)
    samp["saturation_bin"] = pd.cut(samp["saturation"], bins=SAT_BINS, labels=SAT_LABELS,
                                    include_lowest=True)
    samp["depth_bin"] = pd.cut(samp["median_n_genes"], bins=DEPTH_BINS, labels=DEPTH_LABELS,
                               include_lowest=True)

    pos = samp[samp["hpv_status"] == "Positive"].copy()
    print(f"atlas samples: {len(samp)} | clinically positive: {len(pos)} | "
          f"detected: {int(pos.hpv_detected.sum())}", flush=True)

    def sens_table(df, key, bins=None, labels=None):
        d = df.copy()
        if bins is not None:
            d[key] = pd.cut(d[key], bins=bins, labels=labels, include_lowest=True)
        g = d.groupby(key, observed=True).agg(
            n_clinical_pos=("sample_id", "count"),
            n_hpv_detected=("hpv_detected", "sum"),
        ).reset_index()
        g["sensitivity"] = (g["n_hpv_detected"] / g["n_clinical_pos"]).round(4)
        return g

    def per_kit(df, key, levels):
        # every level is listed, also those with no positive sample (n = 0, no sensitivity)
        g = sens_table(df, key).set_index(key).reindex(levels)
        g[["n_clinical_pos", "n_hpv_detected"]] = g[["n_clinical_pos", "n_hpv_detected"]].fillna(0).astype(int)
        return g.reset_index()

    by_chem = per_kit(pos, "chem_class", sorted(set(KIT_CLASS.values()))).rename(
        columns={"chem_class": "stratum"})
    by_chem.insert(0, "level", "chem_class")
    by_kit = per_kit(pos, "chemistry_kit", list(KIT_CLASS)).rename(
        columns={"chemistry_kit": "stratum"})
    by_kit.insert(0, "level", "kit")
    by_sat = sens_table(pos, "saturation", bins=SAT_BINS, labels=SAT_LABELS)
    by_depth = sens_table(pos, "median_n_genes", bins=DEPTH_BINS, labels=DEPTH_LABELS)

    # pd.cut / groupby drop a sample whose saturation or depth is missing without a word:
    # every clinically-positive sample must land in exactly one bin of each table, and a
    # refused run writes nothing
    for nm, tab in (("saturation", by_sat), ("depth", by_depth), ("kit", by_kit)):
        if int(tab["n_clinical_pos"].sum()) != len(pos):
            sys.exit(f"by_{nm}: {int(tab['n_clinical_pos'].sum())} of {len(pos)} "
                     "clinically-positive samples binned")

    out_stats, out_fig = vio.validation_dirs(out_root)
    samp[["sample_id", "hpv_status", "chemistry_kit", "chem_class", "saturation",
          "saturation_bin", "median_n_genes", "depth_bin", "hpv_total_umis", "hpv_detected"]
         ].to_csv(out_stats / "v3_chemistry_per_sample.tsv", sep="\t", index=False)
    pd.concat([by_chem, by_kit], ignore_index=True).to_csv(
        out_stats / "v3_chemistry_by_chemistry.tsv", sep="\t", index=False)
    by_sat.to_csv(out_stats / "v3_chemistry_by_saturation.tsv", sep="\t", index=False)
    by_depth.to_csv(out_stats / "v3_chemistry_by_depth.tsv", sep="\t", index=False)

    print("\nBy chemistry class:\n", by_chem.to_string(index=False), flush=True)
    print("\nBy kit:\n", by_kit.to_string(index=False), flush=True)
    print("\nBy saturation:\n", by_sat.to_string(index=False), flush=True)
    print("\nBy depth:\n", by_depth.to_string(index=False), flush=True)

    def _f(x):
        return None if pd.isna(x) else float(x)

    ran_ok = len(by_chem) > 0 and "sensitivity" in by_chem.columns
    summary = {
        "n_atlas_samples": int(len(samp)),
        "n_clinical_positive": int(len(pos)),
        "n_hpv_detected_among_clinical_positive": int(pos["hpv_detected"].sum()),
        "per_chemistry_class_sensitivity": {
            str(r["stratum"]): _f(r["sensitivity"]) for _, r in by_chem.iterrows()},
        "per_kit_sensitivity": {
            str(r["stratum"]): _f(r["sensitivity"]) for _, r in by_kit.iterrows()},
        "per_kit_counts": {
            str(r["stratum"]): [int(r["n_hpv_detected"]), int(r["n_clinical_pos"])]
            for _, r in by_kit.iterrows()},
        "detectable_gate": "hpv_total_umis > 0 (the ANY gate)",
        "metadata_table": str(META_TSV),
        "metadata_sha256": meta_sha,
        "GATE_PASS": bool(ran_ok),
    }
    json.dump(summary, open(out_stats / "v3_chemistry_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1), flush=True)

    # ---- figure ------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, df, key, title in [
            (axes[0], by_kit, "stratum", "by kit"),
            (axes[1], by_sat, "saturation", "by saturation bin"),
            (axes[2], by_depth, "median_n_genes", "by depth (median genes/cell)"),
        ]:
            lab = df[key].astype(str)
            ax.bar(range(len(df)), df["sensitivity"].fillna(0), color="#8e44ad")
            ax.set_xticks(range(len(df)))
            ax.set_xticklabels(lab, rotation=45, ha="right", fontsize=8)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("HPV detection sensitivity (clin+)")
            ax.set_title(title)
            for xi, (n, s) in enumerate(zip(df["n_clinical_pos"], df["sensitivity"].fillna(0))):
                ax.text(xi, s + 0.02, f"n={int(n)}", ha="center", fontsize=7)
        fig.suptitle("HPV detection sensitivity in clinically-positive samples")
        fig.tight_layout()
        fig.savefig(out_fig / "v3_chemistry_sensitivity.png", dpi=130)
        plt.close(fig)
    except Exception as e:
        print(f"[warn] figure skipped: {e}", flush=True)

    print(f"GATE: {'PASS' if ran_ok else 'FAIL'} (per-chemistry sensitivity reported)",
          flush=True)
    print("V3_CHEMISTRY_DONE", flush=True)
    return 0 if ran_ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    vio.add_io_args(ap, metadata=True)
    a = ap.parse_args()
    try:
        rc = main(a.atlas, a.out_dir, a.meta_dir)
    except vio.MissingInput as e:
        sys.exit(f"error: {e}")
    sys.exit(rc)
