#!/usr/bin/env python3
"""V3 — HPV+ vs HPV- tumor-microenvironment composition contrast.

Tests whether immune/stromal compartment abundance differs between clinically
HPV-POSITIVE and HPV-NEGATIVE samples across the atlas membership. Unit of analysis
is the SAMPLE (per-sample compartment proportion), so the test is not inflated by
cell count — a per-sample proportion table + Mann-Whitney U per compartment
(two-sided), with a Benjamini-Hochberg FDR correction.

Compartments: obs `consensus_coarse` (coarse L1). If a finer L2 subtype table
exists at `<out-dir>/validation/stats/l2_subtype.parquet` (written by v1_immune_subtypes.py) (columns: a cell-id index or
`cell_id`, plus an `l2`/subtype column), the same contrast is also run at L2.

All obs-level — login-node safe, no X. The author-reported label (`hpv_status`) comes
from the release's metadata_master_full.tsv, joined on sample_id, not from the atlas obs.

Every labelled atlas sample is pooled here (tumour, adjacent normal, blood, lymph node,
...), unlike the tumour-tissue-only contrast computed in figures/fig5_validation.py.

Writes (under <out-dir>/validation):
  stats/v3_tme_per_sample_proportions.tsv
  stats/v3_tme_contrast_L1.tsv     (+ _L2.tsv if l2 parquet present)
  stats/v3_tme_summary.json
  figures/v3_tme_contrast.png

GATE: PASS iff the script runs and reports differential abundance (per-compartment
Mann-Whitney result table) Descriptive — no biology
pass/fail threshold; failure means the contrast could not be computed.

Usage:  v3_tme_contrast.py [--atlas FILE] [--out-dir DIR] [--meta-dir DIR]
  --atlas    default: $HNSCOPE_RELEASE_DIR/atlas/final_atlas.h5ad
  --out-dir  default: $HNSCOPE_OUT_DIR; the files below go to <out-dir>/validation/
  --meta-dir default: $HNSCOPE_METADATA_DIR, else $HNSCOPE_RELEASE_DIR/metadata
The tables are checked by scforge.release_tables.assert_tables (the metadata tables and the columns the script reads); the script exits otherwise.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import h5py

from scforge import validation_io as vio
from scforge.utils import sha256_file

L2_NOT_SUBTYPED = {"NA", "nan", "None", "Unknown", ""}


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    ok = ~np.isnan(p)
    out = np.full_like(p, np.nan)
    if ok.sum() == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(pv)
    q = ranked * m / (np.arange(m) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out_ok = np.empty(m)
    out_ok[order] = np.clip(q, 0, 1)
    out[ok] = out_ok
    return out


def contrast(prop_df, group_pos, group_neg, compartments):
    """Mann-Whitney U per compartment between two sample groups."""
    from scipy.stats import mannwhitneyu
    rows = []
    for comp in compartments:
        a = prop_df.loc[group_pos, comp].dropna().to_numpy()
        b = prop_df.loc[group_neg, comp].dropna().to_numpy()
        if len(a) < 3 or len(b) < 3:
            p = np.nan
            u = np.nan
        else:
            try:
                u, p = mannwhitneyu(a, b, alternative="two-sided")
            except ValueError:
                u, p = np.nan, np.nan
        rows.append({"compartment": comp,
                     "median_prop_HPVpos": round(float(np.median(a)), 4) if len(a) else np.nan,
                     "median_prop_HPVneg": round(float(np.median(b)), 4) if len(b) else np.nan,
                     "n_pos": len(a), "n_neg": len(b),
                     "U": (round(float(u), 1) if u == u else np.nan), "pvalue": p})
    out = pd.DataFrame(rows)
    out["fdr_bh"] = bh_fdr(out["pvalue"].to_numpy())
    return out.sort_values("pvalue")


def main(atlas=None, out_dir=None, meta_dir=None):
    meta, meta_tsv = vio.load_master(meta_dir)   # first: fail before reading the atlas or creating any output
    h5 = vio.atlas_path(atlas)
    out_stats, out_fig = vio.validation_dirs(vio.out_dir(out_dir))
    in_stats = out_stats          # the L2 labels, when v1_immune_subtypes has run, sit in the same stats directory

    with h5py.File(h5, "r") as f:
        cell_id = vio.obs_index(f)
        sid = vio.read_obs_col(f, "sample_id").astype(str)
        coarse = vio.read_obs_col(f, "consensus_coarse").astype(str)
        geo = vio.read_obs_col(f, "geo_series").astype(str)
        study = vio.read_obs_col(f, "study_accession").astype(str)
        geo_cats = sorted(set(geo.tolist()))

    df = pd.DataFrame({"cell_id": cell_id, "sample_id": sid,
                       "consensus_coarse": coarse, "geo_series": geo,
                       "study_accession": study})

    clin = (meta[["sample_id", "hpv_status"]]
            .dropna(subset=["sample_id"]).drop_duplicates("sample_id"))
    clin_map = dict(zip(clin["sample_id"], clin["hpv_status"]))
    df["hpv_status"] = df["sample_id"].map(clin_map)

    # ---- L1 per-sample proportions -----------------------------------------
    def per_sample_props(label_col, frame):
        ct = (frame.groupby(["sample_id", label_col]).size()
              .unstack(fill_value=0))
        props = ct.div(ct.sum(axis=1), axis=0)
        return props

    props_l1 = per_sample_props("consensus_coarse", df)
    samp_status = df.groupby("sample_id")["hpv_status"].first()
    props_l1 = props_l1.join(samp_status.rename("hpv_status"))
    props_l1.to_csv(out_stats / "v3_tme_per_sample_proportions.tsv", sep="\t")

    labeled = props_l1[props_l1["hpv_status"].isin(["Positive", "Negative"])]
    pos_idx = labeled.index[labeled["hpv_status"] == "Positive"]
    neg_idx = labeled.index[labeled["hpv_status"] == "Negative"]
    comps_l1 = [c for c in props_l1.columns if c not in ("hpv_status",) and c != "Unresolved"]
    print(f"labeled samples: pos={len(pos_idx)} neg={len(neg_idx)} | "
          f"L1 compartments: {comps_l1}", flush=True)

    res_l1 = contrast(props_l1, pos_idx, neg_idx, comps_l1)
    res_l1.to_csv(out_stats / "v3_tme_contrast_L1.tsv", sep="\t", index=False)
    print("\nL1 contrast (HPV+ vs HPV-):\n", res_l1.to_string(index=False), flush=True)

    # ---- optional L2 -------------------------------------------------------
    l2_path = in_stats / "l2_subtype.parquet"
    res_l2 = None
    if l2_path.exists():
        try:
            l2 = pd.read_parquet(l2_path)
            if "l2_subtype" not in l2.columns:
                raise ValueError("no l2_subtype column in l2_subtype.parquet")
            if len(l2) != len(df):                        # the parquet is positional (atlas obs order)
                raise ValueError(f"l2_subtype.parquet has {len(l2):,} rows, the atlas {len(df):,} cells")
            merged = df[["cell_id", "sample_id"]].copy()
            merged["l2"] = l2["l2_subtype"].astype(str).to_numpy()
            merged = merged[~merged["l2"].isin(L2_NOT_SUBTYPED)]       # cells outside a subtyped compartment carry the string 'NA'
            props_l2 = per_sample_props("l2", merged).join(samp_status.rename("hpv_status"))
            comps_l2 = [c for c in props_l2.columns if c != "hpv_status"]
            res_l2 = contrast(props_l2, pos_idx, neg_idx, comps_l2)
            res_l2.to_csv(out_stats / "v3_tme_contrast_L2.tsv", sep="\t", index=False)
            print("\nL2 contrast written.", flush=True)
        except Exception as e:
            print(f"[warn] L2 contrast skipped: {e}", flush=True)

    ran_ok = len(res_l1) > 0 and "pvalue" in res_l1.columns
    summary = {
        "n_labeled_samples": int(len(labeled)),
        "n_pos": int(len(pos_idx)),
        "n_neg": int(len(neg_idx)),
        "L1_compartments_tested": comps_l1,
        "L1_significant_fdr05": res_l1.loc[res_l1["fdr_bh"] < 0.05, "compartment"].tolist(),
        "l2_run": res_l2 is not None,
        "atlas_geo_series": geo_cats,
        "hpv_status_source": str(meta_tsv),
        "hpv_status_source_sha256": sha256_file(meta_tsv),
        "GATE_PASS": bool(ran_ok),
    }
    json.dump(summary, open(out_stats / "v3_tme_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1), flush=True)

    # ---- figure ------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(comps_l1))
        w = 0.38
        mp = [props_l1.loc[pos_idx, c].median() for c in comps_l1]
        mn = [props_l1.loc[neg_idx, c].median() for c in comps_l1]
        ax.bar(x - w / 2, mp, w, label=f"HPV+ (n={len(pos_idx)})", color="#c0392b")
        ax.bar(x + w / 2, mn, w, label=f"HPV- (n={len(neg_idx)})", color="#2980b9")
        sig = dict(zip(res_l1["compartment"], res_l1["fdr_bh"]))
        for xi, c in enumerate(comps_l1):
            q = sig.get(c, np.nan)
            if q == q and q < 0.05:
                ax.text(xi, max(mp[xi], mn[xi]) + 0.01, "*", ha="center", fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(comps_l1, rotation=45, ha="right")
        ax.set_ylabel("median per-sample proportion")
        ax.set_title("HPV+ vs HPV- TME composition (median per-sample proportion)\n"
                     "* = BH-FDR < 0.05")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_fig / "v3_tme_contrast.png", dpi=130)
        plt.close(fig)
    except Exception as e:
        print(f"[warn] figure skipped: {e}", flush=True)

    print(f"GATE: {'PASS' if ran_ok else 'FAIL'} (differential abundance reported)", flush=True)
    print("V3_TME_CONTRAST_DONE", flush=True)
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
