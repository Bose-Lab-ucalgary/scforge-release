#!/usr/bin/env python3
"""V3 — sample-level clinical-vs-expression HPV concordance on the DEEP atlas.

Scope = the samples actually PRESENT in the atlas obs (the deep atlas carries 310
samples, a subset of the 388 cohort). For each atlas sample we take the measured
HPV expression (obs `hpv_total_umis`, `hpv_pos_cells`, `pct_hpv_cells` — all
sample-level fields in this atlas) and join the clinical call (`hpv_status` from
the release compiled metadata) on `sample_id`. We then report:

  * confusion matrix (clinical Positive/Negative  x  measured pos/neg) at several
    detection gates:
      - any         : hpv_total_umis > 0                       (the ANY gate)
      - ge1_cell    : hpv_pos_cells  >= 1
      - ge2_cell    : hpv_pos_cells  >= 2                       (per-cell support gate)
  * sensitivity / specificity / accuracy / concordance% at each gate
  * a ROC-like sweep of specificity & sensitivity over a UMI threshold grid
  * the overall concordance %

Reads obs ONLY (no X) — fast, login-node safe. Writes (under <out-dir>/validation):
  stats/v3_concordance_confusion.tsv
  stats/v3_concordance_gates.tsv
  stats/v3_concordance_umi_sweep.tsv     (read by Fig. 4g)
  stats/v3_concordance_summary.json
  figures/v3_concordance_roc.png

GATE: PASS iff specificity >= 0.95 at the chosen gate (default = the ANY gate). The criterion is
fixed in advance and is not tuned to the data: when the specificity is below it the script exits
with code 1 after writing every output, and the summary records the verdict.

The clinical label is the release master's `hpv_status` (author-reported), read from the
release's metadata_master_full.tsv, never from the atlas obs. The benchmark is scored against
the author labels without exclusions.

`ge1_cell` / `ge2_cell` threshold obs `hpv_pos_cells`, which counts barcodes with ANY viral
UMI. They are NOT the ">=1 cell with >=2 UMIs" / ">=2 cells with >=2 UMIs"
gates; those need the per-cell viral tables and are computed in figures/fig4_hpv.py.

Usage:  v3_concordance.py [--atlas FILE] [--out-dir DIR] [--meta-dir DIR]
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

CHOSEN_GATE = "any"            # gate the PASS/FAIL is judged on
SPEC_THRESHOLD = 0.95


def confusion(clinical_pos, measured_pos):
    """clinical/measured: boolean arrays. Returns tp,fp,fn,tn over LABELED samples."""
    tp = int((clinical_pos & measured_pos).sum())
    fn = int((clinical_pos & ~measured_pos).sum())
    fp = int((~clinical_pos & measured_pos).sum())
    tn = int((~clinical_pos & ~measured_pos).sum())
    return tp, fp, fn, tn


def metrics(tp, fp, fn, tn):
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    tot = tp + fp + fn + tn
    acc = (tp + tn) / tot if tot else float("nan")
    conc = acc  # sample-level concordance == accuracy over labeled samples
    return dict(sensitivity=round(sens, 4), specificity=round(spec, 4),
                accuracy=round(acc, 4), concordance_pct=round(conc * 100, 1))


def main(atlas=None, out_dir=None, meta_dir=None):
    meta, meta_tsv = vio.load_master(meta_dir)   # first: fail before reading the atlas or creating any output
    h5 = vio.atlas_path(atlas)
    out_stats, out_fig = vio.validation_dirs(vio.out_dir(out_dir))

    with h5py.File(h5, "r") as f:
        sid = vio.read_obs_col(f, "sample_id").astype(str)
        umis = vio.read_obs_col(f, "hpv_total_umis").astype(float)
        poscells = vio.read_obs_col(f, "hpv_pos_cells").astype(float)
        pct = vio.read_obs_col(f, "pct_hpv_cells").astype(float)

    # collapse to per-sample (these obs fields are sample-broadcast)
    samp = (pd.DataFrame({"sample_id": sid, "hpv_total_umis": umis,
                          "hpv_pos_cells": poscells, "pct_hpv_cells": pct})
            .groupby("sample_id").first().reset_index())
    print(f"atlas samples: {samp.shape[0]}", flush=True)

    clin = (meta[["sample_id", "hpv_status"]]
            .dropna(subset=["sample_id"]).drop_duplicates("sample_id"))
    samp = samp.merge(clin, on="sample_id", how="left")

    labeled = samp[samp["hpv_status"].isin(["Positive", "Negative"])].copy()
    n_unlabeled = int((~samp["sample_id"].isin(labeled["sample_id"])).sum())
    clinical_pos = (labeled["hpv_status"] == "Positive").to_numpy()
    print(f"labeled samples: {len(labeled)} "
          f"(pos={int(clinical_pos.sum())}, neg={int((~clinical_pos).sum())}); "
          f"unlabeled excluded: {n_unlabeled}", flush=True)

    gates = {
        "any": labeled["hpv_total_umis"].to_numpy() > 0,
        "ge1_cell": labeled["hpv_pos_cells"].to_numpy() >= 1,
        "ge2_cell": labeled["hpv_pos_cells"].to_numpy() >= 2,
    }

    conf_rows, gate_rows = [], []
    for gname, measured_pos in gates.items():
        tp, fp, fn, tn = confusion(clinical_pos, measured_pos)
        m = metrics(tp, fp, fn, tn)
        conf_rows.append({"gate": gname, "TP": tp, "FP": fp, "FN": fn, "TN": tn})
        gate_rows.append({"gate": gname, **m, "n_labeled": len(labeled)})

    pd.DataFrame(conf_rows).to_csv(out_stats / "v3_concordance_confusion.tsv",
                                   sep="\t", index=False)
    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(out_stats / "v3_concordance_gates.tsv", sep="\t", index=False)
    print(gate_df.to_string(index=False), flush=True)

    # ---- UMI-threshold sweep (ROC-like) ------------------------------------
    umi_vals = labeled["hpv_total_umis"].to_numpy()
    grid = sorted(set([0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
                      + np.unique(np.quantile(umi_vals[umi_vals > 0],
                                              np.linspace(0, 1, 15))).astype(int).tolist()))
    sweep = []
    for thr in grid:
        mp = umi_vals >= max(thr, 1) if thr > 0 else umi_vals > 0
        tp, fp, fn, tn = confusion(clinical_pos, mp)
        m = metrics(tp, fp, fn, tn)
        sweep.append({"umi_threshold": int(thr), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                      "sensitivity": m["sensitivity"], "specificity": m["specificity"]})
    sweep_df = pd.DataFrame(sweep)
    sweep_df.to_csv(out_stats / "v3_concordance_umi_sweep.tsv", sep="\t", index=False)

    chosen = gate_df.set_index("gate").loc[CHOSEN_GATE]
    chosen_spec = float(chosen["specificity"])
    gate_pass = chosen_spec >= SPEC_THRESHOLD
    chosen_fp = (labeled.loc[~clinical_pos & gates[CHOSEN_GATE], ["sample_id", "hpv_total_umis"]]
                 .sort_values(["hpv_total_umis", "sample_id"], ascending=[False, True]))

    summary = {
        "n_atlas_samples": int(samp.shape[0]),
        "n_labeled_samples": int(len(labeled)),
        "n_unlabeled_excluded": n_unlabeled,
        "chosen_gate": CHOSEN_GATE,
        "chosen_gate_specificity": round(chosen_spec, 4),
        "chosen_gate_sensitivity": float(chosen["sensitivity"]),
        "chosen_gate_concordance_pct": float(chosen["concordance_pct"]),
        "spec_threshold": SPEC_THRESHOLD,
        "chosen_gate_false_positives": int(len(chosen_fp)),
        "chosen_gate_false_positive_samples": chosen_fp["sample_id"].tolist(),
        "hpv_status_source": str(meta_tsv),
        "hpv_status_source_sha256": sha256_file(meta_tsv),
        "GATE_PASS": gate_pass,
    }
    json.dump(summary, open(out_stats / "v3_concordance_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1), flush=True)

    # ---- ROC-like figure ---------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 6))
        fpr = 1 - sweep_df["specificity"].to_numpy()
        tpr = sweep_df["sensitivity"].to_numpy()
        order = np.argsort(fpr)
        ax.plot(fpr[order], tpr[order], "-o", color="#2c3e50", ms=4)
        for _, r in sweep_df.iterrows():
            if r["umi_threshold"] in (0, 1, 20, 100):
                ax.annotate(f"UMI>={int(r['umi_threshold'])}",
                            (1 - r["specificity"], r["sensitivity"]), fontsize=7)
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=0.8)
        ax.set_xlabel("1 - specificity (FPR)")
        ax.set_ylabel("sensitivity (TPR)")
        ax.set_title("HPV clinical-vs-expression concordance\nUMI-threshold sweep (atlas samples)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        fig.tight_layout()
        fig.savefig(out_fig / "v3_concordance_roc.png", dpi=130)
        plt.close(fig)
    except Exception as e:
        print(f"[warn] figure skipped: {e}", flush=True)

    print(f"GATE: {'PASS' if gate_pass else 'FAIL'} "
          f"(specificity at '{CHOSEN_GATE}' gate = {chosen_spec:.3f}, "
          f"threshold {SPEC_THRESHOLD})", flush=True)
    print("V3_CONCORDANCE_DONE", flush=True)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    vio.add_io_args(ap, metadata=True)
    a = ap.parse_args()
    try:
        rc = main(a.atlas, a.out_dir, a.meta_dir)
    except vio.MissingInput as e:
        sys.exit(f"error: {e}")
    sys.exit(rc)
