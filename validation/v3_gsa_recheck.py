#!/usr/bin/env python3
"""V3 — GSA HRA003921 HPV re-validation (clinical label vs measured HPV16 E6/E7).

For GSA-Human study HRA003921 (NGDC), this script isolates the HRA003921 samples present in the atlas and,
per sample, compares the clinical `hpv_status` against the measured HPV signal
(obs `hpv_total_umis`, `hpv_dominant_type`, `hpv_pos_cells`, `pct_hpv_cells`,
`hpv_concordance`), flagging discordances: samples whose clinical label is Negative
while they carry HPV16 expression.

All obs-level / per-sample — login-node safe, no X. The measured signal is read from the
atlas obs; the author-reported label (`hpv_status`) and the label-derived `hpv_concordance`
come from the release's metadata_master_full.tsv, joined on sample_id, NOT from the
atlas obs. The atlas study_accession / geo_series both carry 'HRA003921'.

Writes (under <out-dir>/validation):
  stats/v3_gsa_hra003921_per_sample.tsv
  stats/v3_gsa_summary.json

GATE: PASS iff every HRA003921 atlas sample receives a verdict (CONCORDANT_POS, CONCORDANT_NEG, one of the two
DISCORDANT classes), that is, every sample has an author-reported label and a measured signal. The discordant
samples themselves are reported, not scored: their number is not a pass or a fail.

Usage:  v3_gsa_recheck.py [--atlas FILE] [--out-dir DIR] [--meta-dir DIR]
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

GSA_ACCESSION = "HRA003921"
UMI_DISCORDANCE_MIN = 1  # measured HPV considered "expressing" at >= this many UMI


def main(atlas=None, out_dir=None, meta_dir=None):
    meta, meta_tsv = vio.load_master(meta_dir)   # first: fail before reading the atlas or creating any output
    h5 = vio.atlas_path(atlas)
    out_stats, out_fig = vio.validation_dirs(vio.out_dir(out_dir))

    with h5py.File(h5, "r") as f:
        sid = vio.read_obs_col(f, "sample_id").astype(str)
        study = vio.read_obs_col(f, "study_accession").astype(str)
        geo = vio.read_obs_col(f, "geo_series").astype(str)
        umis = vio.read_obs_col(f, "hpv_total_umis").astype(float)
        dom = vio.read_obs_col(f, "hpv_dominant_type").astype(str)
        poscells = vio.read_obs_col(f, "hpv_pos_cells").astype(float)
        pct = vio.read_obs_col(f, "pct_hpv_cells").astype(float)

    cell = pd.DataFrame({"sample_id": sid, "study": study, "geo": geo,
                         "hpv_total_umis": umis, "hpv_dominant_type": dom,
                         "hpv_pos_cells": poscells, "pct_hpv_cells": pct})
    in_gsa = (cell["study"] == GSA_ACCESSION) | (cell["geo"] == GSA_ACCESSION)
    gsa = cell[in_gsa].groupby("sample_id").first().reset_index()
    print(f"HRA003921 samples in atlas: {len(gsa)}", flush=True)
    if len(gsa) == 0:
        summary = {"accession": GSA_ACCESSION, "n_samples": 0,
                   "note": "no HRA003921 samples in atlas obs", "GATE_PASS": False}
        json.dump(summary, open(out_stats / "v3_gsa_summary.json", "w"), indent=1)
        print(json.dumps(summary, indent=1), flush=True)
        print("GATE: FAIL (no HRA003921 samples found)", flush=True)
        print("V3_GSA_RECHECK_DONE", flush=True)
        return 1

    clin = (meta[["sample_id", "hpv_status", "hpv_concordance"]]
            .dropna(subset=["sample_id"]).drop_duplicates("sample_id"))
    gsa = gsa.merge(clin, on="sample_id", how="left")

    gsa["measured_expressing"] = gsa["hpv_total_umis"] >= UMI_DISCORDANCE_MIN
    gsa["is_hpv16"] = gsa["hpv_dominant_type"] == "HPV16"
    gsa["clinical_negative"] = gsa["hpv_status"] == "Negative"
    gsa["clinical_positive"] = gsa["hpv_status"] == "Positive"

    # the hard discordance class: clinical-negative but HPV16-expressing
    gsa["discordant_neg_but_hpv16"] = (gsa["clinical_negative"]
                                       & gsa["measured_expressing"] & gsa["is_hpv16"])
    # symmetric class: clinical-positive but no measured HPV
    gsa["discordant_pos_no_expr"] = (gsa["clinical_positive"]
                                     & (~gsa["measured_expressing"]))

    def label(r):
        if r["discordant_neg_but_hpv16"]:
            return "DISCORDANT_neg_label_HPV16_expr"
        if r["discordant_pos_no_expr"]:
            return "DISCORDANT_pos_label_no_expr"
        if r["clinical_positive"] and r["measured_expressing"]:
            return "CONCORDANT_POS"
        if r["clinical_negative"] and not r["measured_expressing"]:
            return "CONCORDANT_NEG"
        return "OTHER"

    gsa["verdict"] = gsa.apply(label, axis=1)
    cols = ["sample_id", "hpv_status", "hpv_total_umis", "hpv_dominant_type",
            "hpv_pos_cells", "pct_hpv_cells", "hpv_concordance", "verdict"]
    gsa_out = gsa[cols].sort_values(["verdict", "hpv_total_umis"], ascending=[True, False])
    gsa_out.to_csv(out_stats / "v3_gsa_hra003921_per_sample.tsv", sep="\t", index=False)
    print(gsa_out.to_string(index=False), flush=True)

    flagged = sorted(gsa.loc[gsa["discordant_neg_but_hpv16"], "sample_id"].tolist())
    n_disc = len(flagged)
    n_unresolved = int((gsa["verdict"] == "OTHER").sum())
    gate_pass = n_unresolved == 0      # every HRA003921 atlas sample receives a verdict

    summary = {
        "accession": GSA_ACCESSION,
        "n_samples": int(len(gsa)),
        "n_discordant_neg_but_hpv16": n_disc,
        "discordant_samples": flagged,
        "n_samples_without_verdict": n_unresolved,
        "verdict_counts": gsa["verdict"].value_counts().to_dict(),
        "hpv_status_source": str(meta_tsv),
        "hpv_status_source_sha256": sha256_file(meta_tsv),
        "GATE_PASS": bool(gate_pass),
    }
    json.dump(summary, open(out_stats / "v3_gsa_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1), flush=True)

    print(f"GATE: {'PASS' if gate_pass else 'FAIL'} "
          f"(discordant neg-but-HPV16 = {n_disc}; samples without a verdict = {n_unresolved})", flush=True)
    print("V3_GSA_RECHECK_DONE", flush=True)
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
