#!/usr/bin/env python3
"""V3 — HPV strain-absence check (obs-level).

Tabulates, from the atlas obs strain fields (`hpv_dominant_type`,
`hpv_expression_evidence`, `hpv_types`), which HPV strains carry ANY signal across
the atlas, and at what per-sample / per-UMI magnitude. The gate expects HPV16 present
and HPV18/31/52/58 ABSENT (0 measured UMI).

Strains are counted by MEASURED UMI: a sample-level metadata evidence flag on a strain with
zero viral reads is reported separately (`metadata_evidence_only`), never as presence.

This script emits the strain x n_samples / n_umis presence table from the atlas fields.

Reads obs ONLY (no X) — login-node safe. Writes:
  stats/v3_strain_presence.tsv
  stats/v3_strain_summary.json
  figures/v3_strain_presence.png

GATE: PASS iff HPV16 is present (dominant in the atlas) AND HPV18/31/52/58 are absent
from the atlas strain fields.

Usage:  v3_strain_pc.py [--atlas FILE] [--out-dir DIR]   (defaults: the environment, see scforge/validation_io.py)
"""
import argparse
import sys
import json
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import h5py

from scforge import validation_io as vio

# strains carried in the hybrid reference
REFERENCE_STRAINS = ["HPV16", "HPV18", "HPV31", "HPV33", "HPV35", "HPV45", "HPV52", "HPV58"]
# strains that MUST have no measured viral UMI in an HNSCC atlas built on the hybrid reference
MUST_BE_ABSENT = ["HPV18", "HPV31", "HPV52", "HPV58"]
MUST_BE_PRESENT = "HPV16"


def parse_umi(hpv_types_val):
    """hpv_types is 'HPVxx:<umis>' (or ';'-joined). Returns {strain: umis}."""
    out = defaultdict(int)
    if not isinstance(hpv_types_val, str) or hpv_types_val in ("NA", "", "nan"):
        return out
    for part in re.split(r"[;,]", hpv_types_val):
        m = re.match(r"\s*(HPV\d+)\s*:\s*([0-9]+)", part)
        if m:
            out[m.group(1)] += int(m.group(2))
        else:
            m2 = re.match(r"\s*(HPV\d+)\s*$", part)
            if m2:
                out[m2.group(1)] += 0
    return out


def main(atlas=None, out_dir=None):
    h5 = vio.atlas_path(atlas)
    out_stats, out_fig = vio.validation_dirs(vio.out_dir(out_dir))

    with h5py.File(h5, "r") as f:
        sid = vio.read_obs_col(f, "sample_id").astype(str)
        dom = vio.read_obs_col(f, "hpv_dominant_type").astype(str)
        ev = vio.read_obs_col(f, "hpv_expression_evidence").astype(str)
        types = vio.read_obs_col(f, "hpv_types").astype(str)

    samp = (pd.DataFrame({"sample_id": sid, "dom": dom, "ev": ev, "types": types})
            .groupby("sample_id").first().reset_index())
    print(f"atlas samples: {samp.shape[0]}", flush=True)

    # per-strain presence aggregation
    rows = []
    for strain in REFERENCE_STRAINS:
        n_dom = int((samp["dom"] == strain).sum())
        n_ev = int((samp["ev"] == strain).sum())
        total_umis = 0
        n_samp_umi = 0
        for tv in samp["types"]:
            umap = parse_umi(tv)
            u = umap.get(strain, 0)
            if u > 0:
                total_umis += u
                n_samp_umi += 1
        # present_in_atlas is MEASUREMENT-grounded: requires >=1 actual viral UMI in
        # the count matrix. hpv_dominant_type / hpv_expression_evidence are sample-level
        # METADATA annotations (carried from clinical/keyed labels) and can flag a strain
        # with zero measured reads -- they must NOT
        # define expression presence. Reported separately as metadata_evidence_only.
        present = n_samp_umi > 0
        metadata_evidence_only = (not present) and ((n_dom > 0) or (n_ev > 0))
        rows.append({"strain": strain, "n_samples_dominant": n_dom,
                     "n_samples_evidence": n_ev, "n_samples_any_umi": n_samp_umi,
                     "total_umis": int(total_umis), "present_in_atlas": present,
                     "metadata_evidence_only": metadata_evidence_only})
    strain_df = pd.DataFrame(rows)
    strain_df.to_csv(out_stats / "v3_strain_presence.tsv", sep="\t", index=False)
    print(strain_df.to_string(index=False), flush=True)

    present_set = set(strain_df.loc[strain_df["present_in_atlas"], "strain"])
    hpv16_present = MUST_BE_PRESENT in present_set
    hpv16_dominant = int(strain_df.set_index("strain").loc[MUST_BE_PRESENT,
                                                           "n_samples_dominant"]) > 0
    violating = sorted(s for s in MUST_BE_ABSENT if s in present_set)
    gate_pass = hpv16_present and hpv16_dominant and (len(violating) == 0)

    summary = {
        "reference_strains": REFERENCE_STRAINS,
        "present_in_atlas": sorted(present_set),
        "must_be_present": MUST_BE_PRESENT,
        "hpv16_present": hpv16_present,
        "hpv16_dominant": hpv16_dominant,
        "must_be_absent": MUST_BE_ABSENT,
        "absence_violations": violating,
        "metadata_evidence_only": sorted(strain_df.loc[strain_df["metadata_evidence_only"],
                                                       "strain"]),
        "GATE_PASS": gate_pass,
    }
    json.dump(summary, open(out_stats / "v3_strain_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1), flush=True)

    # ---- figure ------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(strain_df))
        umis = strain_df["total_umis"].to_numpy().astype(float)
        ax.bar(x, np.log10(umis + 1), color=["#27ae60" if p else "#bdc3c7"
                                             for p in strain_df["present_in_atlas"]])
        ax.set_xticks(x)
        ax.set_xticklabels(strain_df["strain"], rotation=45, ha="right")
        ax.set_ylabel("log10(total HPV UMIs + 1)")
        for xi, (n, u) in enumerate(zip(strain_df["n_samples_any_umi"], umis)):
            ax.text(xi, np.log10(u + 1) + 0.05, f"{int(n)}smp", ha="center", fontsize=7)
        ax.set_title("HPV strain presence across the atlas\n"
                     "green = present; grey = absent (sensitivity-bounded)")
        fig.tight_layout()
        fig.savefig(out_fig / "v3_strain_presence.png", dpi=130)
        plt.close(fig)
    except Exception as e:
        print(f"[warn] figure skipped: {e}", flush=True)

    print(f"GATE: {'PASS' if gate_pass else 'FAIL'} "
          f"(HPV16 dominant={hpv16_dominant}; absent-required violations={violating}; "
          f"absence is sensitivity-bounded)", flush=True)
    print("V3_STRAIN_PC_DONE", flush=True)
    return 0 if gate_pass else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    vio.add_io_args(ap, metadata=False)
    a = ap.parse_args()
    try:
        rc = main(a.atlas, a.out_dir)
    except vio.MissingInput as e:
        sys.exit(f"error: {e}")
    sys.exit(rc)
