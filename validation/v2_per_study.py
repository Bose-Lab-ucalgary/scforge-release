#!/usr/bin/env python3
"""V2 — per-study reproducibility of compartment composition.

A multi-study atlas is only trustworthy if its major compartments recur ACROSS
studies rather than being driven by one dataset. For each study_accession we
compute the proportion of each consensus_coarse compartment (with Wilson 95% CIs
on each proportion), then count in how many studies each compartment is present
at >= 1% of that study's cells (robustness — not a single-study artifact).

Reads obs ONLY (no X / .layers). Writes:
  <out-dir>/validation/stats/per_study_compartment_proportions.csv  (long, with Wilson CIs)
  <out-dir>/validation/stats/compartment_study_robustness.csv       (per-compartment study counts)
  <out-dir>/validation/figures/per_study_compartment_heatmap.<png/pdf>

GATE: PASS if every MAJOR compartment
  {T_cell, Myeloid, Epithelial, B_cell, Fibroblast, Endothelial}
appears (>= 1% of cells) in >= 5 studies.

Usage: v2_per_study.py [--atlas FILE] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scforge import validation_io as vio

UNRESOLVED = {"Unresolved", "Unknown", "NA", "nan", ""}
PRESENCE_THRESHOLD = 0.01           # >=1% of a study's cells = "present"
GATE_MIN_STUDIES = 5
# An explicit list rather than a threshold, so the boundary is a stated
# choice instead of a silent rule. Mast and Pericyte are not on it.
MAJOR_COMPARTMENTS = [
    "T_cell", "Myeloid", "Epithelial", "B_cell", "Fibroblast", "Endothelial",
    "NK",
]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def main(atlas=None, out_dir=None) -> None:
    h5 = vio.atlas_path(atlas)
    stats, figs = vio.validation_dirs(vio.out_dir(out_dir))

    print(f"[v2_per_study] atlas = {h5}", flush=True)
    with h5py.File(h5, "r") as f:
        study = vio.read_obs_col(f, "study_accession")
        comp = vio.read_obs_col(f, "consensus_coarse")
    n_cells = len(study)
    studies = sorted(set(study))
    compartments = [c for c in sorted(set(comp)) if c not in UNRESOLVED]
    print(f"  cells={n_cells:,} | studies={len(studies)} | compartments={len(compartments)}",
          flush=True)

    # --- per-study x compartment proportions + Wilson CIs ---------------------
    rows = []
    prop_mat = pd.DataFrame(index=studies, columns=compartments, dtype=float)
    for s in studies:
        m = study == s
        n_s = int(m.sum())
        cs = comp[m]
        for c in compartments:
            k = int((cs == c).sum())
            p = k / n_s if n_s else float("nan")
            lo, hi = wilson_ci(k, n_s)
            prop_mat.loc[s, c] = p
            rows.append(
                dict(
                    study_accession=s, compartment=c,
                    n_cells_study=n_s, n_cells_compartment=k,
                    proportion=round(p, 5),
                    wilson_lo=round(lo, 5), wilson_hi=round(hi, 5),
                    present_ge_1pct=bool(p >= PRESENCE_THRESHOLD),
                )
            )
    long_df = pd.DataFrame(rows)
    long_df.to_csv(stats / "per_study_compartment_proportions.csv", index=False)
    print(f"  WROTE {stats / 'per_study_compartment_proportions.csv'}", flush=True)

    # --- robustness: in how many studies is each compartment present >=1% -----
    rob_rows = []
    for c in compartments:
        n_present = int(long_df[(long_df["compartment"] == c)]["present_ge_1pct"].sum())
        rob_rows.append(
            dict(
                compartment=c,
                n_studies_present_ge_1pct=n_present,
                n_studies_total=len(studies),
                mean_proportion=round(float(prop_mat[c].mean()), 5),
                median_proportion=round(float(prop_mat[c].median()), 5),
                is_major=c in MAJOR_COMPARTMENTS,
            )
        )
    rob_df = pd.DataFrame(rob_rows).sort_values(
        "n_studies_present_ge_1pct", ascending=False
    )
    rob_df.to_csv(stats / "compartment_study_robustness.csv", index=False)
    print(f"  WROTE {stats / 'compartment_study_robustness.csv'}", flush=True)
    print(rob_df.to_string(index=False), flush=True)

    # --- heatmap: study x compartment proportions -----------------------------
    hm = prop_mat.reindex(columns=compartments).astype(float)
    fig, ax = plt.subplots(
        figsize=(max(7, 0.7 * len(compartments) + 2), max(5, 0.45 * len(studies) + 2))
    )
    im = ax.imshow(hm.values, aspect="auto", cmap="magma", vmin=0,
                   vmax=float(np.nanmax(hm.values)) if hm.size else 1.0)
    ax.set_xticks(range(len(compartments)))
    ax.set_xticklabels(compartments, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(studies)))
    ax.set_yticklabels(studies, fontsize=8)
    ax.set_xlabel("consensus_coarse compartment")
    ax.set_ylabel("study_accession")
    ax.set_title("Compartment proportion per study")
    # annotate cells
    for i in range(len(studies)):
        for j in range(len(compartments)):
            v = hm.values[i, j]
            if v == v:
                ax.text(j, i, f"{v*100:.0f}", ha="center", va="center",
                        fontsize=6, color="white" if v < 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.6, label="proportion")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figs / f"per_study_compartment_heatmap.{ext}", dpi=150)
    plt.close(fig)
    print(f"  WROTE {figs / 'per_study_compartment_heatmap.png'}", flush=True)

    # --- GATE -----------------------------------------------------------------
    present_counts = {
        r["compartment"]: r["n_studies_present_ge_1pct"]
        for r in rob_rows
    }
    failures = []
    for c in MAJOR_COMPARTMENTS:
        n_p = present_counts.get(c, 0)
        if n_p < GATE_MIN_STUDIES:
            failures.append((c, n_p))
    passed = not failures
    if failures:
        print("  MAJOR compartments below threshold:", flush=True)
        for c, n_p in failures:
            print(f"    {c:14s} present in {n_p}/{len(studies)} studies "
                  f"(need >= {GATE_MIN_STUDIES})", flush=True)
    print(
        f"GATE per_study: {'PASS' if passed else 'FAIL'} "
        f"(all 6 major compartments in >= {GATE_MIN_STUDIES} studies: {passed})",
        flush=True,
    )
    print("V2_PER_STUDY_DONE", flush=True)
    return bool(passed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    vio.add_io_args(ap)
    a = ap.parse_args()
    try:
        ok = main(a.atlas, a.out_dir)
    except vio.MissingInput as e:
        sys.exit(f"error: {e}")
    sys.exit(0 if ok else 1)          # a gate that is not met exits 1 after every output is written
