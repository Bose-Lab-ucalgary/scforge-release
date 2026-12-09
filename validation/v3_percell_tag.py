#!/usr/bin/env python3
"""V3 — per-cell HPV "infected-cell" tagging (>=2-cell / >=2-UMI rule).

A cell is an **infected cell** iff

    (sample passes)  >=2 cells in the sample each carry >=2 HPV UMI   AND
    (cell passes)    the cell itself carries >=2 HPV UMI.

Source of the per-cell count:
  obs['hpv_total_umis'] is a sample-level field (constant within sample_id). The
  per-cell HPV UMI is read from the viral gene block of the `counts` layer (the
  HPV_* features in var). The script reads the `counts` layer for the HPV columns
  only (a thin column slice, streamed in row chunks over the CSR indptr). Everything
  else stays obs-level.

Output (under <out-dir>/validation/):
  stats/hpv_percell_obs.parquet      — FULL-LENGTH obs-ready: cell_id, sample_id,
                                       hpv_umi_percell (int), hpv_cell_infected (bool)
                                       (label-independent; read by Fig. 5e / 6)
  stats/hpv_percell_per_sample.tsv   — per-sample infected-cell counts + sample gate
  stats/v3_percell_summary.json      — headline numbers + the PASS/FAIL gate
  figures/v3_percell_infected_by_sample.png

VALIDATION GATE: PASS iff the number of infected cells falling in
clinically-HPV-NEGATIVE samples (author-reported hpv_status from the release's
metadata_master_full.tsv, joined on sample_id) == 0. A single false-positive infected cell in a
clinical negative fails the gate (exit code 1, after every output is written).

The gate is scored against the author labels with no exclusion. The summary lists the
false-positive cell count per sample.

The per-cell tag itself (hpv_umi_percell, hpv_cell_infected) does not use the label.

Usage:  v3_percell_tag.py [--atlas FILE] [--out-dir DIR] [--meta-dir DIR]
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

CELL_UMI_MIN = 2            # a cell needs >= this many HPV UMI
SAMPLE_MIN_CELLS = 2        # a sample needs >= this many such cells to "pass"
CHUNK = int(os.environ.get("V3_PERCELL_CHUNK", 200_000))   # CSR row chunk for streaming the HPV columns


def hpv_var_columns(f):
    """Column indices in var of the HPV_* viral features."""
    names = vio.var_index(f)
    cols = np.array([i for i, n in enumerate(names) if n.startswith("HPV")], dtype=np.int64)
    return cols, names[cols]


def percell_hpv_umi_from_counts(f, hpv_cols, n_obs):
    """Sum the HPV columns of the CSR `counts` layer (CellBender-corrected counts), streamed by row chunks.

    The layer must exist: X is log-normalised and layers['counts_raw'] is the uncorrected matrix, so neither
    is read in its place. CSR is cell-major so a row chunk = a contiguous cell block; we mask to HPV columns.
    """
    if "layers" not in f or "counts" not in f["layers"]:
        raise RuntimeError("the atlas has no layers['counts']: the per-cell viral UMI are read from that layer only")
    grp = f["layers"]["counts"]
    enc = grp.attrs.get("encoding-type", b"")
    enc = enc.decode() if isinstance(enc, bytes) else str(enc)
    if "csr" not in enc:
        raise RuntimeError(f"expected csr counts, got encoding-type={enc!r}; "
                           "per-cell HPV UMI needs a row-major matrix")
    data = grp["data"]
    indices = grp["indices"]
    indptr = grp["indptr"][:]
    hpv_cols = np.asarray(hpv_cols, dtype=np.int64)
    out = np.zeros(n_obs, dtype=np.int64)
    for start in range(0, n_obs, CHUNK):
        stop = min(start + CHUNK, n_obs)
        lo, hi = int(indptr[start]), int(indptr[stop])
        if hi <= lo:
            continue
        d = data[lo:hi]
        ix = indices[lo:hi]
        local_ptr = indptr[start:stop + 1] - lo
        # mask the HPV columns within this nnz slab
        mask = np.isin(ix, hpv_cols)
        if not mask.any():
            continue
        # per-row sum of the masked entries via reduceat over the row pointers
        contrib = np.where(mask, d, 0).astype(np.int64)
        # cumulative then differences at row boundaries (robust to empty rows)
        csum = np.concatenate([[0], np.cumsum(contrib)])
        row_sums = csum[local_ptr[1:]] - csum[local_ptr[:-1]]
        out[start:stop] = row_sums
    return out


def main(atlas=None, out_dir=None, meta_dir=None):
    meta, meta_tsv = vio.load_master(meta_dir)   # first: fail before reading the atlas or creating any output
    h5 = vio.atlas_path(atlas)
    out_stats, out_fig = vio.validation_dirs(vio.out_dir(out_dir))

    with h5py.File(h5, "r") as f:
        cell_id = vio.obs_index(f)
        n_obs = len(cell_id)
        sample_id = vio.read_obs_col(f, "sample_id").astype(str)
        hpv_cols, hpv_names = hpv_var_columns(f)
        print(f"{n_obs:,} cells | {len(hpv_cols)} HPV features "
              f"({', '.join(sorted(set(n.split('_')[0] for n in hpv_names)))})", flush=True)
        percell = percell_hpv_umi_from_counts(f, hpv_cols, n_obs)

    df = pd.DataFrame({"cell_id": cell_id, "sample_id": sample_id,
                       "hpv_umi_percell": percell.astype(np.int64)})

    # sample gate: >= SAMPLE_MIN_CELLS cells with >= CELL_UMI_MIN HPV UMI
    cell_passes = df["hpv_umi_percell"].to_numpy() >= CELL_UMI_MIN
    df["_cell_passes"] = cell_passes
    per_sample = (df.groupby("sample_id")["_cell_passes"].sum()
                  .rename("n_cells_ge_umi").reset_index())
    per_sample["sample_passes"] = per_sample["n_cells_ge_umi"] >= SAMPLE_MIN_CELLS
    sample_pass_map = dict(zip(per_sample["sample_id"], per_sample["sample_passes"]))

    df["hpv_cell_infected"] = (df["_cell_passes"].to_numpy()
                               & df["sample_id"].map(sample_pass_map).to_numpy())
    df = df.drop(columns=["_cell_passes"])

    # ---- clinical join for the gate ----------------------------------------
    clin = (meta[["sample_id", "hpv_status"]]
            .dropna(subset=["sample_id"]).drop_duplicates("sample_id"))
    clin_map = dict(zip(clin["sample_id"], clin["hpv_status"]))
    per_sample["clinical_hpv_status"] = per_sample["sample_id"].map(clin_map)
    df_clin = df["sample_id"].map(clin_map)

    is_clin_neg = (df_clin == "Negative").to_numpy()
    fp_mask = df["hpv_cell_infected"].to_numpy() & is_clin_neg
    fp_infected = int(fp_mask.sum())
    fp_by_sample = (df.loc[fp_mask, "sample_id"].value_counts()
                    .rename_axis("sample_id").reset_index(name="n")
                    .sort_values(["n", "sample_id"], ascending=[False, True]).set_index("sample_id")["n"])
    fp_samples = sorted(fp_by_sample.index.tolist())

    n_infected = int(df["hpv_cell_infected"].sum())
    n_pass_samples = int(per_sample["sample_passes"].sum())

    # per-sample table (add infected counts + clinical label)
    inf_per_sample = (df.groupby("sample_id")["hpv_cell_infected"].sum()
                      .rename("n_infected_cells").reset_index())
    per_sample = per_sample.merge(inf_per_sample, on="sample_id", how="left")
    per_sample = per_sample.sort_values("n_infected_cells", ascending=False)
    per_sample.to_csv(out_stats / "hpv_percell_per_sample.tsv", sep="\t", index=False)

    # FULL-LENGTH obs-ready parquet
    df[["cell_id", "sample_id", "hpv_umi_percell", "hpv_cell_infected"]].to_parquet(
        out_stats / "hpv_percell_obs.parquet")

    gate_pass = fp_infected == 0
    summary = {
        "rule": f">= {SAMPLE_MIN_CELLS} cells/sample with >= {CELL_UMI_MIN} HPV UMI "
                f"AND cell has >= {CELL_UMI_MIN} HPV UMI",
        "n_cells": n_obs,
        "n_infected_cells": n_infected,
        "n_samples": int(per_sample.shape[0]),
        "n_samples_passing_gate": n_pass_samples,
        "clinical_negative_false_positive_infected_cells": fp_infected,
        "clinical_negative_fp_samples": fp_samples,
        "clinical_negative_fp_cells_by_sample": {k: int(v) for k, v in fp_by_sample.items()},
        "percell_source": "layers[counts] (CellBender-corrected counts), HPV_* var columns",
        "hpv_status_source": str(meta_tsv),
        "hpv_status_source_sha256": sha256_file(meta_tsv),
        "GATE_PASS": gate_pass,
    }
    json.dump(summary, open(out_stats / "v3_percell_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1), flush=True)

    # ---- figure ------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        top = per_sample.head(40).copy()
        colors = ["#c0392b" if s == "Negative" else "#2980b9"
                  for s in top["clinical_hpv_status"].fillna("NA")]
        fig, ax = plt.subplots(figsize=(11, 7))
        ax.barh(range(len(top)), top["n_infected_cells"], color=colors)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top["sample_id"], fontsize=6)
        ax.invert_yaxis()
        ax.set_xlabel("infected cells (>=2 HPV UMI, sample-gated)")
        ax.set_title("Per-cell HPV infected cells by sample (top 40)\n"
                     "red = clinically HPV-negative (any bar > 0 fails the gate)")
        fig.tight_layout()
        fig.savefig(out_fig / "v3_percell_infected_by_sample.png", dpi=130)
        plt.close(fig)
    except Exception as e:  # figure is non-fatal
        print(f"[warn] figure skipped: {e}", flush=True)

    print(f"GATE: {'PASS' if gate_pass else 'FAIL'} "
          f"(clinical-negative false-positive infected cells = {fp_infected})", flush=True)
    print("V3_PERCELL_TAG_DONE", flush=True)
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
