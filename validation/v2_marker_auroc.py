#!/usr/bin/env python3
"""V2 — marker-gene AUROC validation of atlas cell-type labels.

For every cell type in config.HNSCC_MARKERS we build a per-cell marker SCORE
(z-scored mean log-norm expression of that type's marker genes present in `var`)
and ask how well the score separates the cells the atlas LABELS that type from
the rest, via AUROC (sklearn.metrics.roc_auc_score).

  * L1 (lineage) types are evaluated against `consensus_coarse` after mapping
    the marker key through config.COARSE_CELL_TYPES (fine -> coarse compartment).
  * immune-L2 subtypes (config.IMMUNE_COARSE_TYPES members' fine subtypes:
    CD4_T_cell, CD8_T_cell, Treg, Exhausted_CD8, NK_cell, the DC/Mono/Mac
    subsets, Mast_cell ...) are evaluated against an L2 label file IF present at
    <out-dir>/validation/stats/l2_subtype.parquet (column 'l2_label'); otherwise L2
    rows are recorded with auroc=NaN and reason='no_l2_labels' and SKIPPED from
    the gate.

The PASS/FAIL gate is L1-only: every L1 compartment's own-marker score must give
AUROC >= 0.80 against the cells the atlas assigns that compartment.

Reads X READ-ONLY via h5py CSR (never .layers). Writes:
  <out-dir>/validation/stats/marker_auroc.csv
  <out-dir>/validation/figures/marker_meanexpr_by_compartment.<png/pdf>  (matrixplot)

Usage: v2_marker_auroc.py [--atlas FILE] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

# --- import the single source of truth for marker sets / coarse maps ----------
from scforge import validation_io as vio
from scforge.config import (
    HNSCC_MARKERS,
    COARSE_CELL_TYPES,
    IMMUNE_COARSE_TYPES,
)

AUROC_MAX_CELLS = 200_000          # subsample ceiling for AUROC (documented below)
GATE_L1_AUROC = 0.80
RANDOM_SEED = 42
UNRESOLVED = {"Unresolved", "Unknown", "NA", "nan", ""}


# ----------------------------------------------------------------------------
# Categorical-aware obs reader: handles h5py.Group (categories+codes) and
# plain decoded datasets identically.
# ----------------------------------------------------------------------------
def main(atlas=None, out_dir=None) -> None:
    h5 = vio.atlas_path(atlas)
    stats, figs = vio.validation_dirs(vio.out_dir(out_dir))

    print(f"[v2_marker_auroc] atlas = {h5}", flush=True)

    # --- load X (log-norm CSR) + var index + the label column, READ-ONLY ------
    with h5py.File(h5, "r") as f:
        shape = tuple(int(s) for s in f["X"].attrs["shape"])
        X = scipy.sparse.csr_matrix(
            (f["X/data"][:], f["X/indices"][:], f["X/indptr"][:]), shape=shape
        )
        var = np.array([x.decode() for x in f["var"][f["var"].attrs["_index"]][:]])
        consensus_coarse = vio.read_obs_col(f, "consensus_coarse")
    n_cells = X.shape[0]
    print(f"  X = {X.shape} (log-norm CSR) | {len(var)} genes", flush=True)
    gene_ix = {g: i for i, g in enumerate(var)}

    # --- L2 labels (optional) --------------------------------------------------
    l2_path = stats / "l2_subtype.parquet"
    l2_labels = None
    if l2_path.exists():
        l2_df = pd.read_parquet(l2_path)
        col = "l2_label" if "l2_label" in l2_df.columns else l2_df.columns[0]
        l2_labels = l2_df[col].astype(str).to_numpy()
        if len(l2_labels) != n_cells:
            print(
                f"  WARNING l2_subtype.parquet has {len(l2_labels)} rows != {n_cells}; "
                "ignoring L2 file",
                flush=True,
            )
            l2_labels = None
        else:
            print(f"  L2 labels loaded from {l2_path.name}", flush=True)
    else:
        print(f"  no L2 label file at {l2_path.name}; L2 subtypes will be SKIPPED", flush=True)

    # --- precompute a z-scored marker score per cell-type ----------------------
    # score = mean(log-norm expr of present markers), then z-score across all cells.
    rng = np.random.default_rng(RANDOM_SEED)
    subsample = n_cells > AUROC_MAX_CELLS
    if subsample:
        sub_idx = np.sort(rng.choice(n_cells, AUROC_MAX_CELLS, replace=False))
        print(
            f"  AUROC subsample: {AUROC_MAX_CELLS:,}/{n_cells:,} cells "
            f"(seed={RANDOM_SEED})",
            flush=True,
        )
    else:
        sub_idx = np.arange(n_cells)

    rows = []
    # mean-expression matrix for the matrixplot: marker-type x compartment
    compartments = [c for c in sorted(set(consensus_coarse)) if c not in UNRESOLVED]
    # full coarse compartment vocabulary (values of COARSE_CELL_TYPES) — used to
    # decide which marker keys are themselves L1 lineages vs immune fine subtypes.
    compartments_all = set(COARSE_CELL_TYPES.values())
    meanexpr = {}  # celltype -> {compartment -> mean score}

    def auroc_row(ct, coarse, n_genes, n_present, level, labels, pos_class, score):
        """Build one result row for (marker set, level, label vector)."""
        y = (labels[sub_idx] == pos_class).astype(int)
        s = score[sub_idx]
        n_pos = int(y.sum())
        base = dict(celltype=ct, level=level, coarse=coarse, pos_class=pos_class,
                    n_markers=n_genes, n_markers_present=n_present, n_positive=n_pos)
        if n_pos == 0 or n_pos == len(y):
            base.update(auroc=np.nan,
                        mean_score_pos=float(s[y == 1].mean()) if n_pos else np.nan,
                        mean_score_neg=float(s[y == 0].mean()) if n_pos < len(y) else np.nan,
                        reason="degenerate_label_no_pos_or_no_neg")
            return base
        auroc = float(roc_auc_score(y, s))
        base.update(auroc=round(auroc, 4),
                    mean_score_pos=round(float(s[y == 1].mean()), 4),
                    mean_score_neg=round(float(s[y == 0].mean()), 4), reason="ok")
        print(f"  {level:3s} {ct:32s} pos={pos_class:14s} n_pos={n_pos:>8,} "
              f"auroc={auroc:.3f}", flush=True)
        return base

    # Every marker set is scored at L1 (its coarse compartment vs consensus_coarse)
    # so each of the 9 compartments always has at least one own-marker evaluator
    # for the gate. Immune fine subtypes ADDITIONALLY get an L2 row vs the L2 file.
    for ct, genes in HNSCC_MARKERS.items():
        present = [g for g in genes if g in gene_ix]
        n_present = len(present)
        coarse = COARSE_CELL_TYPES.get(ct, ct)
        is_immune_subtype = (coarse in IMMUNE_COARSE_TYPES) and (ct not in compartments_all)

        if n_present == 0:
            rows.append(dict(celltype=ct, level="L1", coarse=coarse, pos_class=coarse,
                             n_markers=len(genes), n_markers_present=0, n_positive=0,
                             auroc=np.nan, mean_score_pos=np.nan, mean_score_neg=np.nan,
                             reason="no_markers_in_var"))
            continue

        cols = [gene_ix[g] for g in present]
        raw = np.asarray(X[:, cols].mean(axis=1)).ravel()  # mean over markers, full cohort
        mu, sd = raw.mean(), raw.std()
        score = (raw - mu) / (sd if sd > 0 else 1.0)

        meanexpr[ct] = {
            comp: float(raw[consensus_coarse == comp].mean())
            if (consensus_coarse == comp).any() else np.nan
            for comp in compartments
        }

        # L1: this marker set's coarse compartment vs consensus_coarse
        rows.append(auroc_row(ct, coarse, len(genes), n_present, "L1",
                              consensus_coarse, coarse, score))

        # L2: immune fine subtype vs the L2 label file (if present)
        if is_immune_subtype:
            if l2_labels is None:
                rows.append(dict(celltype=ct, level="L2", coarse=coarse, pos_class=ct,
                                 n_markers=len(genes), n_markers_present=n_present,
                                 n_positive=0, auroc=np.nan, mean_score_pos=np.nan,
                                 mean_score_neg=np.nan, reason="no_l2_labels"))
            else:
                rows.append(auroc_row(ct, coarse, len(genes), n_present, "L2",
                                      l2_labels, ct, score))

    df = pd.DataFrame(rows)
    df.attrs["auroc_subsampled"] = bool(subsample)
    df.to_csv(stats / "marker_auroc.csv", index=False)
    print(f"  WROTE {stats / 'marker_auroc.csv'}", flush=True)

    # --- matrixplot: marker-type mean expression x consensus_coarse -----------
    me = pd.DataFrame(meanexpr).T  # rows = celltype, cols = compartment
    me = me.reindex(columns=compartments)
    me = me.reindex([ct for ct in HNSCC_MARKERS if ct in me.index])
    if not me.empty:
        fig, ax = plt.subplots(
            figsize=(max(6, 0.55 * len(compartments) + 2), max(6, 0.32 * len(me) + 1))
        )
        im = ax.imshow(me.values, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(compartments)))
        ax.set_xticklabels(compartments, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(me)))
        ax.set_yticklabels(me.index, fontsize=7)
        ax.set_xlabel("consensus_coarse compartment")
        ax.set_ylabel("marker set (HNSCC_MARKERS)")
        ax.set_title("Mean marker log-norm expression by compartment")
        fig.colorbar(im, ax=ax, shrink=0.6, label="mean log-norm expr")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(figs / f"marker_meanexpr_by_compartment.{ext}", dpi=150)
        plt.close(fig)
        print(f"  WROTE {figs / 'marker_meanexpr_by_compartment.png'}", flush=True)

    # --- GATE: every L1 compartment present in consensus_coarse must have at
    # least one own-marker set reaching AUROC >= 0.80. A compartment can have
    # several marker sets (e.g. Fibroblast <- CAF_general/myoCAF/iCAF_*); the
    # compartment passes on its BEST L1 AUROC.
    l1 = df[(df["level"] == "L1") & (df["reason"] == "ok")]
    best_per_comp = l1.groupby("pos_class")["auroc"].max()
    # evaluate only compartments actually present in the atlas labels
    gate_comps = [c for c in compartments if c in best_per_comp.index]
    failures = [(c, best_per_comp[c]) for c in gate_comps if best_per_comp[c] < GATE_L1_AUROC]
    missing = [c for c in compartments if c not in best_per_comp.index]
    passed = (len(gate_comps) > 0) and (not failures) and (not missing)
    if failures:
        print("  compartments below AUROC threshold (best own-marker L1):", flush=True)
        for c, a in failures:
            print(f"    {c:14s} best_auroc={a:.3f}", flush=True)
    if missing:
        print(f"  compartments with NO usable L1 marker set: {missing}", flush=True)
    note = " (subsampled)" if subsample else ""
    n_pass = len(gate_comps) - len(failures)
    print(
        f"GATE marker_auroc: {'PASS' if passed else 'FAIL'} "
        f"({n_pass}/{len(gate_comps)} compartments best-AUROC>={GATE_L1_AUROC}{note})",
        flush=True,
    )
    print("V2_MARKER_AUROC_DONE", flush=True)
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
