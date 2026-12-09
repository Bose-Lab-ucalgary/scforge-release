#!/usr/bin/env python3
"""V2 — Leave-One-Study-Out (LOSO) internal label-transfer reliability.

The leakage-free reliability headline for the atlas: for each study_accession,
train a CellTypist model on the OTHER studies (consensus_coarse as the label) on
a balanced subsample, predict the held-out study's cells, and score concordance
against that study's own consensus_coarse. Because the held-out study contributes
ZERO training cells, this measures cross-study generalisation, not memorisation.

Per held-out study S:
  * training pool = all cells with study_accession != S
  * balanced subsample to <= TRAIN_MAX_CELLS, stratified by consensus_coarse so no
    single compartment dominates the SGD
  * celltypist.train(...) on log-norm X (CellTypist expects log1p(1e4) data, which
    the atlas X already is) with consensus_coarse labels
  * predict S's cells, compare predicted_labels vs S's consensus_coarse:
      accuracy, macro-F1, per-compartment recall

Outputs (under <out-dir>/validation/):
  stats/loso_concordance.csv        study, n_cells, accuracy, macro_f1
  stats/loso_per_compartment.csv    study x compartment recall (long form)
  figures/loso_recall_heatmap.png   study x compartment recall heatmap

GATE: PASS if MEDIAN across-study accuracy >= 0.80.

Compute note: CellTypist.train uses scikit-learn (SGDClassifier / LogisticRegression);
it is CPU-bound and does NOT use the GPU, so the step needs a CPU node with plenty of memory
(see the resource table in conf/slurm.example.config). A GPU variant buys nothing for the default SGD path.

READ-ONLY on the atlas. Usage: v2_loso.py [--atlas FILE] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from scforge import validation_io as vio

RANDOM_SEED = 42
TRAIN_MAX_CELLS = 100_000   # reduced (OOM at 200k: CellTypist densifies during prep)
ACCURACY_FLOOR = 0.80       # gate on the MEDIAN across-study accuracy
NA = "NA"
# Labels that are not real compartments -> excluded from training + scoring.
EXCLUDE_LABELS = {"Unresolved", "Unknown", "NA", "nan", ""}


def balanced_subsample(labels: np.ndarray, max_cells: int, rng: np.random.Generator) -> np.ndarray:
    """Stratified subsample of indices (into `labels`) capped at max_cells.

    Equal per-class budget; classes smaller than the budget keep all cells, and
    the spare budget is redistributed greedily so the total reaches max_cells
    when possible.
    """
    classes = np.unique(labels)
    by_class = {c: np.flatnonzero(labels == c) for c in classes}
    if len(labels) <= max_cells:
        return np.arange(len(labels))
    budget = max_cells // len(classes)
    chosen: list[np.ndarray] = []
    leftover = 0
    deferred = []
    for c, idx in by_class.items():
        if idx.shape[0] <= budget:
            chosen.append(idx)
            leftover += budget - idx.shape[0]
        else:
            deferred.append((c, idx))
    # redistribute leftover budget across the larger classes
    extra = leftover // max(1, len(deferred)) if deferred else 0
    for c, idx in deferred:
        take = min(idx.shape[0], budget + extra)
        chosen.append(rng.choice(idx, size=take, replace=False))
    out = np.concatenate(chosen)
    if out.shape[0] > max_cells:
        out = rng.choice(out, size=max_cells, replace=False)
    return np.sort(out)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    # Average F1 ONLY over classes PRESENT in the held-out study (support>0), matching
    # sklearn's average='macro' on present labels. A compartment the study lacks is not
    # scored as F1=0.
    f1s = []
    for c in classes:
        support = int((y_true == c).sum())
        if support == 0:
            continue
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / support
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return float(np.mean(f1s)) if f1s else float("nan")


def per_compartment_recall(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    out = {}
    for c in classes:
        m = y_true == c
        n = int(m.sum())
        out[c] = float((y_pred[m] == c).mean()) if n else float("nan")
    return out


def main(atlas=None, out_dir=None) -> int:
    h5 = vio.atlas_path(atlas)
    stats, figs = vio.validation_dirs(vio.out_dir(out_dir))

    import celltypist

    rng = np.random.default_rng(RANDOM_SEED)
    print(f"[v2] atlas = {h5}", flush=True)
    with h5py.File(h5, "r") as f:
        n_obs = int(f["X"].attrs["shape"][0])
        n_genes = int(f["X"].attrs["shape"][1])
        study = vio.read_obs_col(f, "study_accession")
        coarse = vio.read_obs_col(f, "consensus_coarse")
        var_names = vio.var_index(f)

    studies = sorted(set(study.tolist()))
    classes = sorted({c for c in set(coarse.tolist()) if c not in EXCLUDE_LABELS})
    print(f"[v2] {n_obs:,} cells | {len(studies)} studies | {len(classes)} compartments {classes}", flush=True)

    # cells eligible to participate (real-compartment labels only)
    eligible = np.array([c not in EXCLUDE_LABELS for c in coarse])

    conc_rows = []
    comp_rows = []
    for s in studies:
        held_mask = (study == s) & eligible
        train_mask = (study != s) & eligible
        n_held = int(held_mask.sum())
        if n_held == 0:
            print(f"[v2]   study {s}: no eligible held-out cells; skip", flush=True)
            continue

        # ---- balanced training subsample (indices into full obs) ----
        train_idx_all = np.flatnonzero(train_mask)
        sub = balanced_subsample(coarse[train_idx_all], TRAIN_MAX_CELLS, rng)
        train_idx = np.sort(train_idx_all[sub])
        held_idx = np.flatnonzero(held_mask)
        print(f"[v2] === hold out {s}: train {train_idx.shape[0]:,} / predict {n_held:,} ===", flush=True)

        # ---- load only the needed rows of X (train + held), build AnnData ----
        with h5py.File(h5, "r") as f:
            X_train = vio.load_csr_rows(f, train_idx, n_genes)
            X_held = vio.load_csr_rows(f, held_idx, n_genes)
        a_train = ad.AnnData(X=X_train)
        a_train.var_names = var_names
        a_train.obs["coarse"] = pd.Categorical(coarse[train_idx])

        # ---- train CellTypist on the OTHER studies (sklearn SGD; CPU-bound) ----
        model = celltypist.train(
            a_train,
            labels="coarse",
            n_jobs=8,
            use_SGD=True,
            mini_batch=True,
            feature_selection=False,
            check_expression=False,
        )
        del a_train, X_train

        a_held = ad.AnnData(X=X_held)
        a_held.var_names = var_names
        pred = celltypist.annotate(a_held, model=model, majority_voting=False)
        y_pred = np.asarray(pred.predicted_labels["predicted_labels"]).astype(str)
        y_true = coarse[held_idx].astype(str)
        del a_held, X_held, model

        acc = float((y_pred == y_true).mean())
        mf1 = macro_f1(y_true, y_pred, classes)
        conc_rows.append({"study": s, "n_cells": n_held, "accuracy": round(acc, 4),
                          "macro_f1": round(mf1, 4)})
        recalls = per_compartment_recall(y_true, y_pred, classes)
        for c, r in recalls.items():
            comp_rows.append({"study": s, "compartment": c,
                              "recall": round(r, 4) if not np.isnan(r) else float("nan"),
                              "n_true": int((y_true == c).sum())})
        print(f"[v2]   {s}: acc={acc:.3f} macroF1={mf1:.3f}", flush=True)

    conc_df = pd.DataFrame(conc_rows).sort_values("accuracy")
    comp_df = pd.DataFrame(comp_rows)
    conc_df.to_csv(stats / "loso_concordance.csv", index=False)
    comp_df.to_csv(stats / "loso_per_compartment.csv", index=False)

    print("\n[v2] concordance:", flush=True)
    print(conc_df.to_string(index=False), flush=True)

    try:
        _heatmap(figs / "loso_recall_heatmap.png", comp_df, classes)
    except Exception as e:
        print(f"[v2] heatmap skipped: {e}", flush=True)

    median_acc = float(conc_df["accuracy"].median()) if len(conc_df) else float("nan")
    passed = (not np.isnan(median_acc)) and median_acc >= ACCURACY_FLOOR
    print(f"\n[v2] median across-study accuracy = {median_acc:.3f} (floor {ACCURACY_FLOOR})", flush=True)
    print(f"V2_LOSO: {'PASS' if passed else 'FAIL'}", flush=True)
    print("V2_LOSO_DONE", flush=True)
    return 0 if passed else 1


def _heatmap(out_png, comp_df, classes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if comp_df.empty:
        return
    pivot = comp_df.pivot(index="study", columns="compartment", values="recall")
    pivot = pivot.reindex(columns=[c for c in classes if c in pivot.columns])
    fig, ax = plt.subplots(figsize=(max(6, 0.8 * pivot.shape[1]), max(4, 0.5 * pivot.shape[0])))
    im = ax.imshow(pivot.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index, fontsize=8)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=6, color="white" if v < 0.6 else "black")
    ax.set_title("LOSO per-compartment recall (held-out study)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="recall")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[v2] wrote {out_png}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    vio.add_io_args(ap)
    a = ap.parse_args()
    try:
        rc = main(a.atlas, a.out_dir)
    except vio.MissingInput as e:
        sys.exit(f"error: {e}")
    sys.exit(rc)
