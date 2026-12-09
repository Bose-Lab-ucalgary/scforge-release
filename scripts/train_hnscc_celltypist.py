#!/usr/bin/env python
"""Train a custom HNSCC CellTypist model on the harmonized reference.

Produces a tissue-matched, WHOLE-OBJECT (tumor-aware) coarse cell-type classifier
that, unlike the built-in immune-only ``Immune_All_*`` models, can call the
non-immune compartments present in an HNSCC tumor -- crucially **Epithelial**
(malignant) -- as well as Fibroblast/Endothelial/Pericyte.

Pipeline
--------
1. INSPECT/PREP  -- report per-study x ``harmonized_coarse`` and per-``label_source``
   composition; normalize raw counts (``layers["counts"]``) to log1p(CPM/1e4),
   the exact convention ``celltypist.train`` documents.
2. TRAIN (production) -- ``celltypist.train`` on ALL cells, ``harmonized_coarse``
   labels, ``feature_selection=True``. Saved to ``models/celltypist_hnscc_coarse.pkl``
   with a sidecar JSON (n_features, classes, params, the label sources).
3. LOSO CV (--mode loso) -- leave-one-study-out (2 studies => 2 folds): train on one
   study, predict the other; per-fold + overall accuracy/macro-F1 + confusion matrix,
   plus a per-``label_source`` accuracy breakdown. This is the cross-study
   (HPV+/- + Smart-seq2 vs 10x) generalization estimate.

Label sources (recorded in the sidecar):
  GSE164690 (123,898 / 129,457 cells) labels are derived from the authors'
  published Supp-Fig-1 marker scheme (no per-cell author labels in GEO;
  CD45-sort guarded), tagged ``label_source=marker_derived_published_scheme``.
  GSE103322 (5,559 cells) carries the authors' per-cell labels
  (``label_source=author``). See docs/celltypist_model.md.

Usage (heavy steps go via sbatch -- 129k x 38k ~= 4.3 GB; login node is memory-capped)
  python scripts/train_hnscc_celltypist.py --mode train --ref <ref.h5ad> \
      --out-model celltypist_hnscc_coarse.pkl
  python scripts/train_hnscc_celltypist.py --mode loso  --ref <ref.h5ad> \
      --out-dir  models/loso_cv
  python scripts/train_hnscc_celltypist.py --mode validate --model <model.pkl> \
      --ref <ref.h5ad>           # load-back + predict on a balanced slice of the reference (a fit check)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# --- defaults ---------------------------------------------------------------
LABEL_COL = "harmonized_coarse"
STUDY_COL = "study"
LABEL_SOURCE_COL = "label_source"
COUNTS_LAYER = "counts"
RANDOM_SEED = 0
MIN_CLASS_CELLS = 10  # LR needs >1 per class per fold; 10 is a safe floor


# ============================================================================
# PURE HELPERS (unit-tested in tests/test_train_hnscc_celltypist.py)
# ============================================================================

def normalize_log1p_cpm10k(adata) -> None:
    """In-place: set ``X`` to log1p(CPM/1e4) computed FROM ``layers["counts"]``.

    This is the normalization ``celltypist.train`` documents (library-size
    normalize each cell to 10,000 then natural-log1p). We always recompute from
    the raw ``counts`` layer so an already-transformed ``X`` cannot leak in.
    """
    import scanpy as sc

    if COUNTS_LAYER not in adata.layers:
        raise KeyError(
            f"reference has no layers['{COUNTS_LAYER}'] -- cannot recover raw counts"
        )
    adata.X = adata.layers[COUNTS_LAYER].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)


def loso_splits(study: pd.Series) -> list[dict]:
    """Leave-one-study-out folds.

    For each unique study S: test = cells with study==S, train = all others.
    Returns a list of dicts ``{held_out_study, train_idx, test_idx}`` with
    positional integer indices into ``study``.
    """
    study = pd.Series(study).reset_index(drop=True)
    folds = []
    for s in sorted(study.unique()):
        test_mask = (study == s).to_numpy()
        folds.append(
            {
                "held_out_study": s,
                "train_idx": np.where(~test_mask)[0],
                "test_idx": np.where(test_mask)[0],
            }
        )
    return folds


def composition_table(obs: pd.DataFrame, row: str, col: str) -> pd.DataFrame:
    """Cross-tab of cell counts (``row`` x ``col``) for the composition report."""
    return pd.crosstab(obs[row], obs[col])


def drop_tiny_classes(labels: pd.Series, min_cells: int = MIN_CLASS_CELLS) -> np.ndarray:
    """Boolean keep-mask removing cells whose class has < ``min_cells`` members."""
    labels = pd.Series(labels).reset_index(drop=True)
    vc = labels.value_counts()
    big = set(vc[vc >= min_cells].index)
    return labels.isin(big).to_numpy()


# ============================================================================
# HEAVY STEPS (run via sbatch)
# ============================================================================

def _load_ref(ref_path: str):
    import scanpy as sc

    print(f"[load] reading {ref_path}", flush=True)
    adata = sc.read_h5ad(ref_path)
    print(f"[load] {adata.n_obs:,} cells x {adata.n_vars:,} genes", flush=True)
    for c in (LABEL_COL, STUDY_COL, COUNTS_LAYER):
        if c == COUNTS_LAYER:
            if c not in adata.layers:
                raise KeyError(f"missing layers['{c}']")
        elif c not in adata.obs.columns:
            raise KeyError(f"missing obs['{c}']")
    return adata


def _report_composition(adata) -> dict:
    sxc = composition_table(adata.obs, STUDY_COL, LABEL_COL)
    print("\n=== study x harmonized_coarse ===")
    print(sxc.T.to_string())
    out = {"study_by_coarse": sxc.to_dict()}
    if LABEL_SOURCE_COL in adata.obs.columns:
        lxc = composition_table(adata.obs, LABEL_SOURCE_COL, LABEL_COL)
        print("\n=== label_source x harmonized_coarse ===")
        print(lxc.T.to_string())
        out["label_source_by_coarse"] = lxc.to_dict()
        print("\n=== label_source totals ===")
        print(adata.obs[LABEL_SOURCE_COL].value_counts().to_string())
    return out


def _train_model(adata, label_col: str, use_sgd: bool, n_jobs: int):
    """Wrapper around celltypist.train with our standard params."""
    import celltypist

    params = dict(
        labels=adata.obs[label_col].astype(str).values,
        feature_selection=True,
        balance_cell_type=True,  # classes span 395 (Pericyte) .. 45,591 (T_cell)
        n_jobs=n_jobs,
        max_iter=300,
        random_state=RANDOM_SEED,   # passed to the scikit-learn classifier: a rerun on the same reference gives the same model
    )
    if use_sgd:
        params.update(use_SGD=True, mini_batch=True, batch_number=100, batch_size=1000)
    print(f"[train] celltypist.train(use_SGD={use_sgd}) ...", flush=True)
    model = celltypist.train(adata, **params)
    return model, params


def cmd_train(args) -> None:
    adata = _load_ref(args.ref)
    comp = _report_composition(adata)
    normalize_log1p_cpm10k(adata)

    model, params = _train_model(adata, LABEL_COL, args.use_sgd, args.n_jobs)

    out_model = Path(args.out_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    model.write(str(out_model))
    print(f"[train] wrote {out_model}", flush=True)

    classes = sorted(map(str, model.cell_types))
    n_features = int(len(model.features))
    sidecar = {
        "model_path": str(out_model),
        "trained_on": Path(args.ref).name,
        "n_cells": int(adata.n_obs),
        "n_genes_input": int(adata.n_vars),
        "label_column": LABEL_COL,
        "label_level": "coarse",
        "classes": classes,
        "n_classes": len(classes),
        "n_features_selected": n_features,
        "normalization": "log1p(CPM/1e4) from layers['counts'] (celltypist convention)",
        "training_params": {k: v for k, v in params.items() if k != "labels"},
        "celltypist_version": _ct_version(),
        "composition": comp,
        "model_type": "whole-object, tumor-aware coarse classifier "
        "(NOT immune-only; calls Epithelial/Fibroblast/Endothelial/Pericyte)",
        "label_sources": (
            "123,898/129,457 cells (GSE164690) carry marker_derived_published_scheme "
            "labels (the authors' published Supp-Fig-1 marker scheme, CD45-sort "
            "guarded; no per-cell author labels in GEO). 5,559 cells (GSE103322) "
            "carry the authors' per-cell labels. See docs/celltypist_model.md"
        ),
    }
    sidecar_path = out_model.with_suffix(".json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2))
    print(f"[train] wrote sidecar {sidecar_path}", flush=True)
    print(f"[train] classes={classes}  n_features={n_features}", flush=True)


def cmd_loso(args) -> None:
    import celltypist
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
    )

    adata = _load_ref(args.ref)
    _report_composition(adata)
    normalize_log1p_cpm10k(adata)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y_all = adata.obs[LABEL_COL].astype(str).reset_index(drop=True)
    lsrc_all = (
        adata.obs[LABEL_SOURCE_COL].astype(str).reset_index(drop=True)
        if LABEL_SOURCE_COL in adata.obs.columns
        else None
    )
    all_classes = sorted(y_all.unique())

    folds = loso_splits(adata.obs[STUDY_COL])
    fold_results = []
    pooled_true, pooled_pred, pooled_src = [], [], []

    for fold in folds:
        held = fold["held_out_study"]
        tr_idx, te_idx = fold["train_idx"], fold["test_idx"]
        # guard: classes too small in the TRAIN study cannot be learned
        tr_labels = y_all.iloc[tr_idx]
        keep_class_mask = drop_tiny_classes(tr_labels, MIN_CLASS_CELLS)
        tr_idx_kept = tr_idx[keep_class_mask]
        dropped = sorted(set(tr_labels) - set(y_all.iloc[tr_idx_kept]))
        if dropped:
            print(f"[loso:{held}] dropped tiny train classes: {dropped}", flush=True)

        ad_tr = adata[tr_idx_kept].copy()
        ad_te = adata[te_idx].copy()
        print(
            f"[loso] held_out={held}  train={ad_tr.n_obs:,} ({sorted(set(y_all.iloc[tr_idx_kept]))})"
            f"  test={ad_te.n_obs:,}",
            flush=True,
        )
        model, _ = _train_model(ad_tr, LABEL_COL, args.use_sgd, args.n_jobs)
        pred = celltypist.annotate(ad_te, model=model, majority_voting=False)
        y_pred = pred.predicted_labels["predicted_labels"].astype(str).to_numpy()
        y_true = y_all.iloc[te_idx].to_numpy()

        acc = float(accuracy_score(y_true, y_pred))
        mf1 = float(f1_score(y_true, y_pred, labels=all_classes, average="macro", zero_division=0))
        cm = confusion_matrix(y_true, y_pred, labels=all_classes)
        print(f"[loso:{held}] acc={acc:.3f}  macroF1={mf1:.3f}", flush=True)

        cm_df = pd.DataFrame(cm, index=all_classes, columns=all_classes)
        cm_df.to_csv(out_dir / f"confusion_heldout_{held}.csv")
        fr = {"held_out_study": held, "n_test": int(len(y_true)),
              "accuracy": acc, "macro_f1": mf1,
              "test_classes_present": sorted(set(y_true)),
              "predicted_classes": sorted(set(y_pred))}
        if lsrc_all is not None:
            src = lsrc_all.iloc[te_idx].to_numpy()
            by_src = {}
            for s in sorted(set(src)):
                m = src == s
                by_src[s] = {
                    "n": int(m.sum()),
                    "accuracy": float(accuracy_score(y_true[m], y_pred[m])),
                }
            fr["by_label_source"] = by_src
            pooled_src.append(src)
        fold_results.append(fr)
        pooled_true.append(y_true)
        pooled_pred.append(y_pred)

    yt = np.concatenate(pooled_true)
    yp = np.concatenate(pooled_pred)
    overall = {
        "overall_accuracy": float(accuracy_score(yt, yp)),
        "overall_macro_f1": float(
            f1_score(yt, yp, labels=all_classes, average="macro", zero_division=0)
        ),
        "n_total": int(len(yt)),
    }
    cm_overall = pd.DataFrame(
        confusion_matrix(yt, yp, labels=all_classes), index=all_classes, columns=all_classes
    )
    cm_overall.to_csv(out_dir / "confusion_overall.csv")
    print("\n=== LOSO overall confusion matrix (rows=true, cols=pred) ===")
    print(cm_overall.to_string())
    print(f"\n[loso] overall acc={overall['overall_accuracy']:.3f}  "
          f"macroF1={overall['overall_macro_f1']:.3f}", flush=True)

    if pooled_src:
        src = np.concatenate(pooled_src)
        overall["by_label_source"] = {
            s: {
                "n": int((src == s).sum()),
                "accuracy": float(accuracy_score(yt[src == s], yp[src == s])),
            }
            for s in sorted(set(src))
        }

    report = {
        "design": "leave-one-study-out (2 studies => 2 folds)",
        "studies": [f["held_out_study"] for f in folds],
        "classes": all_classes,
        "note": (
            "Two studies give a 2-fold LOSO. Each fold trains on one study and "
            "predicts the other: GSE164690 (10x, HPV+/-, all compartments, "
            "marker-derived labels) vs GSE103322 (Smart-seq2, HPV-, oral cavity, "
            "author labels). Cross-study numbers reflect differences in platform, "
            "label scheme and compartment coverage; the production model is "
            "trained on both."
        ),
        "folds": fold_results,
        "overall": overall,
        "min_class_cells": MIN_CLASS_CELLS,
        "celltypist_version": _ct_version(),
    }
    (out_dir / "loso_report.json").write_text(json.dumps(report, indent=2))
    print(f"[loso] wrote {out_dir / 'loso_report.json'}", flush=True)


def cmd_validate(args) -> None:
    """Load the saved model back and predict on a balanced slice of the training reference (a fit check)."""
    import celltypist
    from celltypist import models

    print(f"[validate] loading model {args.model}", flush=True)
    model = models.Model.load(model=args.model)
    print(f"[validate] model classes: {sorted(map(str, model.cell_types))}", flush=True)
    print(f"[validate] n_features: {len(model.features)}", flush=True)

    adata = _load_ref(args.ref)
    # small balanced slice across coarse classes
    rng = np.random.default_rng(RANDOM_SEED)
    idx = []
    for cls, sub in adata.obs.groupby(LABEL_COL, observed=True):
        take = min(args.n_per_class, len(sub))
        idx.extend(rng.choice(np.where((adata.obs[LABEL_COL] == cls).to_numpy())[0],
                              size=take, replace=False).tolist())
    idx = sorted(set(idx))
    sl = adata[idx].copy()
    normalize_log1p_cpm10k(sl)
    pred = celltypist.annotate(sl, model=model, majority_voting=False)
    yp = pred.predicted_labels["predicted_labels"].astype(str)
    yt = sl.obs[LABEL_COL].astype(str).to_numpy()

    print("\n=== predicted-label counts on the slice ===")
    print(yp.value_counts().to_string())
    epi = int((yp == "Epithelial").sum())
    print(f"\n[validate] Epithelial predicted on {epi} cells "
          f"(immune-only model could NEVER do this) -> {'OK' if epi > 0 else 'MISSING'}")
    from sklearn.metrics import accuracy_score

    print(f"[validate] slice accuracy vs harmonized_coarse: "
          f"{accuracy_score(yt, yp.to_numpy()):.3f}")
    # spot-check: non-immune true cells get non-immune predictions, not immune subtypes
    immune = {"T_cell", "NK", "B_cell", "Myeloid", "Mast"}
    nonimm_true = ~pd.Series(yt).isin(immune)
    nonimm_pred_ok = (~yp.reset_index(drop=True).isin(immune))[nonimm_true.to_numpy()]
    print(f"[validate] of non-immune TRUE cells, "
          f"{nonimm_pred_ok.mean():.1%} predicted non-immune")


def _ct_version() -> str:
    try:
        from importlib.metadata import version

        return version("celltypist")
    except Exception:  # pragma: no cover
        return "unknown"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=["train", "loso", "validate"])
    p.add_argument("--ref", required=True, help="harmonized reference h5ad")
    p.add_argument("--out-model", default="models/celltypist_hnscc_coarse.pkl")
    p.add_argument("--out-dir", default="models/loso_cv")
    p.add_argument("--model", default="models/celltypist_hnscc_coarse.pkl",
                   help="(validate) trained model .pkl to load back")
    p.add_argument("--use-sgd", action="store_true",
                   help="use SGD + mini-batch LR (faster on large n)")
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--n-per-class", type=int, default=200,
                   help="(validate) cells per coarse class in the slice")
    args = p.parse_args()

    if args.mode == "train":
        cmd_train(args)
    elif args.mode == "loso":
        cmd_loso(args)
    elif args.mode == "validate":
        cmd_validate(args)


if __name__ == "__main__":
    main()
