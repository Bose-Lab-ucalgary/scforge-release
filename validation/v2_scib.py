#!/usr/bin/env python3
"""V2 — quantitative integration benchmark (scib-metrics) for the deep atlas.

Scores the two integration embeddings carried in obsm (X_scVI, X_harmony) with a
batch-correction panel and a bio-conservation panel, using:
    batch  = sample_id  (and study_accession as a coarser batch, if cheap)
    label  = consensus_coarse

Package trap: `scib_metrics` (jax-based, fast) and `scib`
(the older R-port-flavoured package) are DIFFERENT packages with DIFFERENT APIs.
We PREFER `scib_metrics` and fall back to `scib` only if the former is absent,
printing which one was used.

Metrics (best-effort; any single metric that errors is recorded as NaN, never
aborts the run):
  Bio-conservation : NMI, ARI (KMeans/Leiden cluster vs label), ASW_label
                     (silhouette_label), cLISI (clisi_knn)
  Batch            : iLISI (ilisi_knn), graph connectivity, kBET, silhouette_batch

LISI / kBET / silhouette are O(n^2)-ish in neighbour graph cost, so the heavy
panel runs on a SEEDED ~250k-cell stratified-by-label subsample (documented in
the output). NMI/ARI/ASW_label/graph-conn run on the same subsample for a
self-consistent table.

Reads obsm + obs READ-ONLY (never touches X / .layers). Writes:
  <out-dir>/validation/stats/scib_metrics.csv
  <out-dir>/validation/figures/scib_metrics_bar.<png/pdf>

Usage: v2_scib.py [--atlas FILE] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scforge import validation_io as vio

SUBSAMPLE_N = 250_000
RANDOM_SEED = 42
UNRESOLVED = {"Unresolved", "Unknown", "NA", "nan", ""}
EMBEDDINGS = ["X_scVI", "X_harmony"]
BATCH_KEYS = ["sample_id", "study_accession"]
LABEL_KEY = "consensus_coarse"


def codes_from(labels: np.ndarray) -> np.ndarray:
    """Stable integer codes (for scib_metrics knn-LISI which wants int labels)."""
    uniq = {v: i for i, v in enumerate(sorted(set(labels)))}
    return np.array([uniq[v] for v in labels], dtype=np.int64)


def stratified_subsample(label: np.ndarray, n_target: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(label)
    if n <= n_target:
        return np.arange(n)
    # proportional allocation per label, at least 1 per non-empty class
    idx_all = []
    classes, counts = np.unique(label, return_counts=True)
    frac = n_target / n
    for c in classes:
        ci = np.where(label == c)[0]
        take = max(1, int(round(len(ci) * frac)))
        take = min(take, len(ci))
        idx_all.append(rng.choice(ci, take, replace=False))
    idx = np.sort(np.concatenate(idx_all))
    if len(idx) > n_target:  # trim overshoot from rounding
        idx = np.sort(rng.choice(idx, n_target, replace=False))
    return idx


def main(atlas=None, out_dir=None) -> None:
    h5 = vio.atlas_path(atlas)
    stats, figs = vio.validation_dirs(vio.out_dir(out_dir))

    # --- which scib package? (the trap) ---------------------------------------
    backend = None
    try:
        import scib_metrics  # noqa: F401
        backend = "scib_metrics"
    except Exception:
        try:
            import scib  # noqa: F401
            backend = "scib"
        except Exception:
            print("FATAL: neither scib_metrics nor scib importable", flush=True)
            print("GATE scib: FAIL (no scib backend)", flush=True)
            print("V2_SCIB_DONE", flush=True)
            return False
    print(f"[v2_scib] atlas = {h5}", flush=True)
    print(f"  backend = {backend}", flush=True)

    # --- load embeddings + label + batches, READ-ONLY -------------------------
    with h5py.File(h5, "r") as f:
        avail = list(f["obsm"].keys())
        embs = {e: f["obsm"][e][:] for e in EMBEDDINGS if e in avail}
        label = vio.read_obs_col(f, LABEL_KEY)
        batches = {b: vio.read_obs_col(f, b) for b in BATCH_KEYS if b in f["obs"]}
    n_cells = label.shape[0]
    print(f"  cells={n_cells:,} | embeddings={list(embs)} | batches={list(batches)}", flush=True)
    if not embs:
        print("GATE scib: FAIL (no scVI/harmony embeddings found)", flush=True)
        print("V2_SCIB_DONE", flush=True)
        return False

    # --- drop Unresolved cells from the benchmark, then stratified subsample ---
    keep = ~np.isin(label, list(UNRESOLVED))
    sub = stratified_subsample(label[keep], SUBSAMPLE_N, RANDOM_SEED)
    keep_idx = np.where(keep)[0][sub]
    print(
        f"  benchmark on {len(keep_idx):,} cells "
        f"(label-stratified subsample of {int(keep.sum()):,} resolved; seed={RANDOM_SEED})",
        flush=True,
    )

    lab = label[keep_idx]
    lab_codes = codes_from(lab)

    rows = []

    def add(emb, batch_name, metric, value):
        rows.append(dict(embedding=emb, batch_key=batch_name, metric=metric,
                         value=(float(value) if value == value else np.nan)))

    if backend == "scib_metrics":
        from scib_metrics import (
            nmi_ari_cluster_labels_kmeans,
            silhouette_label,
            silhouette_batch,
            ilisi_knn,
            clisi_knn,
            kbet,
            graph_connectivity,
        )
        from scib_metrics.nearest_neighbors import pynndescent

        for emb_name, emb_full in embs.items():
            Z = np.asarray(emb_full[keep_idx], dtype=np.float32)
            print(f"  -- {emb_name}: building kNN ({Z.shape}) ...", flush=True)
            try:
                knn = pynndescent(Z, n_neighbors=90, random_state=RANDOM_SEED)
            except Exception as e:  # noqa: BLE001
                print(f"     kNN FAILED: {e}", flush=True)
                knn = None

            # bio-conservation: NMI/ARI (kmeans clustering vs label)
            try:
                na = nmi_ari_cluster_labels_kmeans(Z, lab_codes)
                add(emb_name, LABEL_KEY, "NMI", na["nmi"])
                add(emb_name, LABEL_KEY, "ARI", na["ari"])
            except Exception as e:  # noqa: BLE001
                print(f"     NMI/ARI FAILED: {e}", flush=True)
                add(emb_name, LABEL_KEY, "NMI", np.nan)
                add(emb_name, LABEL_KEY, "ARI", np.nan)
            # ASW label
            try:
                add(emb_name, LABEL_KEY, "ASW_label", silhouette_label(Z, lab_codes))
            except Exception as e:  # noqa: BLE001
                print(f"     ASW_label FAILED: {e}", flush=True)
                add(emb_name, LABEL_KEY, "ASW_label", np.nan)
            # cLISI (label LISI) — bio conservation
            if knn is not None:
                try:
                    add(emb_name, LABEL_KEY, "cLISI", clisi_knn(knn, lab_codes))
                except Exception as e:  # noqa: BLE001
                    print(f"     cLISI FAILED: {e}", flush=True)
                    add(emb_name, LABEL_KEY, "cLISI", np.nan)

            # batch panel — per batch key
            for bname, bvals in batches.items():
                bcodes = codes_from(bvals[keep_idx])
                if knn is not None:
                    try:
                        add(emb_name, bname, "iLISI", ilisi_knn(knn, bcodes))
                    except Exception as e:  # noqa: BLE001
                        print(f"     iLISI[{bname}] FAILED: {e}", flush=True)
                        add(emb_name, bname, "iLISI", np.nan)
                    try:
                        gc = graph_connectivity(knn, lab_codes)
                        add(emb_name, bname, "graph_connectivity", gc)
                    except Exception as e:  # noqa: BLE001
                        print(f"     graph_conn[{bname}] FAILED: {e}", flush=True)
                        add(emb_name, bname, "graph_connectivity", np.nan)
                    try:
                        kb = kbet(knn, bcodes)
                        # scib_metrics.kbet returns (acceptance_rate, mean statistic, mean p-value)
                        add(emb_name, bname, "kBET", kb["accept_rate"] if isinstance(kb, dict) else (kb[0] if isinstance(kb, (tuple, list)) else kb))
                    except Exception as e:  # noqa: BLE001
                        print(f"     kBET[{bname}] FAILED: {e}", flush=True)
                        add(emb_name, bname, "kBET", np.nan)
                try:
                    add(emb_name, bname, "silhouette_batch",
                        silhouette_batch(Z, lab_codes, bcodes))
                except Exception as e:  # noqa: BLE001
                    print(f"     silhouette_batch[{bname}] FAILED: {e}", flush=True)
                    add(emb_name, bname, "silhouette_batch", np.nan)

    else:  # backend == "scib" : older AnnData-API package
        import anndata as ad
        import scanpy as sc
        import scib

        for emb_name, emb_full in embs.items():
            Z = np.asarray(emb_full[keep_idx], dtype=np.float32)
            obs = pd.DataFrame(
                {LABEL_KEY: pd.Categorical(lab)},
                index=[f"c{i}" for i in range(len(keep_idx))],
            )
            for bname, bvals in batches.items():
                obs[bname] = pd.Categorical(bvals[keep_idx])
            adata = ad.AnnData(X=np.zeros((len(keep_idx), 1), dtype=np.float32), obs=obs)
            adata.obsm["X_emb"] = Z
            sc.pp.neighbors(adata, use_rep="X_emb", random_state=RANDOM_SEED)
            try:
                cl = scib.metrics.cluster_optimal_resolution(
                    adata, label_key=LABEL_KEY, cluster_key="cl", verbose=False
                )  # noqa: F841
            except Exception:
                sc.tl.leiden(adata, key_added="cl")
            try:
                add(emb_name, LABEL_KEY, "NMI",
                    scib.metrics.nmi(adata, "cl", LABEL_KEY))
                add(emb_name, LABEL_KEY, "ARI",
                    scib.metrics.ari(adata, "cl", LABEL_KEY))
            except Exception as e:  # noqa: BLE001
                print(f"     NMI/ARI FAILED: {e}", flush=True)
            try:
                add(emb_name, LABEL_KEY, "ASW_label",
                    scib.metrics.silhouette(adata, LABEL_KEY, "X_emb"))
            except Exception as e:  # noqa: BLE001
                print(f"     ASW_label FAILED: {e}", flush=True)
            for bname in batches:
                try:
                    add(emb_name, bname, "graph_connectivity",
                        scib.metrics.graph_connectivity(adata, LABEL_KEY))
                except Exception as e:  # noqa: BLE001
                    print(f"     graph_conn[{bname}] FAILED: {e}", flush=True)
                try:
                    add(emb_name, bname, "iLISI",
                        scib.metrics.ilisi_graph(adata, bname, type_="embed", use_rep="X_emb"))
                    add(emb_name, bname, "silhouette_batch",
                        scib.metrics.silhouette_batch(adata, bname, LABEL_KEY, "X_emb"))
                except Exception as e:  # noqa: BLE001
                    print(f"     batch metrics[{bname}] FAILED: {e}", flush=True)

    df = pd.DataFrame(rows)
    df["n_cells_eval"] = len(keep_idx)
    df["subsampled"] = True
    df["backend"] = backend
    df.to_csv(stats / "scib_metrics.csv", index=False)
    print(f"  WROTE {stats / 'scib_metrics.csv'}", flush=True)

    # --- bar figure: grouped by metric, hue=embedding (sample_id batch) -------
    try:
        plot_df = df[df["batch_key"].isin([LABEL_KEY, "sample_id"])].copy()
        piv = plot_df.pivot_table(index="metric", columns="embedding", values="value")
        if not piv.empty:
            fig, ax = plt.subplots(figsize=(max(7, 1.0 * len(piv) + 2), 5))
            piv.plot(kind="bar", ax=ax)
            ax.set_ylabel("metric value")
            ax.set_title("scib-metrics: integration benchmark (batch=sample_id, label=consensus_coarse)")
            ax.axhline(0, color="k", lw=0.6)
            ax.legend(title="embedding")
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            fig.tight_layout()
            for ext in ("png", "pdf"):
                fig.savefig(figs / f"scib_metrics_bar.{ext}", dpi=150)
            plt.close(fig)
            print(f"  WROTE {figs / 'scib_metrics_bar.png'}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"  figure FAILED: {e}", flush=True)

    # --- GATE: every embedding has a positive NMI or ARI and a computed batch metric (iLISI or graph connectivity)
    emb_names = sorted(df["embedding"].unique())
    bio = df[df["metric"].isin(["NMI", "ARI"])]
    batch_metrics = df[df["metric"].isin(["iLISI", "graph_connectivity", "kBET", "silhouette_batch"])]
    bio_ok = bool(len(emb_names)) and all(((bio[bio.embedding == e]["value"].dropna()) > 0).any() for e in emb_names)
    batch_ok = bool(len(emb_names)) and all(len(batch_metrics[batch_metrics.embedding == e]["value"].dropna()) > 0 for e in emb_names)
    passed = bio_ok and batch_ok
    print(
        f"GATE scib: {'PASS' if passed else 'FAIL'} "
        f"(NMI/ARI>0 for every embedding: {bio_ok} [{len(bio['value'].dropna())} vals], batch metrics computed for every embedding: "
        f"{batch_ok} [{len(batch_metrics['value'].dropna())} vals]; subsample={len(keep_idx):,})",
        flush=True,
    )
    print("V2_SCIB_DONE", flush=True)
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
