#!/usr/bin/env python3
"""V1 — Level-2 IMMUNE subtype resolution (atlas L2 label source of truth).

The deep atlas calls only COARSE immune compartments (consensus_coarse: T_cell,
NK, Myeloid, B_cell, Mast). This script resolves each immune compartment into its
Level-2 subtypes and emits the canonical, index-aligned L2 label table that other
validation experiments + the public obs append depend on.

For each immune compartment, restricted to the cells the atlas calls that
compartment (consensus_coarse == compartment):
  (a) subcluster on obsm[X_scVI] of those cells (Leiden res ~1.0; a FAISS-kNN
      graph is built for speed, then leidenalg over that graph);
  (b) assign each subcluster to an L2 subtype = argmax over that compartment's
      candidate subtypes of the mean per-cell marker score (mean of log-norm
      z-less raw expression of the subtype's marker genes, read X-via-h5py CSR);
  (c) write <out-dir>/validation/stats/l2_subtype.parquet, FULL length (n_obs,
      atlas obs order) — columns l2_subtype, l2_compartment. Non-immune +
      Unresolved cells get "NA".

Candidate subtypes (drawn from config.HNSCC_MARKERS + a few inline cycling/CD56
signatures the config does not key separately):
  T_cell   -> CD4_T_cell / CD8_T_cell / Treg / Exhausted_CD8 / Cycling_T
  NK       -> NK_CD56bright (NCAM1) / NK_CD56dim (FCGR3A)
  Myeloid  -> Monocyte / Macrophage / Inflammatory_Macrophage_SPP1 / cDC1 / cDC2
              / pDC / Mast_cell
  B_cell   -> B_cell (MS4A1) / Plasma_cell (MZB1/XBP1)
  Mast     -> Mast_cell (single subtype; reported, never gated for >=2)

Outputs (under <out-dir>/validation/):
  stats/l2_subtype.parquet         full-length, index-aligned L2 labels
  stats/l2_composition.csv         per (compartment, l2_subtype) counts + pct
  stats/l2_subtype_gate.csv        per-compartment gate detail (n subtypes, AUROC)
  figures/l2_<compartment>_dotplot.png   marker dotplot per compartment

GATE: PASS if EVERY immune compartment with a real subtype menu (T_cell, NK,
Myeloid, B_cell) yields >=2 distinct L2 subtypes, each with >=200 cells, and a
defining-marker AUROC >= 0.70 (one-vs-rest, computed on the compartment subset).
Mast is single-subtype by biology and is reported but EXEMPT from the >=2 rule:
with one subtype (100% of the compartment) there are no negatives, the one-vs-rest
AUROC is undefined by construction and there is no marker evidence, so it gets NO
verdict: passes is NA (empty in the CSV), n_subtypes_gated 0, min_auroc NaN, note
"single_subtype_auroc_undefined" (a count below the cell floor is still a False).
It is ignored by the overall PASS/FAIL. A multi-required compartment that resolves to <2 subtypes FAILS with note
"resolved_to_one_subtype". See gate_compartment().

READ-ONLY on the atlas. Usage: v1_immune_subtypes.py [--atlas FILE] [--out-dir DIR]

--regate-only [--composition CSV] [--out CSV]: rebuild the gate table from an
existing l2_composition.csv via gate_compartment() -- no atlas read, no
re-subclustering, l2_subtype.parquet untouched. The default --out is
<composition dir>/l2_subtype_gate.regated.csv (never the released
l2_subtype_gate.csv; pass that path explicitly to overwrite). Compartments
skipped as "too_few_cells" leave no composition rows and so cannot be regated.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reuse the pipeline config as the single source of marker truth.
# ---------------------------------------------------------------------------
from scforge import config
from scforge import validation_io as vio

HNSCC_MARKERS = config.HNSCC_MARKERS
IMMUNE_COARSE_TYPES = config.IMMUNE_COARSE_TYPES  # {Mast, Myeloid, T_cell, NK, B_cell}

RANDOM_SEED = getattr(config, "RANDOM_SEED", 42)
LEIDEN_RES = 1.0
KNN_K = 30
MIN_CELLS_PER_SUBTYPE = 200
AUROC_FLOOR = 0.70
NA = "NA"

# ---------------------------------------------------------------------------
# Candidate L2 subtype -> marker gene list, per immune compartment.
# Markers are pulled from config.HNSCC_MARKERS where keyed; inline lists below
# cover signatures the config does not key separately (cycling, CD56bright/dim).
# Each subtype also has a DEFINING marker (the one used for the gate AUROC).
# ---------------------------------------------------------------------------
def _markers(name: str, fallback: list[str]) -> list[str]:
    return list(HNSCC_MARKERS.get(name, fallback))


COMPARTMENT_SUBTYPES: dict[str, dict[str, dict]] = {
    "T_cell": {
        "CD4_T_cell": {"markers": _markers("CD4_T_cell", ["CD4", "IL7R"]), "defining": "IL7R"},
        "CD8_T_cell": {"markers": _markers("CD8_T_cell", ["CD8A", "CD8B"]), "defining": "CD8A"},
        "Treg": {"markers": _markers("Treg", ["FOXP3", "IL2RA", "CTLA4"]), "defining": "FOXP3"},
        "Exhausted_CD8": {"markers": _markers("Exhausted_CD8", ["LAG3", "PDCD1"]), "defining": "PDCD1"},
        "Cycling_T": {"markers": ["MKI67", "TOP2A"], "defining": "MKI67"},
    },
    "NK": {
        "NK_CD56bright": {"markers": ["NCAM1", "XCL1", "SELL", "GZMK"], "defining": "NCAM1"},
        "NK_CD56dim": {"markers": ["FCGR3A", "FGFBP2", "GNLY", "NKG7"], "defining": "FCGR3A"},
    },
    "Myeloid": {
        "Monocyte": {"markers": _markers("Monocyte", ["FCN1", "VCAN", "CD14"]), "defining": "FCN1"},
        "Macrophage": {"markers": _markers("Macrophage", ["MRC1", "CD163", "APOE"]), "defining": "CD163"},
        "Inflammatory_Macrophage_SPP1": {
            "markers": _markers("Inflammatory_Macrophage_SPP1", ["SPP1", "GPNMB", "TREM2"]),
            "defining": "SPP1",
        },
        "cDC1": {"markers": _markers("cDC1", ["CLEC9A", "XCR1"]), "defining": "CLEC9A"},
        "cDC2": {"markers": _markers("cDC2", ["CD1C", "FCER1A"]), "defining": "CD1C"},
        "pDC": {"markers": _markers("pDC", ["LILRA4", "IL3RA"]), "defining": "LILRA4"},
        "Mast_cell": {"markers": _markers("Mast_cell", ["KIT", "TPSAB1", "CPA3"]), "defining": "TPSAB1"},
    },
    "B_cell": {
        "B_cell": {"markers": _markers("B_cell", ["MS4A1", "CD79A", "CD19"]), "defining": "MS4A1"},
        "Plasma_cell": {"markers": _markers("Plasma_cell", ["MZB1", "XBP1", "SDC1"]), "defining": "MZB1"},
    },
    "Mast": {
        "Mast_cell": {"markers": _markers("Mast_cell", ["KIT", "TPSAB1", "CPA3"]), "defining": "TPSAB1"},
    },
}

# Compartments that MUST yield >=2 distinct gated subtypes for PASS. Mast is
# single-subtype by biology -> reported but exempt from the >=2 rule.
GATE_REQUIRE_MULTI = ["T_cell", "NK", "Myeloid", "B_cell"]


def gate_compartment(
    subtype_records: list[dict],
    require_multi: bool,
    min_cells: int = MIN_CELLS_PER_SUBTYPE,
    auroc_floor: float = AUROC_FLOOR,
) -> dict:
    """Pure per-compartment gate decision (no atlas access; unit-testable).

    subtype_records: one dict per resolved subtype with keys l2_subtype, n_cells,
    defining_auroc (NaN when undefined). Returns n_subtypes_gated, min_auroc,
    passes (True / False / None = no verdict), note, gated (gated subtype names).

    Rules:
      * a subtype is gated if n_cells >= min_cells AND defining_auroc >= auroc_floor;
      * no resolved subtype -> fail, note "no_subtypes_resolved";
      * require_multi compartments pass iff >= 2 subtypes are gated; resolving to
        a single subtype fails with note "resolved_to_one_subtype", otherwise the
        note is "multi_required";
      * a single-subtype compartment where the multi rule does not apply (Mast)
        has no negatives, so its AUROC is NaN by construction and there is no
        marker evidence either way: passes is None (NA), n_subtypes_gated 0,
        min_auroc NaN, note "single_subtype_auroc_undefined" (it is reported, not
        gated). The one definite verdict is a count-floor failure: a single
        subtype under min_cells gives passes False;
      * a non-required compartment that resolves to >= 2 subtypes is evaluated
        like the normal path (passes iff >= 1 gated), note
        "multi_resolved_not_required".
    """
    resolved = [r for r in subtype_records if r["n_cells"] > 0]
    nan = float("nan")

    if not resolved:
        return {"n_subtypes_gated": 0, "min_auroc": nan, "passes": False,
                "note": "no_subtypes_resolved", "gated": []}

    if len(resolved) == 1 and not require_multi:
        too_few = resolved[0]["n_cells"] < min_cells
        return {
            "n_subtypes_gated": 0,
            "min_auroc": nan,
            "passes": False if too_few else None,
            "note": "single_subtype_auroc_undefined",
            "gated": [],
        }

    gated = [
        r for r in resolved
        if r["n_cells"] >= min_cells
        and not np.isnan(r["defining_auroc"])
        and r["defining_auroc"] >= auroc_floor
    ]
    min_auroc = min(r["defining_auroc"] for r in gated) if gated else nan
    if require_multi:
        passes = len(gated) >= 2
        note = "resolved_to_one_subtype" if len(resolved) < 2 else "multi_required"
    else:
        passes = len(gated) >= 1
        note = "multi_resolved_not_required"
    return {
        "n_subtypes_gated": len(gated),
        "min_auroc": round(float(min_auroc), 3) if not np.isnan(min_auroc) else nan,
        "passes": bool(passes),
        "note": note,
        "gated": [r["l2_subtype"] for r in gated],
    }


def regate_from_composition(comp_df: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the per-compartment gate table from l2_composition.csv rows."""
    rows = []
    for comp, grp in comp_df.groupby("compartment", sort=False):
        g = gate_compartment(
            grp.to_dict("records"), comp in GATE_REQUIRE_MULTI,
            MIN_CELLS_PER_SUBTYPE, AUROC_FLOOR)
        rows.append({"compartment": comp, "n_cells": int(grp["n_cells"].sum()),
                     "n_subtypes_gated": g["n_subtypes_gated"], "min_auroc": g["min_auroc"],
                     "passes": g["passes"], "note": g["note"]})
    return pd.DataFrame(rows, columns=["compartment", "n_cells", "n_subtypes_gated",
                                       "min_auroc", "passes", "note"])


def _overall_pass(gate_df: pd.DataFrame) -> bool:
    required = gate_df[gate_df["compartment"].isin(GATE_REQUIRE_MULTI)]
    return bool(len(required) == len(GATE_REQUIRE_MULTI) and required["passes"].all())


def regate_only(comp_csv: Path, out_csv: Path) -> int:
    gate_df = regate_from_composition(pd.read_csv(comp_csv))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    gate_df.to_csv(out_csv, index=False)
    print(f"[v1] regate-only: {comp_csv} -> {out_csv}", flush=True)
    print(gate_df.to_string(index=False), flush=True)
    passed = _overall_pass(gate_df)
    print(f"V1_IMMUNE_SUBTYPES: {'PASS' if passed else 'FAIL'}", flush=True)
    return 0 if passed else 1


# ---------------------------------------------------------------------------
# h5py readers (categorical-aware obs; CSR column slices for marker genes).
# ---------------------------------------------------------------------------
def csr_gene_columns(f: h5py.File, gene_cols: np.ndarray, row_mask: np.ndarray) -> np.ndarray:
    """Dense (n_selected_rows, n_genes) block of X[row_mask][:, gene_cols].

    X is a CSR log-norm matrix stored as data/indices/indptr. We walk only the
    selected rows' indptr ranges (never materialise the full 44 GB matrix) and
    scatter the requested gene columns into a small dense block.
    """
    Xg = f["X"]
    indptr = Xg["indptr"]
    data = Xg["data"]
    indices = Xg["indices"]
    sel_rows = np.flatnonzero(row_mask)
    n_sel = sel_rows.shape[0]
    gene_cols = np.asarray(gene_cols, dtype=np.int64)
    # column index -> output position (sparse lookup over the few marker genes)
    col_to_out = {int(c): j for j, c in enumerate(gene_cols)}
    out = np.zeros((n_sel, gene_cols.shape[0]), dtype=np.float32)
    # Read indptr once for the selected rows (random access on a 1-D dataset).
    ptr = indptr[:]
    CHUNK = 20000
    for start in range(0, n_sel, CHUNK):
        chunk_rows = sel_rows[start : start + CHUNK]
        for local_i, r in enumerate(chunk_rows):
            a, b = int(ptr[r]), int(ptr[r + 1])
            if b <= a:
                continue
            cols = indices[a:b]
            vals = data[a:b]
            for c, v in zip(cols, vals):
                j = col_to_out.get(int(c))
                if j is not None:
                    out[start + local_i, j] = v
    return out


# ---------------------------------------------------------------------------
# Subclustering: FAISS kNN graph -> leidenalg.
# ---------------------------------------------------------------------------
def faiss_leiden(emb: np.ndarray, k: int, resolution: float, seed: int) -> np.ndarray:
    import faiss
    import leidenalg as la
    import igraph as ig

    emb = np.ascontiguousarray(emb.astype(np.float32))
    n = emb.shape[0]
    k = min(k, n - 1) if n > 1 else 1
    index = faiss.IndexFlatL2(emb.shape[1])
    index.add(emb)
    _dist, nbr = index.search(emb, k + 1)  # +1: self is the first neighbour
    # build undirected edge list (drop self-edges, dedupe via min/max)
    src = np.repeat(np.arange(n), k)
    dst = nbr[:, 1:].reshape(-1)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    lo = np.minimum(src, dst)
    hi = np.maximum(src, dst)
    edges = np.unique(np.stack([lo, hi], axis=1), axis=0)
    g = ig.Graph(n=n, edges=edges.tolist(), directed=False)
    part = la.find_partition(
        g, la.RBConfigurationVertexPartition, resolution_parameter=resolution, seed=seed
    )
    return np.array(part.membership, dtype=np.int64)


def fast_auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """One-vs-rest AUROC via the rank-sum (Mann-Whitney) identity. No sklearn dep."""
    positive = positive.astype(bool)
    n_pos = int(positive.sum())
    n_neg = int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(score.shape[0], dtype=np.float64)
    ranks[order] = np.arange(1, score.shape[0] + 1)
    # average ranks for ties
    s_sorted = score[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            avg = (ranks[order[i]] + ranks[order[j]]) / 2.0
            ranks[order[i : j + 1]] = avg
        i = j + 1
    sum_pos = ranks[positive].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    vio.add_io_args(ap)
    ap.add_argument("--regate-only", action="store_true",
                    help="rebuild the gate CSV from l2_composition.csv; no atlas read")
    ap.add_argument("--composition", type=Path, default=None,
                    help="l2_composition.csv (default <out-dir>/validation/stats/l2_composition.csv)")
    ap.add_argument("--out", type=Path, default=None,
                    help="regate output (default <composition dir>/l2_subtype_gate.regated.csv)")
    args = ap.parse_args(argv)
    try:
        if args.regate_only:
            comp_csv = args.composition or vio.out_dir(args.out_dir) / "validation" / "stats" / "l2_composition.csv"
            out_csv = args.out or comp_csv.parent / "l2_subtype_gate.regated.csv"
            return regate_only(comp_csv, out_csv)
        h5 = vio.atlas_path(args.atlas)
        stats, figs = vio.validation_dirs(vio.out_dir(args.out_dir))
    except vio.MissingInput as e:
        sys.exit(f"error: {e}")

    print(f"[v1] atlas = {h5}", flush=True)
    with h5py.File(h5, "r") as f:
        n_obs = int(f["X"].attrs["shape"][0])
        coarse = vio.read_obs_col(f, "consensus_coarse")
        var_names = vio.var_index(f)
        gene_to_col = {g: i for i, g in enumerate(var_names)}
        scvi = np.asarray(f["obsm"]["X_scVI"], dtype=np.float32)
    print(f"[v1] {n_obs:,} cells; X_scVI {scvi.shape}", flush=True)

    # full-length output, index-aligned to atlas obs order; default NA everywhere
    l2_subtype = np.full(n_obs, NA, dtype=object)
    l2_compartment = np.full(n_obs, NA, dtype=object)

    comp_records = []  # composition rows
    gate_records = []  # per-compartment gate detail

    for comp in [c for c in COMPARTMENT_SUBTYPES if c in IMMUNE_COARSE_TYPES]:
        sub_menu = COMPARTMENT_SUBTYPES[comp]
        row_mask = coarse == comp
        n_comp = int(row_mask.sum())
        print(f"\n[v1] === {comp}: {n_comp:,} cells ===", flush=True)
        if n_comp < MIN_CELLS_PER_SUBTYPE:
            print(f"[v1]   too few cells ({n_comp}); leaving NA", flush=True)
            gate_records.append(
                {"compartment": comp, "n_cells": n_comp, "n_subtypes_gated": 0,
                 "min_auroc": float("nan"), "passes": False, "note": "too_few_cells"}
            )
            continue
        l2_compartment[row_mask] = comp

        # --- subcluster on X_scVI of this compartment ---
        emb = scvi[row_mask]
        labels = faiss_leiden(emb, KNN_K, LEIDEN_RES, RANDOM_SEED)
        n_clusters = len(np.unique(labels))
        print(f"[v1]   Leiden res {LEIDEN_RES} -> {n_clusters} subclusters", flush=True)

        # --- marker score block: read all marker genes used by this compartment ---
        all_genes = sorted({g for st in sub_menu.values() for g in st["markers"]})
        present = [g for g in all_genes if g in gene_to_col]
        missing = [g for g in all_genes if g not in gene_to_col]
        if missing:
            print(f"[v1]   markers absent from var (skipped): {missing}", flush=True)
        gcols = np.array([gene_to_col[g] for g in present], dtype=np.int64)
        with h5py.File(h5, "r") as f:
            block = csr_gene_columns(f, gcols, row_mask)  # (n_comp, n_present_genes)
        gpos = {g: j for j, g in enumerate(present)}

        # per-cell mean-marker score for each candidate subtype
        subtype_names = list(sub_menu.keys())
        score_mat = np.zeros((n_comp, len(subtype_names)), dtype=np.float32)
        for si, st in enumerate(subtype_names):
            mk = [g for g in sub_menu[st]["markers"] if g in gpos]
            if mk:
                cols = [gpos[g] for g in mk]
                score_mat[:, si] = block[:, cols].mean(axis=1)

        # --- assign each SUBCLUSTER to the argmax-mean-score subtype ---
        cluster_to_subtype: dict[int, str] = {}
        for cl in np.unique(labels):
            cmask = labels == cl
            mean_scores = score_mat[cmask].mean(axis=0)
            cluster_to_subtype[int(cl)] = subtype_names[int(np.argmax(mean_scores))]
        cell_subtype = np.array([cluster_to_subtype[int(c)] for c in labels], dtype=object)

        # write back into the full-length, index-aligned arrays
        idx = np.flatnonzero(row_mask)
        l2_subtype[idx] = cell_subtype

        # --- composition + gate (decision in gate_compartment) ---
        sub_records = []
        for st in subtype_names:
            st_mask = cell_subtype == st
            n_st = int(st_mask.sum())
            if n_st == 0:
                continue
            defining = sub_menu[st]["defining"]
            auroc = float("nan")
            if defining in gpos:
                dscore = block[:, gpos[defining]]
                auroc = fast_auroc(dscore, st_mask)
            # NOTE: the gate deliberately tests the 3-dp ROUNDED AUROC stored here
            # (the same value written to l2_composition.csv), so a full run and
            # --regate-only from that CSV always reach the same verdict.
            rec = {"compartment": comp, "l2_subtype": st, "n_cells": n_st,
                   "pct_of_compartment": round(100.0 * n_st / n_comp, 2),
                   "defining_marker": defining, "defining_auroc": round(auroc, 3)}
            comp_records.append(rec)
            sub_records.append(rec)

        require_multi = comp in GATE_REQUIRE_MULTI
        g = gate_compartment(sub_records, require_multi, MIN_CELLS_PER_SUBTYPE, AUROC_FLOOR)
        gated_ok, n_gated, min_auroc, comp_pass = (
            g["gated"], g["n_subtypes_gated"], g["min_auroc"], g["passes"])
        gate_records.append(
            {"compartment": comp, "n_cells": n_comp, "n_subtypes_gated": n_gated,
             "min_auroc": min_auroc, "passes": comp_pass, "note": g["note"]}
        )
        print(f"[v1]   gated subtypes ({n_gated}): {gated_ok} | "
              f"min AUROC={min_auroc:.3f} | passes={comp_pass} | note={g['note']}", flush=True)

        # --- per-compartment marker dotplot ---
        try:
            _dotplot(figs / f"l2_{comp}_dotplot.png", comp, cell_subtype, block, gpos, sub_menu)
        except Exception as e:  # plotting must never gate the numeric result
            print(f"[v1]   dotplot skipped for {comp}: {e}", flush=True)

    # ---------------- write outputs (full-length, index-aligned) ----------------
    pd.DataFrame(
        {"l2_subtype": l2_subtype.astype(str), "l2_compartment": l2_compartment.astype(str)}
    ).to_parquet(stats / "l2_subtype.parquet")
    pd.DataFrame(comp_records).to_csv(stats / "l2_composition.csv", index=False)
    gate_df = pd.DataFrame(gate_records)
    gate_df.to_csv(stats / "l2_subtype_gate.csv", index=False)

    print("\n[v1] composition:", flush=True)
    print(pd.DataFrame(comp_records).to_string(index=False), flush=True)
    print("\n[v1] gate:", flush=True)
    print(gate_df.to_string(index=False), flush=True)

    # GATE: every multi-required immune compartment must pass.
    passed = _overall_pass(gate_df)
    n_na = int((l2_subtype == NA).sum())
    print(f"\n[v1] L2 labels assigned to {n_obs - n_na:,}/{n_obs:,} cells "
          f"({n_na:,} NA = non-immune/Unresolved/too-few)", flush=True)
    print(f"V1_IMMUNE_SUBTYPES: {'PASS' if passed else 'FAIL'}", flush=True)
    print("V1_IMMUNE_SUBTYPES_DONE", flush=True)
    return 0 if passed else 1


def _dotplot(out_png, comp, cell_subtype, block, gpos, sub_menu):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subtypes = list(sub_menu.keys())
    genes = sorted({g for st in sub_menu.values() for g in st["markers"] if g in gpos})
    if not genes:
        return
    mean_expr = np.zeros((len(subtypes), len(genes)))
    frac_expr = np.zeros((len(subtypes), len(genes)))
    for si, st in enumerate(subtypes):
        m = cell_subtype == st
        if m.sum() == 0:
            continue
        sub = block[m][:, [gpos[g] for g in genes]]
        mean_expr[si] = sub.mean(axis=0)
        frac_expr[si] = (sub > 0).mean(axis=0)
    # normalise mean expr per gene to [0,1] for colour
    col_max = mean_expr.max(axis=0)
    col_max[col_max == 0] = 1.0
    norm = mean_expr / col_max

    fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(genes)), max(3, 0.5 * len(subtypes))))
    for si in range(len(subtypes)):
        for gi in range(len(genes)):
            ax.scatter(gi, si, s=20 + 220 * frac_expr[si, gi],
                       c=[plt.cm.viridis(norm[si, gi])], edgecolors="0.4", linewidths=0.3)
    ax.set_xticks(range(len(genes)))
    ax.set_xticklabels(genes, rotation=90, fontsize=7)
    ax.set_yticks(range(len(subtypes)))
    ax.set_yticklabels(subtypes, fontsize=8)
    ax.set_title(f"L2 marker dotplot — {comp}", fontsize=9)
    ax.set_xlim(-0.5, len(genes) - 0.5)
    ax.set_ylim(-0.5, len(subtypes) - 0.5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[v1]   wrote {out_png}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
