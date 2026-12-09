#!/usr/bin/env python
"""
Build a harmonized, labelled HNSCC scRNA-seq REFERENCE for cell-type annotation.

Output: <base>/hnscc_harmonized_reference.h5ad (see docs/celltypist_model.md for the raw inputs)
  - usable to (a) train a custom CellTypist model and (b) serve as a popV reference.
  - spans HPV+ AND HPV-, multiple anatomical sites, all major compartments
    (malignant/epithelial, T, B, NK, myeloid, mast, fibroblast/CAF, endothelial, pericyte).

Datasets:
  - GSE103322 (Puram 2017, oral cavity): per-cell AUTHOR labels embedded in the matrix
    header. label_source = "author".
  - GSE164690 (Kürten 2021, BACKBONE; 6 HPV+ oropharynx, 12 HPV- oral/larynx): NO per-cell
    author labels are deposited in GEO. Cells are labelled by the authors' OWN published
    marker scheme (Supp Fig 1) as a conservative, hard-gated canonical-marker classifier
    with a CD45 FACS-sort guardrail and an explicit Unknown escape. label_source =
    "marker_derived_published_scheme".
  - GSE139324 (Cillo 2020): immune-only, no per-cell author labels -> not used.

Harmonization: every original label is mapped onto the codebase coarse ontology
(scforge/config.py: values of COARSE_CELL_TYPES). Anything that cannot be
confidently mapped is UNMAPPED and excluded (logged). An auditable mapping TSV is written.

This is a data-preparation script (not a pipeline stage). Heavy: run via sbatch/salloc.
"""
from __future__ import annotations

import argparse
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sp
from anndata import AnnData

# ---------------------------------------------------------------------------
# Coarse ontology (mirror of scforge/config.py COARSE_CELL_TYPES values).
# Kept local so this script has no import-path dependency on the pipeline pkg,
# but the class space is IDENTICAL by construction (asserted in tests).
# ---------------------------------------------------------------------------
COARSE_CLASSES = {
    "Epithelial", "T_cell", "NK", "B_cell", "Myeloid", "Mast",
    "Fibroblast", "Endothelial", "Pericyte",
}
COARSE_UNKNOWN = "Unknown"
IMMUNE_COARSE = {"T_cell", "NK", "B_cell", "Myeloid", "Mast"}
NONIMMUNE_COARSE = {"Epithelial", "Fibroblast", "Endothelial", "Pericyte"}

# ---------------------------------------------------------------------------
# GSE103322 (Puram) author-label vocabulary -> (harmonized_fine, harmonized_coarse, note)
# Malignant cells are flagged by the "classified as cancer cell" row; non-cancer cells
# carry the "non-cancer cell type" string. "0" appears for cancer cells in the non-cancer
# row and is handled by the cancer flag, not mapped here.
# ---------------------------------------------------------------------------
PURAM_MAP: dict[str, tuple[str, str, str]] = {
    "__CANCER__":   ("Malignant",     "Epithelial",   "classified as cancer cell == 1"),
    "Fibroblast":   ("Fibroblast",    "Fibroblast",   "author non-cancer cell type"),
    "-Fibroblast":  ("Fibroblast",    "Fibroblast",   "author typo of Fibroblast"),
    "T cell":       ("T_cell",        "T_cell",       "author non-cancer cell type"),
    "B cell":       ("B_cell",        "B_cell",       "author non-cancer cell type"),
    "Endothelial":  ("Endothelial",   "Endothelial",  "author non-cancer cell type"),
    "Mast":         ("Mast_cell",     "Mast",         "author non-cancer cell type"),
    "Macrophage":   ("Macrophage",    "Myeloid",      "author non-cancer cell type"),
    "Dendritic":    ("Dendritic_cell","Myeloid",      "author non-cancer cell type"),
    # myocyte: skeletal/smooth muscle, NOT in the reference coarse schema -> UNMAPPED.
    "myocyte":      ("UNMAPPED",      "UNMAPPED",     "muscle, no coarse class -> dropped"),
}

# ---------------------------------------------------------------------------
# GSE164690 (Kürten) — the authors' published cluster->type legend (Supp Fig 1), expressed
# as the canonical marker panel per coarse class. These are textbook HNSCC TME markers and
# match the genes the authors used for cluster assignment. The classifier scores each cell
# on these panels, assigns argmax IF it clears an absolute + margin gate, AND obeys the CD45
# sort guardrail; otherwise -> Unknown. fine label == coarse label here (no subtyping claimed).
# ---------------------------------------------------------------------------
KURTEN_MARKER_PANELS: dict[str, list[str]] = {
    "T_cell":      ["CD3D", "CD3E", "CD3G", "TRAC", "TRBC2", "CD2", "CD8A", "CD4", "IL7R"],
    "NK":          ["NKG7", "GNLY", "KLRD1", "KLRF1", "NCAM1", "FGFBP2", "GZMB"],
    "B_cell":      ["CD79A", "CD79B", "MS4A1", "CD19", "IGHM", "IGHG1", "MZB1", "JCHAIN"],
    "Myeloid":     ["LYZ", "CD68", "CD14", "FCGR3A", "C1QA", "C1QB", "CD163", "ITGAX",
                    "CLEC9A", "CD1C", "LILRA4"],
    "Mast":        ["TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2", "GATA2"],
    "Epithelial":  ["EPCAM", "KRT5", "KRT14", "KRT17", "KRT6A", "SFN", "KRT8", "KRT18",
                    "TP63", "CDH1"],
    "Fibroblast":  ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "PDGFRA", "PDGFRB",
                    "FAP", "ACTA2", "TAGLN"],
    "Endothelial": ["PECAM1", "VWF", "CLDN5", "CDH5", "PLVAP", "ENG", "FLT1"],
    "Pericyte":    ["RGS5", "ACTA2", "PDGFRB", "NOTCH3", "CSPG4", "MCAM"],
}
# NOTE: ACTA2/TAGLN/PDGFRB overlap Fibroblast & Pericyte; RGS5/NOTCH3/MCAM disambiguate
# pericytes. The margin gate below prevents forcing one over the other when ambiguous.

# Patient -> (hpv_status, site) for GSE164690 (Supplementary Table 1; HPV+ = HN12,13,14,16,17,18).
KURTEN_PATIENTS: dict[str, tuple[str, str]] = {
    "HN01": ("negative", "oral cavity"), "HN02": ("negative", "oral cavity"),
    "HN03": ("negative", "oral cavity"), "HN04": ("negative", "oral cavity"),
    "HN05": ("negative", "oral cavity"), "HN06": ("negative", "oral cavity"),
    "HN07": ("negative", "larynx"),      "HN08": ("negative", "oral cavity"),
    "HN09": ("negative", "oral cavity"), "HN10": ("negative", "oral cavity"),
    "HN11": ("negative", "oral cavity"), "HN12": ("positive", "oropharynx"),
    "HN13": ("positive", "oropharynx"),  "HN14": ("positive", "oropharynx"),
    "HN15": ("negative", "oral cavity"), "HN16": ("positive", "oropharynx"),
    "HN17": ("positive", "oropharynx"),  "HN18": ("positive", "oropharynx"),
}

# Marker-classifier gates for GSE164690.
MARKER_SCORE_MIN = 0.15      # absolute argmax z-ish score floor
MARKER_MARGIN_MIN = 0.10     # top1 - top2 score must exceed this


# ===========================================================================
# Pure helpers (unit-tested in tests/test_build_hnscc_reference.py)
# ===========================================================================
def _puram_patient(cell_name: str) -> str:
    """Extract Puram patient id (leading HN##/HNSCC##) from a cell barcode name.

    Names are inconsistent ('HN28_P15_..', 'HNSCC20_..', 'HNSCC_17_P9_..',
    'HNSCC_combo1_..'); we take the leading HN/HNSCC + digits, else 'unknown'.
    """
    m = re.match(r"^(HNSCC|HN)_?(\d+)", cell_name)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    if cell_name.lower().startswith("hnscc_combo"):
        return "HNSCC_combo_control"
    return "unknown"


def harmonize_puram_label(is_cancer: bool, noncancer_type: str) -> tuple[str, str]:
    """Return (harmonized_fine, harmonized_coarse) for a Puram cell. UNMAPPED if no map."""
    if is_cancer:
        fine, coarse, _ = PURAM_MAP["__CANCER__"]
        return fine, coarse
    key = (noncancer_type or "").strip()
    if key in PURAM_MAP:
        fine, coarse, _ = PURAM_MAP[key]
        return fine, coarse
    return "UNMAPPED", "UNMAPPED"


def classify_by_markers(
    scores: dict[str, float], compartment: str | None
) -> tuple[str, str]:
    """
    Assign a coarse label from per-class marker scores with absolute + margin gates and a
    CD45-sort guardrail. compartment in {"immune","nonimmune",None}.
    Returns (fine, coarse); coarse == Unknown if gated out or guardrail-violated.
    """
    if not scores:
        return COARSE_UNKNOWN, COARSE_UNKNOWN
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_cls, top_val = ordered[0]
    second_val = ordered[1][1] if len(ordered) > 1 else -np.inf
    if top_val < MARKER_SCORE_MIN or (top_val - second_val) < MARKER_MARGIN_MIN:
        return COARSE_UNKNOWN, COARSE_UNKNOWN
    # CD45 sort guardrail
    if compartment == "immune" and top_cls not in IMMUNE_COARSE:
        return COARSE_UNKNOWN, COARSE_UNKNOWN
    if compartment == "nonimmune" and top_cls not in NONIMMUNE_COARSE:
        return COARSE_UNKNOWN, COARSE_UNKNOWN
    return top_cls, top_cls


def parse_kurten_filename(stem: str) -> tuple[str, str, str] | None:
    """
    From 'GSM5017023_HN01_CD45n' -> (patient, tissue, compartment).
    tissue in {PBL, Tumor}; compartment in {immune, nonimmune}.
    """
    m = re.match(r"GSM\d+_(HN\d+)_(PBL|CD45p|CD45n)$", stem)
    if not m:
        return None
    patient, tag = m.group(1), m.group(2)
    if tag == "PBL":
        return patient, "PBL", "immune"        # PBL = sorted peripheral leukocytes
    if tag == "CD45p":
        return patient, "Tumor", "immune"
    return patient, "Tumor", "nonimmune"        # CD45n


# ===========================================================================
# Loaders
# ===========================================================================
def load_puram(path: Path) -> tuple[AnnData, pd.DataFrame]:
    """Load GSE103322 matrix + author labels into AnnData (cells x genes)."""
    print(f"[puram] reading {path} ...", flush=True)
    with gzip.open(path, "rt") as f:
        header = f.readline().rstrip("\n").split("\t")
        cells = header[1:]
        meta_rows: dict[str, list[str]] = {}
        gene_names: list[str] = []
        data_rows: list[np.ndarray] = []
        for line in f:
            parts = line.rstrip("\n").split("\t")
            label = parts[0]
            vals = parts[1:]
            # first 5 rows are metadata (non-numeric label, text/binary values)
            if label in (
                "processed by Maxima enzyme", "Lymph node",
                "classified  as cancer cell", "classified as non-cancer cells",
                "non-cancer cell type",
            ):
                meta_rows[label.strip()] = vals
                continue
            gene = label.strip().strip("'")
            gene_names.append(gene)
            data_rows.append(np.asarray(vals, dtype=np.float32))
    X = np.vstack(data_rows).T  # cells x genes
    var = pd.DataFrame(index=pd.Index(gene_names, name=None))
    var = var[~var.index.duplicated(keep="first")]
    # rebuild X to match deduped genes
    if len(gene_names) != var.shape[0]:
        keep = pd.Index(gene_names).duplicated(keep="first") == False  # noqa: E712
        X = X[:, keep]
        gene_names = list(pd.Index(gene_names)[keep])
    obs = pd.DataFrame(index=pd.Index(cells, name=None))
    is_cancer = np.asarray(meta_rows["classified  as cancer cell"], dtype=int) == 1
    noncancer = meta_rows["non-cancer cell type"]
    lymph = np.asarray(meta_rows["Lymph node"], dtype=int) == 1
    orig_label = np.where(is_cancer, "malignant", np.array(noncancer, dtype=object))
    fine, coarse = [], []
    for c, nc in zip(is_cancer, noncancer):
        hf, hc = harmonize_puram_label(bool(c), nc)
        fine.append(hf)
        coarse.append(hc)
    obs["study"] = "GSE103322"
    obs["label_source"] = "author"
    obs["hpv_status"] = "negative"           # Puram oral cavity cohort is HPV-
    obs["site"] = np.where(lymph, "lymph node", "oral cavity")
    obs["patient"] = [_puram_patient(c) for c in cells]
    obs["compartment_sort"] = "unsorted"
    obs["orig_label"] = orig_label
    obs["harmonized_fine"] = fine
    obs["harmonized_coarse"] = coarse
    ad = AnnData(X=sp.csr_matrix(X), obs=obs, var=var.loc[gene_names])
    ad.var_names = pd.Index(gene_names)
    print(f"[puram] {ad.n_obs} cells x {ad.n_vars} genes", flush=True)
    return ad, _label_audit("GSE103322", obs)


def _read_maybe_double_gz(path: str) -> bytes:
    """Read a (possibly double-)gzipped file, decompressing until not gzip.

    A handful of GSE164690 files (HN10_PBL barcodes/features) are gzipped twice.
    """
    import io as _io
    raw = Path(path).read_bytes()
    for _ in range(4):
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        else:
            break
    return raw


def _read_10x_triplet(prefix: Path) -> AnnData:
    import io as _io
    bc = pd.read_csv(_io.BytesIO(_read_maybe_double_gz(f"{prefix}_barcodes.tsv.gz")),
                     header=None)[0].values
    feat = pd.read_csv(_io.BytesIO(_read_maybe_double_gz(f"{prefix}_features.tsv.gz")),
                       header=None, sep="\t")
    symbols = feat[1].astype(str).values
    mat = scipy.io.mmread(_io.BytesIO(_read_maybe_double_gz(f"{prefix}_matrix.mtx.gz"))).tocsr()
    ad = AnnData(X=mat.T.tocsr())  # cells x genes
    ad.obs_names = pd.Index(bc)
    ad.var_names = pd.Index(symbols)
    ad.var_names_make_unique()
    return ad


def _marker_scores(ad: AnnData, panels: dict[str, list[str]]) -> dict[str, np.ndarray]:
    """Per-class mean of standardized log1p-CP10k expression of panel genes (sc.tl.score_genes)."""
    work = ad.copy()
    sc.pp.normalize_total(work, target_sum=1e4)
    sc.pp.log1p(work)
    out: dict[str, np.ndarray] = {}
    for cls, genes in panels.items():
        present = [g for g in genes if g in work.var_names]
        if not present:
            out[cls] = np.zeros(work.n_obs, dtype=np.float32)
            continue
        sc.tl.score_genes(work, present, score_name=f"_s_{cls}", ctrl_size=50)
        out[cls] = work.obs[f"_s_{cls}"].to_numpy(dtype=np.float32)
    return out


def load_kurten(extract_dir: Path) -> tuple[AnnData, pd.DataFrame]:
    """Load all GSE164690 samples, label by gated marker classifier + CD45 guardrail."""
    prefixes = sorted({
        str(p)[: -len("_matrix.mtx.gz")]
        for p in extract_dir.glob("*_matrix.mtx.gz")
    })
    parts: list[AnnData] = []
    for pref in prefixes:
        stem = Path(pref).name
        parsed = parse_kurten_filename(stem)
        if parsed is None:
            print(f"[kurten] WARN unparsed sample {stem} -> skip", flush=True)
            continue
        patient, tissue, compartment = parsed
        hpv, site = KURTEN_PATIENTS[patient]
        ad = _read_10x_triplet(Path(pref))
        scores = _marker_scores(ad, KURTEN_MARKER_PANELS)
        score_mat = {cls: scores[cls] for cls in KURTEN_MARKER_PANELS}
        fine, coarse = [], []
        for i in range(ad.n_obs):
            s = {cls: float(score_mat[cls][i]) for cls in score_mat}
            hf, hc = classify_by_markers(s, compartment)
            fine.append(hf)
            coarse.append(hc)
        ad.obs["study"] = "GSE164690"
        ad.obs["label_source"] = "marker_derived_published_scheme"
        ad.obs["hpv_status"] = hpv
        ad.obs["site"] = site
        ad.obs["patient"] = patient
        ad.obs["compartment_sort"] = {"immune": "CD45+/PBL", "nonimmune": "CD45-"}[compartment]
        ad.obs["tissue"] = tissue
        ad.obs["orig_label"] = "unlabelled_in_GEO"
        ad.obs["harmonized_fine"] = fine
        ad.obs["harmonized_coarse"] = coarse
        ad.obs_names = [f"{stem}_{bc}" for bc in ad.obs_names]
        parts.append(ad)
        print(f"[kurten] {stem}: {ad.n_obs} cells "
              f"({(np.array(coarse) != COARSE_UNKNOWN).sum()} labelled)", flush=True)
    combined = sc.concat(parts, join="outer", fill_value=0)
    combined.var_names_make_unique()
    print(f"[kurten] combined {combined.n_obs} cells x {combined.n_vars} genes", flush=True)
    return combined, _label_audit("GSE164690", combined.obs)


def _label_audit(study: str, obs: pd.DataFrame) -> pd.DataFrame:
    """Build the per-(orig_label) rows for the harmonization map TSV."""
    rows = []
    g = obs.groupby(["orig_label", "harmonized_fine", "harmonized_coarse"], dropna=False)
    for (orig, hf, hc), sub in g:
        rows.append({
            "study": study, "original_label": orig,
            "harmonized_fine": hf, "harmonized_coarse": hc,
            "n_cells": len(sub),
            "note": ("UNMAPPED -> dropped" if hf == "UNMAPPED"
                     else "Unknown (gated/guardrail) -> dropped" if hc == COARSE_UNKNOWN
                     else "kept"),
        })
    return pd.DataFrame(rows)


# ===========================================================================
# Main
# ===========================================================================
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="directory with raw/GSE103322/GSE103322_HNSCC_all_data.txt.gz and raw/GSE164690/extracted/ (docs/celltypist_model.md); the outputs are written here")
    args = ap.parse_args()
    base = Path(args.base)
    raw = base / "raw"

    puram, puram_audit = load_puram(raw / "GSE103322" / "GSE103322_HNSCC_all_data.txt.gz")
    kurten, kurten_audit = load_kurten(raw / "GSE164690" / "extracted")

    audit = pd.concat([puram_audit, kurten_audit], ignore_index=True)
    audit = audit.sort_values(["study", "harmonized_coarse", "original_label"])
    audit.to_csv(base / "label_harmonization_map.tsv", sep="\t", index=False)
    print(f"[map] wrote {base / 'label_harmonization_map.tsv'}", flush=True)

    # Drop UNMAPPED / Unknown (log counts)
    drop_log = {}
    keepers = []
    for name, ad in [("GSE103322", puram), ("GSE164690", kurten)]:
        n0 = ad.n_obs
        bad = ad.obs["harmonized_coarse"].isin(["UNMAPPED", COARSE_UNKNOWN])
        drop_log[name] = {"total": int(n0), "dropped": int(bad.sum()),
                          "kept": int((~bad).sum())}
        keepers.append(ad[~bad].copy())
        print(f"[drop] {name}: total={n0} dropped={int(bad.sum())} kept={int((~bad).sum())}",
              flush=True)

    ref = sc.concat(keepers, join="outer", fill_value=0, label="batch_study",
                    keys=["GSE103322", "GSE164690"])
    ref.var_names_make_unique()
    # keep raw counts/expression in a layer; X stays raw-ish (no integration / batch-correct)
    ref.layers["counts"] = ref.X.copy()
    ref.obs["harmonized_coarse"] = ref.obs["harmonized_coarse"].astype("category")
    ref.obs["harmonized_fine"] = ref.obs["harmonized_fine"].astype("category")

    out_h5ad = base / "hnscc_harmonized_reference.h5ad"
    ref.write_h5ad(out_h5ad)
    print(f"[write] {out_h5ad}: {ref.n_obs} cells x {ref.n_vars} genes", flush=True)

    _write_summary(base, ref, audit, drop_log)
    _validate(ref)
    return 0


def _md_table(obj) -> str:
    """A pandas object as a Markdown table (``DataFrame.to_markdown`` needs the optional ``tabulate`` package)."""
    df = obj.to_frame() if isinstance(obj, pd.Series) else obj
    df = df.reset_index()
    cols = [str(c) if not isinstance(c, tuple) else " ".join(map(str, c)) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def _write_summary(base: Path, ref: AnnData, audit: pd.DataFrame, drop_log: dict) -> None:
    obs = ref.obs
    comp = (obs.groupby(["study", "hpv_status", "harmonized_coarse"], observed=True)
            .size().reset_index(name="n_cells"))
    pivot = pd.pivot_table(obs, index=["study", "hpv_status"], columns="harmonized_coarse",
                           values="orig_label", aggfunc="count", fill_value=0, observed=True)
    lines = []
    lines.append("# HNSCC harmonized reference — composition summary\n")
    lines.append(f"- Total cells: **{ref.n_obs}**  |  Genes: **{ref.n_vars}**")
    lines.append(f"- Studies: {sorted(obs['study'].unique())}")
    lines.append(f"- HPV: {sorted(obs['hpv_status'].unique())}  |  "
                 f"Sites: {sorted(obs['site'].unique())}")
    lines.append(f"- Coarse classes: {sorted(obs['harmonized_coarse'].unique())}\n")
    lines.append("## UNMAPPED / Unknown dropped per study")
    for k, v in drop_log.items():
        lines.append(f"- {k}: total {v['total']}, dropped {v['dropped']}, kept {v['kept']}")
    lines.append("\n## Composition: study × HPV × coarse class\n")
    lines.append(_md_table(pivot))
    lines.append("\n## Coarse class totals\n")
    lines.append(_md_table(obs["harmonized_coarse"].value_counts()))
    lines.append("\n## label_source provenance\n")
    lines.append(_md_table(obs["label_source"].value_counts()))
    (base / "reference_summary.md").write_text("\n".join(lines) + "\n")
    comp.to_csv(base / "composition_study_hpv_coarse.tsv", sep="\t", index=False)
    print(f"[summary] wrote {base/'reference_summary.md'}", flush=True)


def _validate(ref: AnnData) -> None:
    obs = ref.obs
    hpv = set(obs["hpv_status"].unique())
    coarse = set(obs["harmonized_coarse"].unique())
    print("\n=== VALIDATION ===", flush=True)
    assert "positive" in hpv and "negative" in hpv, f"HPV breadth failed: {hpv}"
    assert "Epithelial" in coarse, "no malignant/epithelial compartment"
    immune_present = coarse & IMMUNE_COARSE
    assert len(immune_present) >= 2, f"need >=2 immune classes, got {immune_present}"
    assert "Fibroblast" in coarse or "Endothelial" in coarse, "no stromal compartment"
    frac = obs["harmonized_coarse"].value_counts(normalize=True)
    assert frac.iloc[0] < 0.90, f"one compartment dominates ({frac.iloc[0]:.2f})"
    print(f"HPV: {sorted(hpv)} | sites: {sorted(obs['site'].unique())}", flush=True)
    print(f"coarse classes ({len(coarse)}): {sorted(coarse)}", flush=True)
    print(f"largest compartment fraction: {frac.iloc[0]:.3f}", flush=True)
    print("VALIDATION PASSED", flush=True)


if __name__ == "__main__":
    sys.exit(main())
