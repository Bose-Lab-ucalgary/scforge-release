#!/usr/bin/env python3
"""Build a per-column data dictionary for the FINAL ATLAS object (obs/var/obsm/…).

Reads the atlas ``.h5ad`` with **h5py only** — never anndata.read_h5ad — so the
44 GB ``X``/``layers`` blocks are never touched. AnnData stores ``obs`` as an HDF5
group of per-column datasets; a categorical column is a subgroup of
``categories`` (strings) + ``codes`` (ints, ``-1`` == missing). That layout lets a
full 124-column census run in ~1 min and <2 GB RAM.

Emits two artefacts:

  <outdir>/atlas_metadata_dictionary.tsv    flat, one row per obs column
  <outdir>/atlas_metadata_dictionary.json   the same census with the var / obsm / layers summary

Every statistic is COMPUTED from the object. The only hand-authored content is
``DESCRIPTIONS`` / ``GROUPS`` below: prose that cannot be derived. Column properties
(constant, all missing, explicit Unknown level, ...) are derived from the data on every
build (see ``derive_properties``).

Usage:
    python release/build_metadata_dictionary.py --atlas final_atlas.h5ad --outdir DIR
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

from scforge.utils import hdf5_str

# Categories kept per column in the JSON: the full list for small columns and
# "top N + tail summary" for the big ones (leiden, over_clustering).
TOP_N = 15

# --------------------------------------------------------------------------
# Hand-authored context: what a column MEANS and which pipeline stage made it.
# Stats are never hard-coded here.
# --------------------------------------------------------------------------

GROUPS: dict[str, tuple[str, str]] = {}


def _g(group: str, stage: str, cols: dict[str, str]) -> None:
    """Register a block of columns with a shared group + producing stage."""
    for col, desc in cols.items():
        GROUPS[col] = (group, stage)
        DESCRIPTIONS[col] = desc


DESCRIPTIONS: dict[str, str] = {}

_g("Sample & study", "sample metadata", {
    "sample_id": "Sample accession: the SRA experiment (SRX) or GSA-Human experiment (HRX) of the library. Key of every per-sample table.",
    "biosample": "BioSample accession (SAMN or SAMC) of the sample.",
    "patient_id": "Patient label used by the source study.",
    "donor_id": "Donor identifier: <study accession>-<patient_id> without spaces and without a trailing ' Pri' or ' Met', or "
                "<study accession>-<sample_id> when patient_id is empty.",
    "study_accession": "Accession of the source study: SRA study (SRP) or GSA-Human project (HRA).",
    "geo_series": "GEO series accession (GSE) of the study, where one exists.",
    "organism": "Source organism.",
    "library_strategy": "SRA library strategy.",
    "library_type": "Library modality: gene expression (GEX), V(D)J / TCR or antibody-derived tag.",
    "curated": "Y when the sample is a row of the clinical metadata sheet.",
    "release_date_canonical": "Public release date of the source submission (YYYY-MM-DD).",
})

_g("Clinical & donor", "sample metadata", {
    "sex": "Donor sex.",
    "t_stage": "T category (T1-T4, TX) of the tumour; a stage group where the source gave one in this field.",
    "n_stage": "Regional lymph node (N) category.",
    "m_canonical": "Distant metastasis (M) category: M0 or M1.",
    "stage_group": "Overall stage group (I, II, III, IV, IVA, IVB or IVC).",
    "smoking_status": "Smoking history: Yes, No or Former.",
    "alcohol_use": "Alcohol use: Yes, No or Occasional.",
    "treatment_status": "Treatment state at sampling: Treatment-naive, Immunotherapy-naive or Treated.",
    "ethnicity": "Donor ethnicity.",
    "country": "Country of origin of the sample.",
    "age_years": "Donor age in whole years, for samples with an exact age.",
    "age_group": "Decade bin of the donor age, for example 50-59.",
    "tnm_prefix": "p for a pathological stage (pT), empty otherwise.",
})

_g("Tissue", "sample metadata", {
    "tissue_raw": "Tissue label of the sample in the source study.",
    "tissue_category": "Tissue category of the sample.",
    "tissue_class_canonical": "Tissue class: tumor, non_tumor or other.",
    "primary_site": "Primary tumour site: Oral Cavity, Oropharynx, Hypopharynx, Larynx or Oral Cavity / Oropharynx.",
    "subsite": "Anatomic subsite as reported; where no subsite was given, the reported site or tissue (for example Tongue, Tonsil, Oral cavity, Larynx, Lymph Node or Blood).",
    "subsite_laterality": "Side of the subsite: Right or Left.",
})

_g("Per-cell QC", "01_qc (scanpy)", {
    "n_genes_by_counts": "Number of genes with at least one UMI in the cell.",
    "total_counts": "Total UMI count of the cell.",
    "total_counts_mt": "UMIs assigned to mitochondrial (MT-) genes.",
    "pct_counts_mt": "Percent of the cell's UMIs assigned to mitochondrial genes.",
    "total_counts_ribo": "UMIs assigned to ribosomal (RPS/RPL) genes.",
    "pct_counts_ribo": "Percent of the cell's UMIs assigned to ribosomal genes.",
    "total_counts_hb": "UMIs assigned to haemoglobin (HB) genes.",
    "pct_counts_hb": "Percent of the cell's UMIs assigned to haemoglobin genes.",
    "pass_mito_mad": "True when the cell passes the per-sample MAD-based mitochondrial-fraction filter.",
    "pass_counts_mad": "True when the cell passes both MAD-based total-count filters.",
    "pass_counts_mad_low": "True when the cell passes the lower MAD bound on total counts.",
    "pass_counts_mad_high": "True when the cell passes the upper MAD bound on total counts.",
    "pass_genes_mad": "True when the cell passes the MAD-based gene-count filter.",
    "pass_min_genes": "True when the cell passes the absolute minimum-genes threshold.",
    "pass_min_counts": "True when the cell passes the absolute minimum-UMI threshold.",
    "pass_max_mito": "True when the cell passes the absolute maximum mitochondrial-percent threshold.",
    "pass_all": "True when the cell passes every QC filter.",
    "removal_reason": "Reason a cell was removed by QC; 'kept' for retained cells.",
    "primary_removal_reason": "First QC filter a removed cell failed; 'kept' for retained cells.",
})

_g("Ambient & doublets", "02_ambient / 03_doublets", {
    "decontX_contamination": "decontX ambient-contamination estimate.",
    "decontX_clusters": "decontX internal cluster assignment.",
    "scrublet_score": "Scrublet doublet score; higher values are more doublet-like.",
    "scrublet_call": "Scrublet doublet call at the per-sample threshold.",
    "solo_score": "SOLO (scVI) doublet score.",
    "solo_call": "SOLO doublet call.",
    "consensus_doublet": "True when the configured number of doublet detectors agreed; such cells are removed before the merge.",
})

_g("Sequencing & Cell Ranger", "upstream (Cell Ranger 9.0.1)", {
    "instrument_model": "Sequencer model recorded for the run.",
    "chemistry": "10x chemistry used by Cell Ranger 9.0.1 for the count matrix (SC3Pv2, SC3Pv3, SC5P-R2, SC5P-PE); chemistry_kit gives the kit.",
    "chemistry_source": "How the chemistry was set: cellranger_auto (detected by Cell Ranger) or cellranger_specified (passed to Cell Ranger).",
    "chemistry_kit": "10x kit: 3prime_v2, 3prime_v3 or 5prime.",
    "library_is_gex": "True for gene-expression libraries, False for V(D)J / TCR libraries.",
    "n_runs": "Number of SRA runs of the sample.",
    "total_spots": "Total spots (reads) listed by SRA over the sample's runs.",
    "n_reads": "Number of reads given to Cell Ranger for the sample.",
    "est_cells": "Cell Ranger estimated number of cells.",
    "mean_reads_per_cell_canonical": "Cell Ranger mean reads per cell.",
    "median_genes_per_cell_canonical": "Cell Ranger median genes per cell.",
    "valid_barcode_pct_canonical": "Cell Ranger fraction of reads with a valid barcode, percent (0-100).",
    "sequencing_saturation": "Cell Ranger sequencing saturation, percent (0-100).",
})

_g("HPV", "upstream HPV quantification + concordance", {
    "hpv_status": "HPV status label of the sample from the source study (Positive or Negative); hpv_measured_status holds the status from viral UMI counts.",
    "hpv_measured_status": "HPV status from viral UMI counts of the sample: Positive when at least one viral UMI is detected.",
    "hpv_dominant_type": "HPV type with the most viral UMIs in the sample.",
    "hpv_types": "Detected HPV types with their UMI totals, as TYPE:UMIs.",
    "hpv_expression_evidence": "HPV type recorded for the sample in the sample table.",
    "hpv_candidate_positive": "Yes for a sample without an HPV status label with at least 20 HPV UMIs in at least 0.5 % of cells.",
    "hpv_pos_cells": "Number of cells with at least one viral UMI in the sample.",
    "hpv_total_umis": "Total viral UMIs in the sample.",
    "pct_hpv_cells": "Percent of the sample's cells with at least one viral UMI.",
    "hpv_cell_infected": "True when the cell carries viral UMIs above the per-cell threshold.",
    "hpv_concordance": "Agreement class of hpv_status and the measured viral expression.",
    "qc_flags": "Sample-level label: hpv_unlabeled (no HPV status label) or hpv_discordant (the HPV status label and the measured viral UMI counts disagree); empty otherwise.",
    "hpv_status_flag": "author_negative_expression_positive when hpv_status is Negative and at least 2 cells of the sample each carry at least 2 HPV UMIs; empty otherwise.",
})

_g("Cell cycle", "04_normalize (scanpy score_genes_cell_cycle)", {
    "S_score": "S-phase gene-set score.",
    "G2M_score": "G2/M-phase gene-set score.",
    "phase": "Cell-cycle phase (G1, S or G2M) assigned from the two scores.",
})

_g("Clustering & embedding", "07_cluster (Leiden)", {
    "leiden_0_3": "Leiden cluster at resolution 0.3.",
    "leiden_0_5": "Leiden cluster at resolution 0.5.",
    "leiden_0_8": "Leiden cluster at resolution 0.8.",
    "leiden_1_0": "Leiden cluster at resolution 1.0.",
    "leiden_1_5": "Leiden cluster at resolution 1.5.",
    "leiden_2_0": "Leiden cluster at resolution 2.0.",
    "leiden_selected": "Leiden resolution selected for the working clustering.",
    "cluster_relabeled": "Cluster label after merging clusters.",
    "umap_kept": "True when the cell is shown in the UMAP embedding.",
})

_g("Annotation — CellTypist", "08_annotate (CellTypist)", {
    "celltypist_label": "Final CellTypist coarse label (custom HNSCC model).",
    "celltypist_coarse": "Same as celltypist_label.",
    "celltypist_coarse_h": "celltypist_coarse on the label set used by the consensus step.",
    "celltypist_model": "CellTypist model used for the final label.",
    "celltypist_prob": "Model probability of the predicted class.",
    "celltypist_conf": "Confidence after majority-voting smoothing.",
    "celltypist_HNSCC_predicted_labels": "Per-cell prediction of the custom HNSCC model.",
    "celltypist_HNSCC_over_clustering": "Over-clustering partition used for majority voting with the HNSCC model.",
    "celltypist_HNSCC_majority_voting": "HNSCC-model prediction after majority voting within the over-clustering.",
    "celltypist_Immune_All_Low_predicted_labels": "Per-cell prediction of the Immune_All_Low model (fine-grained immune labels).",
    "celltypist_Immune_All_Low_over_clustering": "Over-clustering partition used for majority voting with Immune_All_Low.",
    "celltypist_Immune_All_Low_majority_voting": "Immune_All_Low prediction after majority voting.",
    "celltypist_Immune_All_High_predicted_labels": "Per-cell prediction of the Immune_All_High model (coarse immune labels).",
    "celltypist_Immune_All_High_over_clustering": "Over-clustering partition used for majority voting with Immune_All_High.",
    "celltypist_Immune_All_High_majority_voting": "Immune_All_High prediction after majority voting.",
})

_g("Annotation — popV", "08_annotate (popV 0.6.0)", {
    "popv_label": "popV ensemble label.",
    "popv_coarse": "popV label mapped to the coarse label set.",
    "popv_coarse_h": "popv_coarse on the label set used by the consensus step.",
    "popv_uncertainty": "popV prediction uncertainty.",
})

_g("Annotation — marker score", "08_annotate (marker scoring)", {
    "marker_label": "Cell type with the highest marker-panel score.",
    "marker_coarse": "marker_label mapped to the coarse label set.",
    "marker_coarse_h": "marker_coarse on the label set used by the consensus step.",
    "marker_score_max": "Score of the highest-scoring marker panel.",
})

_g("Consensus & final calls", "09_consensus", {
    "consensus_label": "Consensus cell-type label across the annotation methods.",
    "consensus_coarse": "consensus_label on the coarse label set.",
    "confidence": "Confidence tier of the consensus label, from method agreement.",
    "n_methods_agree": "Number of methods that agree with the consensus label.",
    "n_methods_used": "Number of methods that gave a label for the cell.",
    "consensus3_label": "Consensus of marker_label and two outputs of the custom HNSCC CellTypist model (majority-voted and per-cell).",
    "consensus3_conf": "Confidence tier of consensus3_label: high (3 of 3 agree), medium (2 of 3) or low.",
    "consensus3_nagree": "Number of the three label sets that agree with consensus3_label.",
    "l2_compartment": "Level-2 compartment (broad lineage) of cells with a level-2 subtype.",
    "l2_subtype": "Level-2 cell subtype.",
    "malignant_call": "Malignancy call from Numbat copy-number analysis, for the cells of the profiled samples.",
})


def derive_properties(rec: dict) -> list[dict]:
    """Derive machine-checkable properties of a finished column record (constant, all missing, explicit Unknown level, ...).

    Recomputed on every build from the data, so a rebuilt atlas describes itself."""
    props: list[dict] = []
    col, kind = rec["column"], rec["kind"]
    pct_missing = rec.get("pct_missing") or 0.0

    if pct_missing >= 100.0:
        props.append({"id": "all_missing", "text": "All values are missing."})
        return props

    if kind == "categorical":
        cats = [c for c, _n, _p in rec.get("values", [])]
        if rec.get("n_used") == 1:
            props.append({"id": "constant", "text": "Single value across the whole atlas."})
        if any(str(c).strip().lower() == "unknown" for c in cats):
            props.append({"id": "explicit_unknown", "text": "Has an explicit 'Unknown' level, distinct from a missing value."})
    elif kind == "bool":
        if rec.get("n_true") == 0:
            props.append({"id": "all_false", "text": "False for every cell."})
        elif rec.get("n_true") == rec.get("n_cells"):
            props.append({"id": "all_true", "text": "True for every cell."})
    elif kind == "numeric":
        if rec.get("min") == rec.get("max"):
            props.append({"id": "constant", "text": f"Constant value {rec.get('min'):g} across the whole atlas."})

    if 50.0 <= pct_missing < 100.0:
        props.append({"id": "high_missing", "text": f"{pct_missing:.1f}% missing."})
    return props


# --------------------------------------------------------------------------
# Census
# --------------------------------------------------------------------------

def _numeric_stats(v: np.ndarray) -> dict:
    fv = v.astype("float64")
    finite = fv[np.isfinite(fv)]
    n_missing = int(len(fv) - len(finite))
    out = {"kind": "numeric", "dtype": str(v.dtype), "n_missing": n_missing}
    if finite.size == 0:
        return out
    uniq = np.unique(finite)
    out.update(
        min=float(finite.min()), max=float(finite.max()),
        mean=float(finite.mean()), median=float(np.median(finite)),
        p25=float(np.percentile(finite, 25)), p75=float(np.percentile(finite, 75)),
        std=float(finite.std()), n_unique=int(uniq.size),
    )
    # A low-cardinality numeric column is really a code set — show its levels.
    if uniq.size <= TOP_N:
        counts = [(float(u), int((finite == u).sum())) for u in uniq]
        out["values"] = [[f"{u:g}", n, round(100.0 * n / len(fv), 3)] for u, n in counts]
    return out


def census_obs(obs: h5py.Group, n_cells: int) -> list[dict]:
    """One record per obs column, in the object's own column order."""
    order = [hdf5_str(x) for x in obs.attrs.get("column-order", [])]
    order = [c for c in order if c in obs] + [
        k for k in obs.keys() if k not in order and k != hdf5_str(obs.attrs.get("_index", "_index"))
    ]
    records = []
    for col in order:
        node = obs[col]
        group, stage = GROUPS.get(col, ("Other", ""))
        rec = {"column": col, "group": group, "stage": stage,
               "description": DESCRIPTIONS.get(col, ""), "n_cells": n_cells}

        is_cat = isinstance(node, h5py.Group) and "categories" in node
        if is_cat:
            cats = [str(hdf5_str(c)) for c in node["categories"][:]]
            codes = node["codes"][:]
            counts = np.bincount(codes[codes >= 0], minlength=len(cats))
            n_missing = int((codes < 0).sum())
            ranked = sorted(zip(cats, counts), key=lambda t: -t[1])
            shown = [[c, int(n), round(100.0 * n / n_cells, 3)] for c, n in ranked[:TOP_N] if n > 0]
            tail = [n for _c, n in ranked[TOP_N:] if n > 0]
            rec.update(kind="categorical", dtype="category",
                       n_categories=len(cats), n_used=int((counts > 0).sum()),
                       n_missing=n_missing, values=shown,
                       n_tail_values=len(tail), n_tail_cells=int(sum(tail)))
        else:
            v = node[:]
            if v.dtype == bool:
                n_true = int(v.sum())
                rec.update(kind="bool", dtype="bool", n_missing=0, n_true=n_true,
                           n_false=int(n_cells - n_true),
                           values=[["True", n_true, round(100.0 * n_true / n_cells, 3)],
                                   ["False", n_cells - n_true,
                                    round(100.0 * (n_cells - n_true) / n_cells, 3)]])
            elif np.issubdtype(v.dtype, np.number):
                rec.update(_numeric_stats(v))
            else:
                vals = [str(hdf5_str(x)) for x in v[:3]]
                rec.update(kind="string", dtype=str(v.dtype), n_missing=0, examples=vals)

        rec["pct_missing"] = round(100.0 * rec.get("n_missing", 0) / n_cells, 3)
        # Headline "example value" a reader can eyeball.
        if rec["kind"] in ("categorical", "bool") and rec.get("values"):
            rec["example"] = rec["values"][0][0]
        elif rec["kind"] == "numeric" and "median" in rec:
            rec["example"] = f"{rec['median']:g}"
        elif rec["kind"] == "string":
            rec["example"] = (rec.get("examples") or [""])[0]
        else:
            rec["example"] = "—"
        rec["properties"] = derive_properties(rec)
        records.append(rec)
    return records


def census_var(var: h5py.Group) -> dict:
    """Gene-level frame summary: column list plus the boolean-column tallies."""
    idx_key = hdf5_str(var.attrs.get("_index", "_index"))
    n_genes = var[idx_key].shape[0]
    cols, flags = [], {}
    for k in var.keys():
        if k == idx_key:
            continue
        node = var[k]
        if isinstance(node, h5py.Group) and "categories" in node:
            cols.append({"column": k, "dtype": "category",
                         "n_categories": int(node["categories"].shape[0])})
        else:
            cols.append({"column": k, "dtype": str(node.dtype)})
            if node.dtype == bool:
                flags[k] = int(node[:].sum())
    names = [str(hdf5_str(x)) for x in var[idx_key][:]]
    return {"n_genes": n_genes, "columns": sorted(cols, key=lambda c: c["column"]),
            "flag_counts": flags, "first_genes": names[:5], "last_genes": names[-5:]}


def census_matrices(f: h5py.File) -> dict:
    """Embeddings, layers and unstructured entries that ship with the atlas."""
    obsm, layers, uns = [], [], []
    for k in f.get("obsm", {}):
        node = f["obsm"][k]
        obsm.append({"key": k, "dims": int(node.shape[1]) if node.ndim > 1 else 1,
                     "dtype": str(node.dtype)})
    for k in f.get("layers", {}):
        layers.append({"key": k, "encoding": hdf5_str(f["layers"][k].attrs.get("encoding-type", ""))})
    for k in f.get("uns", {}):
        node = f["uns"][k]
        if isinstance(node, h5py.Dataset) and node.shape == ():
            uns.append({"key": k, "value": str(node[()])})
        elif isinstance(node, h5py.Group):
            uns.append({"key": k, "value": "{" + ", ".join(list(node.keys())[:6]) + "}"})
        else:
            uns.append({"key": k, "value": str(getattr(node, "shape", ""))})
    return {"obsm": sorted(obsm, key=lambda d: d["key"]),
            "layers": sorted(layers, key=lambda d: d["key"]),
            "uns": sorted(uns, key=lambda d: d["key"])}


def dropped_samples(f: h5py.File) -> list[dict]:
    """uns/merge_dropped_samples: samples that entered QC but missed the merge gate."""
    node = f.get("uns", {}).get("merge_dropped_samples")
    if not isinstance(node, h5py.Group):
        return []
    out = []
    for k in node.keys():
        try:
            out.append({"sample_id": k, "n_cells": int(node[k][()])})
        except Exception:
            out.append({"sample_id": k, "n_cells": None})
    return out


def build(atlas: Path) -> dict:
    with h5py.File(atlas, "r") as f:
        obs = f["obs"]
        idx_key = hdf5_str(obs.attrs.get("_index", "_index"))
        n_cells = int(obs[idx_key].shape[0])
        columns = census_obs(obs, n_cells)
        var = census_var(f["var"])
        mats = census_matrices(f)
        dropped = dropped_samples(f)
        min_cells = f.get("uns", {}).get("merge_min_cells")
        min_cells = int(min_cells[()]) if isinstance(min_cells, h5py.Dataset) else None
        barcode = str(hdf5_str(obs[idx_key][0]))

    by_col = {c["column"]: c for c in columns}

    def _n_used(col):
        return (by_col.get(col) or {}).get("n_used")

    groups: dict[str, int] = {}
    for c in columns:
        groups[c["group"]] = groups.get(c["group"], 0) + 1

    return {
        "present": True,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "atlas_path": atlas.name,
        "atlas_bytes": atlas.stat().st_size,
        "n_cells": n_cells,
        "n_genes": var["n_genes"],
        "n_obs_columns": len(columns),
        "n_samples": _n_used("sample_id"),
        # donors are counted on donor_id (patient_id is a study-scoped label); n_patient_labels counts the labels
        "n_donors": _n_used("donor_id") if "donor_id" in by_col else _n_used("patient_id"),
        "donor_basis": "donor_id" if "donor_id" in by_col else "patient_id",
        "n_patient_labels": _n_used("patient_id"),
        "n_studies": _n_used("study_accession"),
        "barcode_example": barcode,
        "merge_min_cells": min_cells,
        "dropped_samples": dropped,
        "group_counts": groups,
        "n_groups": len(groups),
        "columns": columns,
        "var": var,
        "matrices": mats,
    }


TSV_FIELDS = ["column", "group", "stage", "kind", "dtype", "example", "n_missing",
              "pct_missing", "n_categories", "n_used", "n_unique", "min", "p25",
              "median", "mean", "p75", "max", "n_true", "top_values", "properties",
              "description"]


def write_tsv(payload: dict, path: Path) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TSV_FIELDS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for c in payload["columns"]:
            row = {k: c.get(k, "") for k in TSV_FIELDS}
            row["top_values"] = "; ".join(f"{v}={n} ({p}%)" for v, n, p in (c.get("values") or [])[:5])
            row["properties"] = "; ".join(p["text"] for p in c["properties"])
            for k, v in list(row.items()):
                if isinstance(v, float):
                    row[k] = f"{v:g}"
            w.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atlas", required=True, help="atlas .h5ad (read with h5py: X and layers are never touched)")
    ap.add_argument("--outdir", required=True, help="directory for atlas_metadata_dictionary.{tsv,json}")
    args = ap.parse_args()

    atlas = Path(args.atlas)
    if not atlas.exists():
        raise SystemExit(f"atlas not found: {atlas}")
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    payload = build(atlas)
    js = out / "atlas_metadata_dictionary.json"
    js.write_text(json.dumps(payload, separators=(",", ":")))
    tsv = out / "atlas_metadata_dictionary.tsv"
    write_tsv(payload, tsv)

    print(f"ok  {payload['n_obs_columns']} obs columns | {payload['n_cells']:,} cells "
          f"x {payload['n_genes']:,} genes | {payload['n_samples']} samples | "
          f"{payload['n_groups']} groups")
    for t in (js, tsv):
        print(f"  wrote {t}  ({os.path.getsize(t):,} B)")


if __name__ == "__main__":
    main()
