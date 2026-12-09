"""
Central configuration for the ScForge downstream HNSCC scRNA-seq pipeline.

All parameters, paths, marker gene sets, and palettes are defined here so
every script can import a single source of truth.
"""

from __future__ import annotations

# ============================================================================
# QC DEFAULTS
# ============================================================================
QC_NMADS = 5
QC_MIN_GENES = 200
QC_MIN_COUNTS = 500
QC_MAX_MITO = 20.0     # percent
QC_MAX_RIBO = 50.0     # flag if ribo > 50% -- not filtered, but logged

# Genes to tag as mitochondrial, ribosomal, hemoglobin, malat1
MT_PREFIX = "MT-"
RIBO_PREFIXES = ("RPS", "RPL")
HB_GENES = ["HBA1", "HBA2", "HBB", "HBD", "HBE1", "HBG1", "HBG2", "HBM", "HBQ1", "HBZ"]
MALAT1 = ["MALAT1"]

# ============================================================================
# NORMALIZATION / HVG
# ============================================================================
NORMALIZE_TARGET_SUM = 1e4
HVG_N_TOP_GENES = 3000
HVG_FLAVOR = "seurat_v3"
N_PCS = 50
N_NEIGHBORS = 30

# ============================================================================
# INTEGRATION
# ============================================================================
INTEGRATION_METHODS = ["harmony", "scVI", "scANVI"]
BATCH_KEY = "sample_id"
SCVI_N_LATENT = 30
SCVI_N_EPOCHS = 400  # ceiling only; effective early stopping (below) stops at convergence
SCVI_N_LAYERS = 2
SCVI_N_HIDDEN = 128

# Early stopping: the val-ELBO is a per-cell mean (~hundreds of nats). scvi's
# default early_stopping_min_delta=0.0 counts a sub-nat wiggle as "improvement"
# and resets patience forever, so at cohort scale (1.86M cells) early stopping
# NEVER fires and the 400-epoch ceiling becomes a de-facto stop that cannot
# finish in a 24h walltime. A ~1-nat min_delta makes patience exhaust at genuine
# convergence, turning 400 into a harmless ceiling.
SCVI_ES_MIN_DELTA = 1.0
SCVI_ES_PATIENCE = 25
SCANVI_ES_MIN_DELTA = 1.0
SCANVI_ES_PATIENCE = 20
SCVI_CKPT_EVERY_N_EPOCHS = 10  # periodic full-model snapshots (walltime insurance)

RANDOM_SEED = 42

# ============================================================================
# CLUSTERING
# ============================================================================
LEIDEN_RESOLUTIONS = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0]

# Resolution SELECTION criterion.
# Selecting argmax(mean silhouette) systematically under-clusters a TME atlas:
# silhouette rewards few, well-separated clusters and merges related subtypes
# (CD4/CD8/Treg, myeloid subsets). Instead we pick the FINEST resolution whose
# clusters stay non-trivial (no cluster below LEIDEN_MIN_CLUSTER_FRACTION of
# cells) AND whose mean silhouette stays above LEIDEN_SILHOUETTE_FLOOR. The
# full multi-resolution sweep + silhouette are still computed and reported as a
# diagnostic. LEIDEN_DEFAULT_RESOLUTION is the TME-appropriate fallback used
# when no resolution clears the silhouette floor.
LEIDEN_MIN_CLUSTER_FRACTION = 0.001  # smallest allowed cluster = 0.1% of cells
LEIDEN_SILHOUETTE_FLOOR = 0.05       # mean silhouette must stay above this
LEIDEN_DEFAULT_RESOLUTION = 1.0      # TME-appropriate fallback resolution

# ============================================================================
# DOUBLET DETECTION
# ============================================================================
DOUBLET_EXPECTED_RATE = 0.08
SCRUBLET_N_PRIN_COMPS = 30
# Reject an implausible Scrublet auto-threshold: real 10x doublet rates are well
# under this. On small/degenerate samples Scrublet's KDE can place the threshold
# inside the singlet mode and call 50-87% of cells doublets -> mass deletion.
# Above this ceiling we treat the auto-threshold as failed and make NO calls.
SCRUBLET_MAX_RATE = 0.30
# SOLO is OFF by default. Scrublet is the
# sole consensus caller; SOLO is opt-in (--use-solo) for diagnostics only and
# never gates removal. See doublet_consensus().
DOUBLET_USE_SOLO_DEFAULT = False

# ============================================================================
# HNSCC MARKER GENE SETS
# Curated from:
#   - Puram et al. (2017) Cell
#   - HPV-neg HNSCC atlas (Nature Comm. Medicine 2026)
#   - HNSCC single-cell landscape (Nature Communications 2024)
# ============================================================================
HNSCC_MARKERS: dict[str, list[str]] = {
    # Major lineages
    "Epithelial_Tumor": [
        "EPCAM", "KRT5", "KRT14", "KRT17", "KRT6A", "KRT6B",
        "TP63", "SOX2", "CDKN2A", "TFDP1",
    ],
    "T_cell": [
        "CD3D", "CD3E", "CD3G", "TRAC", "TRBC1", "TRBC2",
    ],
    "CD4_T_cell": [
        "CD4", "IL7R", "MAL", "LEF1",
    ],
    "CD8_T_cell": [
        "CD8A", "CD8B", "GZMK", "GZMA",
    ],
    "Treg": [
        "FOXP3", "IL2RA", "CTLA4", "IKZF2",
    ],
    "Exhausted_CD8": [
        "CXCL13", "LAG3", "HAVCR2", "PDCD1", "TIGIT", "ENTPD1",
    ],
    "NK_cell": [
        "NKG7", "GNLY", "KLRD1", "KLRB1", "NCAM1", "FGFBP2",
    ],
    "B_cell": [
        "CD79A", "CD79B", "MS4A1", "CD19", "PAX5",
    ],
    "Plasma_cell": [
        "IGHG1", "IGHG2", "IGHG4", "IGHA1", "IGHA2", "MZB1", "XBP1", "SDC1",
    ],
    "Myeloid_general": [
        "CD68", "CST3", "FCGR3A", "AIF1", "C1QA",
    ],
    "cDC1": [
        "CLEC9A", "CADM1", "XCR1", "IDO1",
    ],
    "cDC2": [
        "CD1C", "FCER1A", "CLEC10A", "S100B",
    ],
    "pDC": [
        "LILRA4", "IL3RA", "CLEC4C", "JCHAIN",
    ],
    "Macrophage": [
        "MRC1", "CD163", "MARCO", "APOE",
    ],
    "Inflammatory_Macrophage_SPP1": [
        "SPP1", "GPNMB", "TREM2", "APOC1",
    ],
    "Monocyte": [
        "FCN1", "VCAN", "CD14", "S100A8", "S100A9", "LYZ",
    ],
    "Mast_cell": [
        "KIT", "TPSAB1", "TPSB2", "CPA3", "HPGD",
    ],
    "CAF_general": [
        "COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP",
    ],
    "myoCAF": [
        "ACTA2", "TAGLN", "MYL9", "MYH11",
    ],
    "iCAF_POSTN": [
        "POSTN", "COMP", "MFAP5", "FBN1",
    ],
    "iCAF_CXCL8": [
        "CXCL12", "CXCL14", "CLU", "CFD",
    ],
    "Endothelial": [
        "PECAM1", "VWF", "CLDN5", "CDH5", "ENG", "PLVAP",
    ],
    "Lymphatic_Endothelial": [
        "LYVE1", "PROX1", "PDPN", "FLT4",
    ],
    "Pericyte": [
        "RGS5", "PDGFRB", "CSPG4", "ABCC9",
    ],
}

# Activation/STATE programs that are NOT cell lineages. These are scored
# separately (a post-hoc state pass) and MUST NOT be iterated by the marker
# lineage scorer in 08_annotate.py (which reads HNSCC_MARKERS only), otherwise
# a dissociation-induced alarmin program (S100A8/9, IL1B, CXCL8) out-scores
# Epithelial_Tumor on stressed epithelium and masquerades as a lineage call.
STATE_SIGNATURES: dict[str, list[str]] = {
    "Inflammatory_alarmin": ["IL1B", "CXCL8", "S100A8", "S100A9", "S100A12"],
}

# Ordered for figures (coarse grouping for dot plots)
CELL_TYPE_ORDER = [
    "Epithelial_Tumor",
    "T_cell",
    "CD4_T_cell",
    "CD8_T_cell",
    "Treg",
    "Exhausted_CD8",
    "NK_cell",
    "B_cell",
    "Plasma_cell",
    "Myeloid_general",
    "cDC1",
    "cDC2",
    "pDC",
    "Macrophage",
    "Inflammatory_Macrophage_SPP1",
    "Monocyte",
    "Mast_cell",
    "CAF_general",
    "myoCAF",
    "iCAF_POSTN",
    "iCAF_CXCL8",
    "Endothelial",
    "Lymphatic_Endothelial",
    "Pericyte",
]

# Coarse-level mapping for initial annotation (maps fine to coarse)
COARSE_CELL_TYPES: dict[str, str] = {
    "Epithelial_Tumor": "Epithelial",
    "T_cell": "T_cell",
    "CD4_T_cell": "T_cell",
    "CD8_T_cell": "T_cell",
    "Treg": "T_cell",
    "Exhausted_CD8": "T_cell",
    "NK_cell": "NK",
    "B_cell": "B_cell",
    "Plasma_cell": "B_cell",
    "Myeloid_general": "Myeloid",
    "cDC1": "Myeloid",
    "cDC2": "Myeloid",
    "pDC": "Myeloid",
    "Macrophage": "Myeloid",
    "Inflammatory_Macrophage_SPP1": "Myeloid",
    "Monocyte": "Myeloid",
    "Mast_cell": "Mast",
    "CAF_general": "Fibroblast",
    "myoCAF": "Fibroblast",
    "iCAF_POSTN": "Fibroblast",
    "iCAF_CXCL8": "Fibroblast",
    "Endothelial": "Endothelial",
    "Lymphatic_Endothelial": "Endothelial",
    "Pericyte": "Pericyte",
}

# Sentinel coarse class for missing / unmappable / degenerate calls.
COARSE_UNKNOWN = "Unknown"

# ----------------------------------------------------------------------------
# CROSS-VOCABULARY -> COARSE HARMONIZATION (used by 09_consensus.py)
# ----------------------------------------------------------------------------
# The three annotators speak DIFFERENT label languages:
#   - marker_score : ScForge fine labels (keys of COARSE_CELL_TYPES above)
#   - CellTypist   : Immune_All_{Low,High} immune ontology (e.g. "Regulatory
#                    T cells", "Epithelial cells", "Tem/Trm cytotoxic T cells")
#   - popV         : its reference ontology (or all-"Unknown" with no reference)
# To vote/agree meaningfully, every label is first mapped to the SAME coarse
# class space (the *values* of COARSE_CELL_TYPES: Epithelial, T_cell, NK,
# B_cell, Myeloid, Mast, Fibroblast, Endothelial, Pericyte). Keep these maps
# explicit and documented; add rows as new vocab appears upstream.

# CellTypist Immune_All_{Low,High} ontology -> coarse. Enumerated from the
# labels the Immune_All models emit (~80 classes).
# Anything not listed falls through to COARSE_UNKNOWN.
CELLTYPIST_COARSE_MAP: dict[str, str] = {
    # --- non-immune lineages the immune models still emit ---
    "Epithelial cells": "Epithelial",
    "Endothelial cells": "Endothelial",
    "Fibroblasts": "Fibroblast",
    "Mast cells": "Mast",
    "Erythrocytes": COARSE_UNKNOWN,
    "Early erythroid": COARSE_UNKNOWN,
    "Mid erythroid": COARSE_UNKNOWN,
    "Late erythroid": COARSE_UNKNOWN,
    "Megakaryocytes/platelets": COARSE_UNKNOWN,
    "Early MK": COARSE_UNKNOWN,
    "Megakaryocyte precursor": COARSE_UNKNOWN,
    "MEMP": COARSE_UNKNOWN,
    "HSC/MPP": COARSE_UNKNOWN,
    "GMP": COARSE_UNKNOWN,
    "Hofbauer cells": "Myeloid",
    # --- T / NK lineage ---
    "Regulatory T cells": "T_cell",
    "Treg(diff)": "T_cell",
    "T(agonist)": "T_cell",
    "Tcm/Naive helper T cells": "T_cell",
    "Tcm/Naive cytotoxic T cells": "T_cell",
    "Tem/Effector helper T cells": "T_cell",
    "Tem/Effector helper T cells PD1+": "T_cell",
    "Tem/Temra cytotoxic T cells": "T_cell",
    "Tem/Trm cytotoxic T cells": "T_cell",
    "Trm cytotoxic T cells": "T_cell",
    "Memory CD4+ cytotoxic T cells": "T_cell",
    "Follicular helper T cells": "T_cell",
    "Type 1 helper T cells": "T_cell",
    "Type 17 helper T cells": "T_cell",
    "Cycling T cells": "T_cell",
    "gamma-delta T cells": "T_cell",
    "CRTAM+ gamma-delta T cells": "T_cell",
    "MAIT cells": "T_cell",
    "NKT cells": "T_cell",
    "CD8a/a": "T_cell",
    "CD8a/b(entry)": "T_cell",
    "Double-negative thymocytes": "T_cell",
    "Double-positive thymocytes": "T_cell",
    "ETP": "T_cell",
    "Early lymphoid/T lymphoid": "T_cell",
    "NK cells": "NK",
    "CD16+ NK cells": "NK",
    "CD16- NK cells": "NK",
    "Cycling NK cells": "NK",
    "Transitional NK": "NK",
    "ILC": "NK",
    "ILC3": "NK",
    # --- B / plasma lineage ---
    "B cells": "B_cell",
    "Naive B cells": "B_cell",
    "Memory B cells": "B_cell",
    "Age-associated B cells": "B_cell",
    "Follicular B cells": "B_cell",
    "Germinal center B cells": "B_cell",
    "Proliferative germinal center B cells": "B_cell",
    "Transitional B cells": "B_cell",
    "Large pre-B cells": "B_cell",
    "Pro-B cells": "B_cell",
    "Pre-pro-B cells": "B_cell",
    "Plasma cells": "B_cell",
    "Plasmablasts": "B_cell",
    # --- myeloid lineage ---
    "Macrophages": "Myeloid",
    "Alveolar macrophages": "Myeloid",
    "Intermediate macrophages": "Myeloid",
    "Intestinal macrophages": "Myeloid",
    "Erythrophagocytic macrophages": "Myeloid",
    "Kupffer cells": "Myeloid",
    "Mono-mac": "Myeloid",
    "Monocytes": "Myeloid",
    "Classical monocytes": "Myeloid",
    "Non-classical monocytes": "Myeloid",
    "Cycling monocytes": "Myeloid",
    "Monocyte precursor": "Myeloid",
    "Myelocytes": "Myeloid",
    "Granulocytes": "Myeloid",
    "Neutrophil-myeloid progenitor": "Myeloid",
    "MNP": "Myeloid",
    "DC": "Myeloid",
    "DC1": "Myeloid",
    "DC2": "Myeloid",
    "DC precursor": "Myeloid",
    "Cycling DCs": "Myeloid",
    "Migratory DCs": "Myeloid",
    "pDC": "Myeloid",
}

# Idempotency: 08_annotate.restrict_immune_model_labels() overwrites non-immune
# cells' CellTypist fine labels with the COARSE compartment string, so
# obs['celltypist_label'] can already contain coarse tokens. Self-map every
# coarse class so an already-coarsened label round-trips instead of falling to
# COARSE_UNKNOWN (which otherwise collapses celltypist-vs-marker agreement to 0).
for _coarse_token in (
    "Epithelial", "Endothelial", "Fibroblast", "Mast",
    "Myeloid", "T_cell", "NK", "B_cell", "Pericyte",
):
    CELLTYPIST_COARSE_MAP.setdefault(_coarse_token, _coarse_token)

# popV reference ontology -> coarse. With no reference, popV emits all-"Unknown"
# (handled as a degenerate method, see 09_consensus.py); when a reference IS
# supplied it typically reuses ScForge/marker fine labels, so we layer popV on
# top of COARSE_CELL_TYPES at lookup time and only need overrides here.
POPV_COARSE_MAP: dict[str, str] = {
    COARSE_UNKNOWN: COARSE_UNKNOWN,
}

# Idempotency: popV (08_annotate.run_popv) uses ref_labels_key=
# "harmonized_coarse", so popv_label already contains the COARSE compartment
# tokens. Self-map them so a popV call round-trips to its own coarse class
# instead of falling to COARSE_UNKNOWN (as for CELLTYPIST_COARSE_MAP above).
for _coarse_token in (
    "Epithelial", "Endothelial", "Fibroblast", "Mast",
    "Myeloid", "T_cell", "NK", "B_cell", "Pericyte",
):
    POPV_COARSE_MAP.setdefault(_coarse_token, _coarse_token)

# ============================================================================
# CELL CYCLE GENES (Tirosh et al. 2016 Science / scanpy built-in)
# ============================================================================
# scanpy loads these via sc.datasets.pbmc3k_processed() or direct assignment
# We list them here for reference; sc.tl.score_genes_cell_cycle uses these
S_PHASE_GENES = [
    "MCM5", "PCNA", "TYMS", "FEN1", "MCM2", "MCM4", "RRM1", "UNG2",
    "GINS2", "MCM6", "CDCA7", "DTL", "PRIM1", "UHRF1", "MLF1IP",
    "HELLS", "RFC2", "RPA2", "NASP", "RAD51AP1", "GMNN", "WDR76",
    "SLBP", "CCNE2", "UBR7", "POLD3", "MSH2", "ATAD2", "RAD51",
    "RRM2", "CDC45", "CDC6", "EXO1", "TIPIN", "DSCC1", "BLM", "CASP8AP2",
    "USP1", "CLSPN", "POLA1", "CHAF1B", "BRIP1", "E2F8",
]

G2M_PHASE_GENES = [
    "HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A",
    "NDC80", "CKS2", "NUF2", "CKS1B", "MKI67", "TMPO", "CENPF",
    "TACC3", "FAM64A", "SMC4", "CCNB2", "CKAP2L", "CKAP2", "AURKB",
    "BUB1", "KIF11", "ANP32E", "TUBB4B", "GTSE1", "KIF20B",
    "HJURP", "CDCA3", "HN1", "CDC20", "TTK", "CDC25C", "KIF2C",
    "RANGAP1", "NCAPD2", "DLGAP5", "CDCA2", "CDCA8", "ECT2",
    "KIF23", "HMMR", "AURKA", "PSRC1", "ANLN", "LBR", "CKAP5",
    "CENPE", "CTCF", "NEK2", "G2E3", "GAS2L3", "CBX5", "CENPA",
]

# ============================================================================
# FIGURE DIMENSIONS (mm, matching journal standards)
# ============================================================================
FIG_SINGLE_COL_MM = 89    # ~3.5 in
FIG_1P5_COL_MM = 120      # ~4.7 in
FIG_FULL_WIDTH_MM = 183   # ~7.2 in

MM_TO_INCH = 1 / 25.4

FIG_SINGLE_COL_IN = FIG_SINGLE_COL_MM * MM_TO_INCH
FIG_1P5_COL_IN = FIG_1P5_COL_MM * MM_TO_INCH
FIG_FULL_WIDTH_IN = FIG_FULL_WIDTH_MM * MM_TO_INCH

# ============================================================================
# CELLTYPIST MODELS TO USE
# ============================================================================
CELLTYPIST_MODELS = [
    "Immune_All_Low.pkl",
    "Immune_All_High.pkl",
]

# Minimum CellTypist posterior probability for a label to be trusted. Cells
# below this are relabelled COARSE_UNKNOWN ("Unknown"); the numeric probability
# is always retained in obs. CellTypist's own docs note that majority-voting
# refines labels but does NOT certify confidence, so an explicit gate is needed.
CELLTYPIST_PROB_THRESHOLD = 0.5

# Compartment partition of the coarse class space (values of COARSE_CELL_TYPES /
# CELLTYPIST_COARSE_MAP) into IMMUNE vs non-immune. The built-in CellTypist
# Immune_All_* models are immune-only classifiers: their fine labels are valid
# ONLY for cells in the immune compartment. Non-immune cells (Epithelial, CAF/
# Fibroblast, Endothelial, Pericyte) must NOT receive an immune subtype; they
# keep their coarse compartment label instead. Mast cells are myeloid-lineage
# immune and are treated as immune here.
IMMUNE_COARSE_TYPES: set[str] = {
    "T_cell",
    "NK",
    "B_cell",
    "Myeloid",
    "Mast",
}

# ============================================================================
# scIB METRIC WEIGHTS FOR SELECTING BEST INTEGRATION
# (bio_conservation weighted higher than batch_correction)
# ============================================================================
SCIB_BIO_WEIGHT = 0.6
SCIB_BATCH_WEIGHT = 0.4

# Bio-conservation metrics
SCIB_BIO_METRICS = ["NMI_cluster/label", "ARI_cluster/label", "ASW_label", "isolated_label_silhouette"]
# Batch-correction metrics
SCIB_BATCH_METRICS = ["ASW_label/batch", "graph_conn", "iLISI"]

# Cohort-scale guard for scIB evaluation: the metric RANKING that selects
# X_integrated converges on a representative stratified subsample, so cap the
# number of cells fed to sc.pp.neighbors / scib metrics. The FULL-cohort
# X_integrated/X_umap are still assigned from the winning embedding key.
# (Full-cohort neighbors on 1.86M cells segfaults pynndescent; a full
# adata.copy() OOMs the host.)
SCIB_EVAL_MAX_CELLS = 100_000

# ============================================================================
# LABEL-FREE INTEGRATION SELECTION (Stage 06)
# ============================================================================
# Stage 06 runs BEFORE any cell-type label exists (annotation is Stage 08), so a
# bio/label scIB benchmark cannot run here. Selection uses a LABEL-FREE panel
# computed on the stratified subsample:
#   * batch_mixing (PRIMARY)  -- mean per-cell normalized Shannon entropy of
#     sample_id among each cell's k-NN on the embedding. Higher = better mixed.
#   * structure_preservation (TIE-BREAK) -- Leiden on the embedding's own kNN at
#     a fixed resolution, then mean intra-cluster silhouette. Higher = better.
#   * ilisi (SECONDARY) -- scib_metrics.ilisi_knn, only if importable.
SCIB_BATCH_MIXING_K = 30          # k-NN neighborhood for batch_mixing entropy
SCIB_STRUCTURE_LEIDEN_RES = 1.0   # fixed Leiden resolution (fair across methods)
WSE_BATCH_FAMILY_WEIGHT = 0.6     # weight of the batch-mixing family in overall
WSE_STRUCTURE_FAMILY_WEIGHT = 0.4 # weight of the structure family in overall
WSE_NEAR_TIE_EPS = 1e-3           # |top1 - top2| below this -> documented order

# Selection-reason vocabulary for Stage 06. 'weighted_score' and
# 'bio_conservation' are FORBIDDEN here -- they imply a bio/label benchmark that
# did not run; 'weighted_score' is reserved exclusively for a post-annotation
# report-only benchmark (06b). selection_reason MUST be one of these.
WSE_SELECTION_REASONS = frozenset({
    "batch_plus_structure", "batch_only", "structure_only",
    "near_tie", "degenerate",
})

# Documented fallback order for near-tie / degenerate selection. scVI > scANVI >
# harmony: scANVI is semi-supervised; with NO labels at stage 05/06 it trains
# without its supervisory signal and has no theoretical edge, so it must not be
# the default winner. harmony is last.
WSE_METHOD_FALLBACK_ORDER = ["scVI", "scANVI", "harmony"]
