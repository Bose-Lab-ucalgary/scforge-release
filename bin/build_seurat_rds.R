#!/usr/bin/env Rscript
# =============================================================================
# Stage 2 of the Seurat export: assemble a BPCells-backed Seurat v5 object from
# a stage-1 staging bundle (written by export_seurat.py) + the source atlas h5ad.
#
# The atlas has 3.59B nonzeros, above R's dgCMatrix 32-bit pointer limit, so the
# counts/data matrices are streamed from the h5ad into on-disk BPCells matrices
# (int64-safe, memory-mapped). The resulting Seurat object references those
# on-disk matrices, so the deliverable is:
#     <output>.rds            (the Seurat object; small)
#     <output>_bpcells/       (companion on-disk matrices; MUST ship together)
#
# Run inside the Seurat container, e.g.:
#   apptainer exec seurat.sif Rscript bin/build_seurat_rds.R \
#       --bundle  bundle_dir/ \
#       --output  final_atlas.rds
#
# Reads source_h5ad + the counts/data anndata groups from bundle/manifest.json.
#
# --reuse-bpcells DIR  (optional): DIR already holds the on-disk BPCells matrices
#   `counts/` and `data/` written earlier from the SAME h5ad matrices (e.g. an
#   atlas whose obs was annotated but whose X / counts are byte-identical). They are
#   opened, checked against the bundle's features and barcodes, and NOT rewritten;
#   only the Seurat object (metadata, reductions) is rebuilt. Saves the ~26 min and
#   ~35 GB of the matrix write. Without the flag the behaviour is unchanged.
# =============================================================================

suppressPackageStartupMessages({
  library(Seurat)
  library(SeuratObject)
  library(Matrix)
  library(BPCells)
  library(jsonlite)
})

# ---- args -------------------------------------------------------------------
parse_args <- function(a) {
  out <- list(bundle = NULL, output = NULL, bpcells_dir = NULL,
              project = "ScForge_HNSCC_atlas", h5ad = NULL, reuse_bpcells = NULL)
  i <- 1
  while (i <= length(a)) {
    key <- a[[i]]; val <- if (i < length(a)) a[[i + 1]] else NA
    if (key == "--bundle")       out$bundle <- val
    else if (key == "--output")  out$output <- val
    else if (key == "--bpcells-dir") out$bpcells_dir <- val
    else if (key == "--project") out$project <- val
    else if (key == "--h5ad")    out$h5ad <- val   # overrides manifest source_h5ad
    else if (key == "--reuse-bpcells") out$reuse_bpcells <- val
    else stop(sprintf("unknown arg: %s", key))
    i <- i + 2
  }
  if (is.null(out$bundle) || is.null(out$output))
    stop("--bundle and --output are required")
  if (!is.null(out$reuse_bpcells)) {
    if (!is.null(out$bpcells_dir) && normalizePath(out$bpcells_dir, mustWork = FALSE) !=
        normalizePath(out$reuse_bpcells, mustWork = FALSE))
      stop("--reuse-bpcells and --bpcells-dir name different directories")
    out$bpcells_dir <- out$reuse_bpcells
  }
  if (is.null(out$bpcells_dir))
    out$bpcells_dir <- sub("\\.rds$", "_bpcells", out$output)
  out
}
args <- parse_args(commandArgs(trailingOnly = TRUE))

log <- function(...) cat(sprintf("[build_seurat_rds] %s\n", sprintf(...)))

bundle <- args$bundle
man <- jsonlite::fromJSON(file.path(bundle, "manifest.json"))
# --h5ad wins over the manifest's recorded path: lets the Nextflow process point
# BPCells at the staged consensus.h5ad in the task work dir (stable absolute path
# under the manifest is unavailable there).
src <- if (!is.null(args$h5ad)) args$h5ad else man$source_h5ad
log("source h5ad : %s", src)
log("dims        : %d cells x %d genes", man$n_cells, man$n_genes)
log("counts <- %s ; data <- %s", man$assay$counts, man$assay$data)
if (is.null(args$reuse_bpcells)) stopifnot(file.exists(src))

# ---- stream matrices from the h5ad into on-disk BPCells ---------------------
# BPCells' AnnData reader already returns matrices as genes x cells (features x
# cells, BPCells/Seurat's native orientation) -- it transposes AnnData's
# cells x genes internally -- so NO manual transpose is needed here.
open_anndata <- function(path, group) {
  BPCells::open_matrix_anndata_hdf5(path, group = group)  # genes x cells
}

# ---- dimnames (read first so they are persisted INTO the on-disk matrices;
#      the portable loader reopens those dirs and relies on stored names) ------
features <- read.delim(file.path(bundle, "features.tsv.gz"),
                       header = FALSE, stringsAsFactors = FALSE)
# CRITICAL: Seurat munges '_' -> '-' in feature names at object creation. If we
# leave underscores on the on-disk BPCells matrices, the counts layer gets munged
# in place but a later LayerData(...,"data")<- reconciles BY NAME and silently
# DROPS every underscore feature (e.g. all HPV16_E6-style HPV genes) from `data`.
# Munge here so on-disk names already match Seurat's canonical dashed set, keeping
# counts and data identical.
symbols  <- make.unique(gsub("_", "-", features[[1]]))
barcodes <- readLines(gzfile(file.path(bundle, "barcodes.tsv.gz")))

counts_dir <- file.path(args$bpcells_dir, "counts")
data_dir   <- file.path(args$bpcells_dir, "data")

if (is.null(args$reuse_bpcells)) {
  dir.create(args$bpcells_dir, showWarnings = FALSE, recursive = TRUE)

  log("writing on-disk BPCells counts -> %s", counts_dir)
  counts_src <- open_anndata(src, man$assay$counts)
  stopifnot(length(symbols) == nrow(counts_src), length(barcodes) == ncol(counts_src))
  rownames(counts_src) <- symbols; colnames(counts_src) <- barcodes
  BPCells::write_matrix_dir(counts_src, dir = counts_dir, overwrite = TRUE)
  counts_bp <- BPCells::open_matrix_dir(counts_dir)

  log("writing on-disk BPCells data -> %s", data_dir)
  data_src <- open_anndata(src, man$assay$data)
  rownames(data_src) <- symbols; colnames(data_src) <- barcodes
  BPCells::write_matrix_dir(data_src, dir = data_dir, overwrite = TRUE)
  data_bp <- BPCells::open_matrix_dir(data_dir)
} else {
  # Matrices already on disk: open them and refuse to continue unless they carry
  # exactly this bundle's features and cells, in this order.
  log("REUSING on-disk BPCells matrices in %s (nothing is rewritten)", args$bpcells_dir)
  stopifnot(dir.exists(counts_dir), dir.exists(data_dir))
  counts_bp <- BPCells::open_matrix_dir(counts_dir)
  data_bp   <- BPCells::open_matrix_dir(data_dir)
  for (nm in c("counts", "data")) {
    m <- if (nm == "counts") counts_bp else data_bp
    if (!identical(dim(m), c(length(symbols), length(barcodes))))
      stop(sprintf("reused %s matrix is %d x %d; the bundle has %d features x %d cells",
                   nm, nrow(m), ncol(m), length(symbols), length(barcodes)))
    if (!identical(rownames(m), symbols)) stop(sprintf("reused %s matrix: feature names differ from the bundle", nm))
    if (!identical(colnames(m), barcodes)) stop(sprintf("reused %s matrix: cell names differ from the bundle", nm))
  }
}

# ---- metadata ---------------------------------------------------------------
meta <- read.csv(file.path(bundle, "metadata.csv.gz"), row.names = 1,
                 check.names = FALSE, stringsAsFactors = FALSE)
if (!all(barcodes %in% rownames(meta)))
  stop(sprintf("%d of %d cells of the matrix have no row in metadata.csv.gz", sum(!(barcodes %in% rownames(meta))), length(barcodes)))
meta <- meta[barcodes, , drop = FALSE]  # align to matrix cell order

# ---- assemble Seurat v5 object ---------------------------------------------
log("creating Seurat object (assay=%s)", man$assay$name)
obj <- CreateSeuratObject(counts = counts_bp, assay = man$assay$name,
                          project = args$project, meta.data = meta)
# attach the atlas's log-normalised matrix as the 'data' layer (shipped as-is).
# v5 idiom (SetAssayData's layer/slot handling is unreliable in Seurat 5.0.0).
LayerData(obj, assay = man$assay$name, layer = "data") <- data_bp

# ---- reductions -------------------------------------------------------------
red_h5 <- file.path(bundle, "reductions.h5")
if (file.exists(red_h5)) {
  h5 <- hdf5r::H5File$new(red_h5, mode = "r")
  on.exit(h5$close_all(), add = TRUE)
  for (rn in names(h5)) {
    emb <- t(h5[[rn]]$read())            # stored cells x dims (row-major -> t)
    if (nrow(emb) != length(barcodes)) emb <- t(emb)
    rownames(emb) <- barcodes
    colnames(emb) <- paste0(toupper(rn), "_", seq_len(ncol(emb)))
    obj[[rn]] <- CreateDimReducObject(embeddings = emb, key = paste0(rn, "_"),
                                      assay = man$assay$name)
    log("  reduction %s (%d dims)", rn, ncol(emb))
  }
}

# ---- save -------------------------------------------------------------------
log("saveRDS -> %s", args$output)
saveRDS(obj, args$output)
log("done. object: %d features x %d cells; ship %s alongside the .rds",
    nrow(obj), ncol(obj), args$bpcells_dir)
