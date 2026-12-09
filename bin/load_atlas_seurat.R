#!/usr/bin/env Rscript
# =============================================================================
# Load the HNSCope HNSCC atlas as a Seurat object.
#
# The atlas is a BPCells-backed Seurat v5 object: the .rds is small, and the
# counts/data matrices live memory-mapped in the companion `final_atlas_bpcells/`
# directory. Because BPCells records the matrix directory by path, the two files
# MUST stay together, and after the files are copied/downloaded the recorded
# paths do not point anywhere -- so this helper re-points each layer at the
# local companion dir before you touch the data.
#
# Requirements (R): Seurat (>=5), SeuratObject, BPCells.
#   install.packages("Seurat"); remotes::install_github("bnprks/BPCells/r")
#
# Usage
#   # in R:
#   source("load_atlas_seurat.R")
#   obj <- load_atlas_seurat("/path/to/record/atlas")
#
#   # or from the shell (prints a summary):
#   Rscript load_atlas_seurat.R /path/to/record/atlas
# =============================================================================
suppressPackageStartupMessages({
  library(Seurat)
  library(SeuratObject)
  library(BPCells)
})

load_atlas_seurat <- function(dir = ".",
                              rds = "final_atlas.rds",
                              bpcells = "final_atlas_bpcells") {
  dir <- normalizePath(dir, mustWork = TRUE)
  obj <- readRDS(file.path(dir, rds))              # lazy: no matrix access yet
  bp  <- file.path(dir, bpcells)
  if (!dir.exists(bp))
    stop(sprintf("companion BPCells dir not found next to the .rds: %s\n",
                 bp), "Keep final_atlas.rds and final_atlas_bpcells/ together; the release record stores the directory as\n",
         "final_atlas_bpcells.tar.xz (tar -xf final_atlas_bpcells.tar.xz in this directory).")
  assay <- DefaultAssay(obj)
  for (layer in intersect(c("counts", "data"), Layers(obj[[assay]]))) {
    m <- BPCells::open_matrix_dir(file.path(bp, layer))   # dimnames stored on disk
    LayerData(obj, assay = assay, layer = layer) <- m     # v5 idiom (see build_seurat_rds.R)
  }
  obj
}

if (sys.nframe() == 0L && !interactive()) {
  a <- commandArgs(trailingOnly = TRUE)
  d <- if (length(a) >= 1) a[[1]] else "."
  obj <- load_atlas_seurat(d)
  cat("Loaded HNSCope HNSCC atlas:\n"); print(obj)
}
