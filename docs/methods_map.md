# 🗺️ Methods map

Index mapping each method step to its code (`file:symbol` or `workflows/<name>.nf:PROCESS`). Validation scripts are indexed in [validation.md](validation.md#scripts) and figure scripts in [`figures/README.md`](../figures/README.md#figures).

## Pipeline overview

| Component | Implementation |
|---|---|
| Workflow orchestration (Nextflow + Apptainer) | [`workflows/`](../workflows), [`conf/`](../conf), [`containers/`](../containers/README.md) |
| Upstream tier (reads, Cell Ranger, HPV counts) | `workflows/upstream.nf` ([upstream.md](upstream.md)) |
| Downstream tier (QC through integrated atlas) | `workflows/downstream.nf` ([downstream.md](downstream.md)) |

## Source data & cohort assembly

| Step | Implementation |
|---|---|
| Resolve studies to sequencing runs | `bin/resolve_study.py:resolve_study` (`gse_to_srp`, ENA file report), `bin/aggregate_study_manifest.py`, `bin/build_srr_metadata.py`; `workflows/upstream.nf:RESOLVE_STUDY`, `AGGREGATE_STUDY_MANIFEST`, `FETCH_SRR_METADATA` |
| Single-cell library-strategy filter | `bin/resolve_study.py:classify`; `study_include_strategies`, `study_exclude_strategies`, `study_sc_keywords` in `nextflow.config` |
| Download reads (ENA + SRA fallback) | `bin/download_fastq_srx.py:process_run` (`download_run_ena`, `extract_sra`), `bin/verify_srr_completeness.py`; `workflows/upstream.nf:DOWNLOAD_FASTQ`, `VERIFY_SRR_COMPLETENESS` |
| GSA-Human two-step staging | `bin/stage_gsa_study.py` (`resolve_metadata`, MD5-checked download, Cell Ranger naming), followed by `upstream.nf --start_step fastq` ([upstream.md](upstream.md#gsa-human-hra003921)) |
| Cohort table & companion exclusions (505 experiments, 388 samples, 13 studies) | `assets/samples.tsv` (388 rows), `assets/sample_chemistry_overrides.tsv` (`skip` rows), `metadata_master_full.tsv` (505 rows, [metadata.md](metadata.md)) |
| `fasterq-dump --split-files --include-technical` | `bin/sra_extract.py:run_fasterq_dump`; `workflows/upstream.nf:SRA_EXTRACT` |
| Pre- & post-prepare FASTQ checks | `bin/validate_fastq.py:validate_fastq_files`; `workflows/upstream.nf:VALIDATE_FASTQS`, `VALIDATE_PREPARED_FASTQS` |
| Assign & rename barcode/cDNA/index reads | `bin/prepare_cellranger.py:classify_fastq_files`, `prepare_for_cellranger`; `bin/prepare_cellranger_dispatch.py:main`; `workflows/upstream.nf:PREPARE_CELLRANGER` |
| Pre-alignment input screen | `bin/screen_cellranger_ready.py:main`; `workflows/upstream.nf:SCREEN_CELLRANGER_INPUT` |
| Whitelist rescue (`min_match = 0.15`) | `bin/barcode_whitelist.py:rescue_classification`, `match_fraction`, `require_whitelists`; dropped-library check in `code_inputs/figure_inputs/non10x_samples.tsv` ([figures.md](figures.md#hosted-inputs)) |
| Non-10x, companion & rescued sample tracking | `assets/sample_chemistry_overrides.tsv` (`skip`), `assets/samples.tsv` (`whitelist_rescue` for 46 rescued samples) |
| Cell Ranger alignment (`9.0.1`) | `workflows/upstream.nf:CELLRANGER_COUNT`, `CHECK_CELLRANGER` |

## Read preparation & hybrid reference

| Step | Implementation |
|---|---|
| R1 length (24–35 bp) & entropy heuristic + whitelist fallback | `bin/prepare_cellranger.py:analyze_read_structure`, `classify_fastq_files` (`--valid_r1_min`, `--valid_r1_max`, `--strict_10x_validation`); `bin/barcode_whitelist.py` |
| Chemistry auto-detection & overrides | `--chemistry auto` in `CELLRANGER_COUNT`; `assets/sample_chemistry_overrides.tsv`; recorded in `chemistry`, `chemistry_source`, and `chemistry_kit` ([metadata.md](metadata.md)) |
| Hybrid reference (GRCh38-2024-A + 8 HPV contigs, 202 sequences, `protein_coding`) | `workflows/reference.nf` (`PREP_HPV`, `MERGE_FASTAS`, `MERGE_GTFS`, `VALIDATE_FASTA`, `VALIDATE_GTF`, `CELLRANGER_MKREF`); `bin/prepare_hpv_reference.py:parse_pave_gff`, `build_gene_models`, `safe_gene_id`, `to_gtf`, `to_fasta`; `assets/hpv_types.tsv` |
| Overlapping viral isoforms (`E6*` in `E6`, `E2` in `E8^E2`) | `bin/prepare_hpv_reference.py:build_gene_models` |
| Sequence-level HPV strain verification | `bin/verify_hpv_strains.py:verify_contig`, `kmer_jaccard`, `load_canonicals`; `bin/assess_hybrid_reference.py:build_report`; `workflows/reference.nf:VERIFY_HPV_STRAINS`, `ASSESS_REFERENCE`, `PUBLISH_REFERENCE` ([reference.md](reference.md#strain-verification)) |
| Reference checksum manifest | `workflows/reference.nf:CREATE_MANIFEST` (`build_manifest.json`) |
| Position-sorted BAM retention | `--create_bam` (default `true`) in `CELLRANGER_COUNT` |

## Viral quantification

| Step | Implementation |
|---|---|
| Overlap-aware BAM counter | `bin/quantify_hpv_genes.py:main`; `workflows/upstream.nf:QUANTIFY_HPV_GENES`, `EXTRACT_HPV_GTF` (`assets/hpv_genes.gtf` fallback) |
| Mapping quality `>= 10` | `--min-mapq` (`--hpv_min_mapq`) in `bin/quantify_hpv_genes.py` |
| Per-sample strand detection (`0.75` dominance, `both` fallback) | `bin/quantify_hpv_genes.py:STRAND_DOMINANCE_RATIO`, `_read_is_sense_skip`, `--strand auto` |
| Per-(cell, gene) UMI deduplication on called cells | `bin/quantify_hpv_genes.py:main`, `load_barcode_whitelist` |
| Exon-aware multi-gene UMI assignment | `bin/quantify_hpv_genes.py:load_gtf`, `overlapping_genes` |
| Viral counts in ambient RNA removal | `bin/02_ambient_rna.py` corrects the full host + HPV matrix (`layers['decontaminated']` / `layers['counts']`; raw in `layers['counts_raw']`); `validation/v3_percell_tag.py` reads `layers['counts']` |
| Sample-level viral gates & UMI sweep | `validation/v3_concordance.py` (`any`, `ge1_cell`, `ge2_cell` on `>= 1` UMI and UMI sweep); `validation/v3_percell_tag.py` and `figures/fig4_hpv.py` (`>= 1` / `>= 2` cells with `>= 2` UMIs); `hpv_measured_status`, `hpv_status_flag` |
| Sensitivity by depth & saturation (Fig. 1e) | `validation/v3_chemistry.py`, `figures/fig1_pipeline.py` |
| Author vs measured HPV concordance | `validation/v3_concordance.py`, `hpv_concordance`, `hpv_expression_concordance.tsv` |

## Sample metadata

| Step | Implementation |
|---|---|
| Release tables & canonical fields | `metadata.tsv`, `metadata_master_full.tsv` ([metadata.md](metadata.md)); joined to `obs` in `bin/04_normalize_hvg.py` (`--downstream_sample_metadata`) |
| Atlas `obs` annotation & field dictionary | `release/annotate_atlas_obs.py`, `release/build_metadata_dictionary.py` ([release.md](release.md)) |
| Parallel author vs measured HPV labels | `hpv_status`, `hpv_measured_status`, `hpv_concordance`, `hpv_status_flag`; `validation/v3_concordance.py` |

## Integrated atlas construction

| Step | Implementation |
|---|---|
| Subset selection & seed 42 | `--downstream_samples` in `workflows/downstream.nf` ([`assets/atlas_samples.txt`](../assets/atlas_samples.txt)); `RANDOM_SEED = 42` in `scforge/config.py` |
| Per-sample adaptive QC (5 MADs + floors) | `bin/01_load_and_qc.py:adaptive_qc_filter`, `compute_qc_metrics`; `workflows/downstream.nf:LOAD_AND_QC` |
| Ambient RNA removal (CellBender) | `bin/02_ambient_rna.py:run_cellbender`, `build_cellbender_command`, `_resolve_expected_cells`; `AMBIENT_RNA` / `AMBIENT_RNA_CPU`; `containers/cellbender.def` |
| Doublet removal (Scrublet) | `bin/03_doublet_detection.py:run_scrublet`, `_raw_count_matrix`; `DOUBLET_DETECT` |
| Per-stage cell attrition (Fig. 1f) | `bin/10_compile_report.py:build_attrition_table`, `cohort_attrition_table` |
| Normalize to 10k + log1p, 3,000 Seurat v3 HVGs (`sample_id` batch), 50 PCs | `bin/04_normalize_hvg.py:normalize`, `select_hvg`, `run_pca`, `merge_samples`; `MERGE_AND_NORMALIZE` |
| Harmony & scVI integration (optional scANVI), `sample_id` batch key | `bin/05_integrate.py:run_harmony`, `run_scvi`, `run_scanvi`; `INTEGRATE` |
| Integration evaluation (60% mixing, 40% structure) | `bin/06_integration_eval.py:compute_overall_score`, `select_best_method`; `INTEGRATION_EVAL` |
| Post-hoc scIB benchmark (report only) | `bin/06b_integration_benchmark.py:compute_scib_panel`, `weighted_score`; `INTEGRATION_BENCHMARK` |
| 30-NN graph & multi-resolution Leiden (`0.3`–`2.0`; min cluster `0.1%`, silhouette `>= 0.05`) | `bin/07_cluster.py:run_leiden_multi_resolution`, `compute_silhouette_per_resolution`, `select_resolution_from_metrics`, `_selection_justification`; `CLUSTER` |
| Coarsened atlas clusters & keep mask | `release/finish_atlas/recluster.py:merge_clusters` (100-cell floor, Ward merge > 15 clusters), `release/finish_atlas/make_keep_mask.py` ([finish_atlas.md](finish_atlas.md)) |
| Annotation voters (marker score, HNSCC CellTypist, optional popV) | `bin/08_annotate.py:run_marker_scoring`, `empirical_score_cutoff`, `run_celltypist`, `run_popv`; `CELLTYPIST`, `MARKER_SCORE`, `POPV`; [celltypist_model.md](celltypist_model.md) |
| Ontology harmonization, consensus voting & Cohen's kappa | `bin/09_consensus.py:harmonize_label`, `assign_consensus`, `coarse_kappa_pairwise`; `CONSENSUS` |
| Level-2 immune subtyping | `validation/v1_immune_subtypes.py:main`, `faiss_leiden`, `gate_compartment`, `fast_auroc` ([validation.md](validation.md)) |
| 12-sample Numbat CNV calling (`malignant_call`) | `validation/numbat_12.py`, `assets/numbat_validation_samples.txt`, `containers/numbat.def`, `validation/append_validation_obs.py` |
| Full-cohort FAISS UMAP | Subsampled step-05 UMAP in `bin/05_integrate.py:compute_umap`; full-cohort `X_umap*` (`k = 50`, `min_dist = 0.3`, `random_state=None`) via `release/finish_atlas/faiss_umap.py` and `release/finish_atlas/write_atlas.py` |
| HTML report & Seurat v5 / BPCells export | `bin/10_compile_report.py:main`, `bin/export_seurat.py:export_seurat_bundle`, `bin/build_seurat_rds.R`; `COMPILE_REPORT`, `EXPORT_SEURAT`; `containers/seurat.def` |

## Data reuse & outputs

Cohort accessions are listed in `assets/samples.tsv` ([README, Data access](../README.md#data-access)); raw reads and BAMs are not redistributed.

| Artifact | Produced by |
|---|---|
| 388 Cell Ranger outputs | `workflows/upstream.nf` (`<outdir>/cellranger/<sample>/outs`) |
| `atlas_metadata_dictionary.{tsv,json}` | `release/run_release.sh` step 2 ([release.md](release.md)) |
| Per-cell viral UMI tables | `workflows/upstream.nf:QUANTIFY_HPV_GENES` (`hpv_quantification/<sample>_hpv_quant.csv`) |
| `final_atlas.h5ad`, `final_atlas.rds` | `workflows/downstream.nf` → `release/finish_atlas/` → `validation/append_validation_obs.py` → `release/annotate_atlas_obs.py` ([finish_atlas.md](finish_atlas.md)) |
