# ✅ Technical Validation

`validation/` runs the annotation reliability, viral concordance, and Numbat copy-number checks against the atlas (`final_atlas.h5ad`) and release metadata tables. Results are written as summary tables under `<out>/validation/stats/` and consumed by `figures/`.

```
final_atlas.h5ad ──► annotation   consensus_tiers  immune_subtypes  marker_auroc  per_study  loso  puram_transfer  scib
release metadata ─► HPV          concordance  percell_tag  gsa_recheck  tme_contrast  chemistry  strain
Cell Ranger BAMs ──► panel        numbat (12 samples)  ──►  tropism   (+ append: write columns to atlas copy)
                                                           report      validation_summary.md
```

## 🔧 Inputs & environment

Scripts read paths from environment variables (or matching CLI flags) and fail naming any missing variable:

| Variable | CLI flag | Meaning |
|---|---|---|
| `HNSCOPE_RELEASE_DIR` | `--atlas FILE` | Root of the release record (`$HNSCOPE_RELEASE_DIR/atlas/final_atlas.h5ad`) |
| `HNSCOPE_METADATA_DIR` | `--meta-dir DIR` | Metadata tables directory (default `$HNSCOPE_RELEASE_DIR/metadata`, checked via `scforge/release_tables.py`) |
| `HNSCOPE_INPUTS_DIR` | | Record root (`code_inputs/` is read; details below) |
| `HNSCOPE_OUT_DIR` | `--out-dir DIR` | Output root (`<out>/validation/`) |

To validate a newly built atlas, pass `--atlas <outdir>/final_atlas.h5ad` alongside `--meta-dir` pointing to the release metadata tables. Dependencies match `pyproject.toml` (`uv sync`).

## 🚀 Running

```bash
export HNSCOPE_RELEASE_DIR=/path/to/release   HNSCOPE_OUT_DIR=/path/to/out   HNSCOPE_INPUTS_DIR=/path/to/inputs

validation/run_validation.sh cheap                                       # quick steps (note: percell_tag needs ~29 GB RAM)
validation/run_validation.sh all                                         # full annotation + HPV + report sequence
SBATCH_ARGS="--partition=<yours>" validation/run_validation.sh --sbatch all
validation/run_validation.sh --dry-run --sbatch loso scib                # print commands only
```

Use `-- <args>` to pass flags to every step (for example `-- --atlas /path/final_atlas.h5ad`). Obs-only steps finish in under 3 min using <= 1.4 GB RAM (`percell_tag` streams `layers[counts]` and peaks at 29 GB). Steps whose validation gate fails exit `1` after writing their outputs, so SLURM shows `FAILED` while `afterany` chains continue through `report`. In `all`, `immune_subtypes` runs before `marker_auroc` and `tme_contrast` because both read its L2 labels when present.

| Step | Script | Reads | CPUs | Memory | Time | Notes |
|---|---|---|---|---|---|---|
| `consensus_tiers` | `v1_consensus_tiers.py` | obs | 2 | 8G | 0.5 h | |
| `immune_subtypes` | `v1_immune_subtypes.py` | obs, `X`, `obsm[X_scVI]` | 16 | 128G | 4 h | Needs `faiss`, `leidenalg`, `igraph` |
| `marker_auroc` | `v2_marker_auroc.py` | obs, `X` | 8 | 128G | 3 h | |
| `per_study` | `v2_per_study.py` | obs | 1 | 4G | 0.5 h | |
| `loso` | `v2_loso.py` | obs, `X` | 16 | 360G | 8 h | CPU-bound CellTypist SGD training |
| `puram_transfer` | `v2_puram_transfer.py` | obs, `X`, reference | 8 | 128G | 3 h | |
| `scib` | `v2_scib.py` | obs, `obsm` | 12 | 128G | 4 h | `scib-metrics` on 250k seeded subsample |
| `concordance` | `v3_concordance.py` | obs, metadata | 2 | 8G | 0.5 h | |
| `percell_tag` | `v3_percell_tag.py` | obs, `layers[counts]` | 4 | 48G | 1 h | Chunked (`V3_PERCELL_CHUNK`, default 200000) |
| `gsa_recheck` | `v3_gsa_recheck.py` | obs, metadata | 2 | 8G | 0.5 h | |
| `tme_contrast` | `v3_tme_contrast.py` | obs, metadata | 2 | 8G | 0.5 h | |
| `chemistry` | `v3_chemistry.py` | obs, metadata | 2 | 8G | 0.5 h | |
| `strain` | `v3_strain_pc.py` | obs | 2 | 8G | 0.5 h | |
| `numbat` | `numbat_12.py` | atlas sample cells, BAM, image | 16 | 480G | 24 h | Array task per sample (`--array=1-12%3`) |
| `tropism` | `v3_tropism.py` | `hpv_percell_obs.parquet`, `numbat_out/` | 4 | 32G | 1 h | Needs `percell_tag` and `numbat` |
| `append` | `append_validation_obs.py` | stats parquets, `numbat_out/` | 4 | 64G | 2 h | Modifies `--atlas` in place (pass a copy) |
| `report` | `build_validation_report.py` | all summary JSONs/tables | 2 | 8G | 0.5 h | |

## Scripts

Summary of validation scripts and the manuscript figure panels consuming their outputs (numbers live in the generated tables and `validation_summary.md`):

| Script | What it computes | Figure panels |
|---|---|---|
| `v1_consensus_tiers.py` | Per-cell agreement of marker score and two read-outs of the custom HNSCC CellTypist model (gated majority-voted and raw): tiers, Fleiss-type kappa, per-compartment shares | |
| `v2_loso.py` | Leave-one-study-out CellTypist transfer across atlas studies | 5a |
| `v2_marker_auroc.py` | Canonical marker one-vs-rest AUROC against atlas labels | 5b |
| `v2_puram_transfer.py` | Smart-seq2 external transfer (Puram 2017): recall per powered class | 5b |
| `v2_per_study.py` | Per-study compartment proportions, Wilson intervals, and presence counts | 3b |
| `v1_immune_subtypes.py` | Level-2 immune subclustering and marker-based subtype gating | 6a–d |
| `v2_scib.py` | `scib-metrics` benchmark on `X_scVI` and `X_harmony` (`sample_id` and `study_accession` batch keys) | 7c |
| `v3_strain_pc.py` | Measured HPV strain presence across atlas samples | 4a |
| `v3_concordance.py` | Author-reported HPV status vs measured viral UMIs across thresholds and UMI sweep | 4d, 4f |
| `v3_gsa_recheck.py` | per-sample HPV detection for the `HRA003921` samples | |
| `v3_chemistry.py` | HPV detection sensitivity in author-positive libraries by 10x kit, saturation, and depth | 1e |
| `v3_percell_tag.py` | Per-cell viral UMI totals from `layers['counts']` and infected-cell calls (`>= 2` UMIs in samples with `>= 2` such cells) | 5c, 6f |
| `v3_tme_contrast.py` | HPV+ vs HPV− compartment proportions (Mann-Whitney, BH FDR; pools all tissue types) | 5e (figure restricts to tumor tissue) |
| `numbat_12.py` | Numbat allele-specific CNV calls on the 12-sample panel (`malignant_call` = epithelial and aneuploid) | 5d |
| `v3_tropism.py` | Infected cell enrichment across Numbat compartments | 5c |
| `append_validation_obs.py` | Writes `consensus3_*`, `l2_*`, `hpv_cell_infected`, and `malignant_call` into an atlas copy | |
| `build_validation_report.py` | Aggregates all step JSONs and tables into `validation_summary.md` | |

## Outputs

Tables are written to `<out>/validation/stats/` unless noted (quick-look diagnostic plots go to `figures/`).

| Script | Output files | Notes |
|---|---|---|
| `v1_consensus_tiers.py` | `consensus_tiers_per_compartment.csv`, `consensus_tiers_summary.json`, `consensus3_obs.parquet` | Positional (atlas row order) |
| `v1_immune_subtypes.py` | `l2_subtype.parquet`, `l2_composition.csv`, `l2_subtype_gate.csv` | Positional |
| `v2_marker_auroc.py` | `marker_auroc.csv` | |
| `v2_per_study.py` | `per_study_compartment_proportions.csv`, `compartment_study_robustness.csv` | |
| `v2_loso.py` | `loso_concordance.csv`, `loso_per_compartment.csv` | |
| `v2_puram_transfer.py` | `puram_transfer_concordance.csv`, `puram_transfer_summary.json` | |
| `v2_scib.py` | `scib_metrics.csv` | |
| `v3_concordance.py` | `v3_concordance_confusion.tsv`, `v3_concordance_gates.tsv`, `v3_concordance_umi_sweep.tsv`, `v3_concordance_summary.json` | |
| `v3_percell_tag.py` | `hpv_percell_obs.parquet`, `hpv_percell_per_sample.tsv`, `v3_percell_summary.json` | Atlas order, keyed by `(sample_id, cell_id)` |
| `v3_gsa_recheck.py` | `v3_gsa_hra003921_per_sample.tsv`, `v3_gsa_summary.json` | |
| `v3_tme_contrast.py` | `v3_tme_per_sample_proportions.tsv`, `v3_tme_contrast_L1.tsv`, `v3_tme_contrast_L2.tsv`, `v3_tme_summary.json` | L2 written when `l2_subtype.parquet` exists |
| `v3_chemistry.py` | `v3_chemistry_per_sample.tsv`, `v3_chemistry_by_chemistry.tsv`, `v3_chemistry_by_saturation.tsv`, `v3_chemistry_by_depth.tsv`, `v3_chemistry_summary.json` | |
| `v3_strain_pc.py` | `v3_strain_presence.tsv`, `v3_strain_summary.json` | |
| `v3_tropism.py` | `v3_tropism_by_group.tsv`, `v3_tropism_summary.json` | |
| `numbat_12.py` | `numbat_out/<sample>.cnv.h5ad` | Written under `<out>/validation/` |
| `append_validation_obs.py` | `consensus3_label`, `consensus3_conf`, `consensus3_nagree`, `l2_subtype`, `l2_compartment`, `hpv_cell_infected`, `malignant_call` | Written in place to `--atlas` |
| `build_validation_report.py` | `validation_summary.md` | Written under `<out>/validation/` |

### Files the figures read

| File | Read by |
|---|---|
| `v3_chemistry_per_sample.tsv`, `v3_chemistry_by_depth.tsv`, `v3_chemistry_by_saturation.tsv` | Fig. 1 (panel e) |
| `v3_concordance_umi_sweep.tsv` | Fig. 4 (panel f) |
| `loso_concordance.csv`, `loso_per_compartment.csv`, `marker_auroc.csv`, `puram_transfer_concordance.csv` | Fig. 5 |
| `hpv_percell_obs.parquet` | Fig. 5, Fig. 6 |
| `scib_metrics.csv` | Fig. 7 |
| `numbat_out/<sample>.cnv.h5ad` | Fig. 5 (via `figures/extract_cnv_cells.py`) |

## Hosted inputs

The validation inputs are files of the release record, listed in [`assets/hosted_inputs.tsv`](../assets/hosted_inputs.tsv) (see [figures.md](figures.md#hosted-inputs)) and downloaded to `$HNSCOPE_INPUTS_DIR` via `scripts/fetch_inputs.py`:

| Input | Path under `$HNSCOPE_INPUTS_DIR` | Consumer |
|---|---|---|
| Harmonized HNSCC reference (`GSE103322` + `GSE164690`) | `code_inputs/hnscc_harmonized_reference.h5ad` | `puram_transfer` |
| Numbat Apptainer image (`cellsnp-lite`, Eagle2, samtools, 1000G ref): not part of the record; build it from `containers/numbat.def` (`pkharchenkolab/numbat-rbase:v1.4.2`, pinned by manifest digest in [`containers/README.md`](../containers/README.md)) | `$SCFORGE_NUMBAT_SIF` | `numbat` (`--sif`) |
| Precomputed Numbat `.cnv.h5ad` outputs (12 panel samples) | `code_inputs/numbat_out/<sample>.cnv.h5ad` | `tropism`, `append`, `report`, Fig. 5 |

The 12 Cell Ranger BAMs (~320 GB) are not hosted. To recompute Numbat calls from scratch, restrict `assets/samples.tsv` to the panel in [`assets/numbat_validation_samples.txt`](../assets/numbat_validation_samples.txt), run `workflows/upstream.nf` (`--create_bam true`), and pass `--cellranger-dir`:

```bash
awk -F'\t' 'NR==FNR{ids[$1];next} FNR==1 || ($1 in ids)' assets/numbat_validation_samples.txt assets/samples.tsv > panel_samples.tsv
nextflow run workflows/upstream.nf -c site.config -profile site --start_step study --samples panel_samples.tsv \
    --transcriptome /path/to/reference_out/GRCh38_HPV --cellranger_path /path/to/cellranger-9.0.1 --python_bin $PY \
    --outdir /path/to/panel_out
$PY validation/numbat_12.py --index 1 --cellranger-dir /path/to/panel_out/cellranger --sif /path/to/numbat.sif
```

If you use the precomputed hosted outputs instead, link them into your output directory:

```bash
ln -s "$HNSCOPE_INPUTS_DIR/code_inputs/numbat_out" "$HNSCOPE_OUT_DIR/validation/numbat_out"
```

## 🧬 The 12-sample Numbat panel

[`assets/numbat_validation_samples.txt`](../assets/numbat_validation_samples.txt) lists the 12 epithelial-rich panel samples in `--index N` order. Each sample runs `pileup_and_phase.R` inside the Numbat container against its Cell Ranger BAM, pairs those phased SNPs with `layers[counts]`, uses the sample's immune and stromal cells (falling back to `ref_hca` below 50 cells) as the diploid reference, runs `run_numbat(gamma = 20)`, and classifies epithelial cells with `p_cnv >= 0.5` as `malignant` (otherwise `normal_epithelial`; non-epithelial cells retain their compartment label).
