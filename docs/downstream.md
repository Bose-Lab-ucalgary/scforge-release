# 🔬 Downstream: Cell Ranger outputs to the atlas

`workflows/downstream.nf` takes per-sample Cell Ranger `outs/` directories from [`workflows/upstream.nf`](upstream.md) through QC, ambient RNA removal, doublet detection, merging, batch integration, Leiden clustering, cell-type annotation, HTML reporting, and Seurat v5 export.

```
<sample>/outs ──► 01 QC ──► 02 ambient ──► 03 doublets ──┐ (per sample)
                                                         ▼
 04 merge + norm ──► 05 integrate ──► 06 evaluate ──► 07 cluster ──┬─► 08 CellTypist ─┐
                                                                   ├─► 08 popV ───────┼─► 09 consensus ──► final_atlas.h5ad
                                                                   └─► 08 marker score┘        │
                                                     06b benchmark (report only) ◄─────────────┤
                                                     10 report ◄───────────────────────────────┤
                                                     10 Seurat export ◄────────────────────────┘ final_atlas.rds
```

## 🧰 Requirements

* **Nextflow `>=24.04` & Java `17–25`** (tested on 25.10 under both default and `NXF_SYNTAX_PARSER=v2`).
* **Python 3.12 (`>=3.12,<3.13`)** built from `uv.lock` (`uv sync`), passed via `--python_bin`.
* **Apptainer images** (`--containers_dir`, see [`containers/README.md`](../containers/README.md)): `cellbender_0.3.0.sif` (step 02) and `seurat.sif` (step 10).
* **GPU (recommended)** for CellBender (~15–90 min/sample on GPU vs ~35 h on CPU), scVI, and popV.
* **CellTypist HNSCC model** (`--downstream_celltypist_model`, [`celltypist_model.md`](celltypist_model.md)); without it, only built-in immune models run.

## 🚀 Quick start

```bash
nextflow run workflows/downstream.nf \
    --downstream_cellranger_dir /path/to/upstream_out \
    --containers_dir /path/to/containers \
    --downstream_samples assets/atlas_samples.txt \
    --downstream_celltypist_model /path/to/celltypist_hnscc_coarse.pkl \
    --downstream_sample_metadata  /path/to/sample_metadata.tsv \
    --python_bin /path/to/venv/bin/python \
    --outdir /path/to/downstream_out \
    -c site.config -profile site
```

To run the 310-sample atlas subset, pass `--downstream_samples assets/atlas_samples.txt` ([README](../README.md#sample-subsets)).

### Smoke test

```bash
S=$(mktemp -d); mkdir -p $S/S1/outs/filtered_feature_bc_matrix $S/S2/outs/filtered_feature_bc_matrix
touch $S/S1/outs/raw_feature_bc_matrix.h5 $S/S2/outs/raw_feature_bc_matrix.h5
nextflow run workflows/downstream.nf -profile local,test -stub --downstream_cellranger_dir $S --outdir $S/out
```

## 📥 Inputs & outputs

| Input | Notes |
|---|---|
| `--downstream_cellranger_dir` | Directory tree holding `<sample>/outs/filtered_feature_bc_matrix` (plus `outs/raw_feature_bc_matrix.h5` for CellBender). Duplicate sample IDs keep the first sorted match and warn. |
| `--downstream_samples` | `all` (default), comma-separated IDs, or a file of IDs (`assets/atlas_samples.txt` or TSV/CSV with `sample_id`). Missing requested IDs raise an error. |
| `--downstream_sample_metadata` | Optional TSV/CSV with `sample_id` and clinical columns attached to `obs` in step 04. |
| `--downstream_hnscc_reference` | Optional labelled `.h5ad` reference for popV (`Unknown` when omitted). |
| `--downstream_celltypist_model` | Optional HNSCC CellTypist `.pkl` ([model card](celltypist_model.md)). |

If matrices lack `HPV<digits>_<gene>` features, viral counts remain 0 and the pipeline completes normally (`tests/downstream/test_no_hpv_features.py`).

Outputs under `<outdir>/` (`results/downstream` by default):

* `final_atlas.h5ad` holds QC-passing cells with log-normalized `X`, `counts` (ambient-corrected) and `counts_raw` in `layers`, embeddings, clusters, and annotation columns.
* `final_atlas.rds`, `final_atlas_bpcells/`, and `load_atlas_seurat.R` provide the BPCells-backed Seurat v5 export (keep `final_atlas_bpcells/` next to `.rds`).
* `01_qc/`..`09_consensus/`, `06b_integration_benchmark/`, `10_report/downstream_report.html`, and `10_seurat/manifest.json` store per-stage objects (`--publish_mode copy|symlink|link`), stats, and figures.

## ⚙️ Pipeline steps

| Step | Script | Summary | Implementation notes |
|---|---|---|---|
| 01 `LOAD_AND_QC` | `bin/01_load_and_qc.py` | Per-sample adaptive QC | 5-MAD log1p thresholds + hard floors (200 genes, 500 UMIs, 20% MT); 0-cell samples are dropped and logged |
| 02 `AMBIENT_RNA` | `bin/02_ambient_rna.py` | CellBender `remove-background` | Runs on `raw_feature_bc_matrix.h5` with `--expected-cells` estimated automatically; HPV features are corrected with the host matrix; 3 escalating attempts. Routes to `AMBIENT_RNA_CPU` when `--downstream_cellbender_cuda false` or `none` |
| 03 `DOUBLET_DETECT` | `bin/03_doublet_detection.py` | Scrublet per sample | Runs on raw counts rather than smoothed CellBender output so auto-thresholding remains stable |
| 04 `MERGE_AND_NORMALIZE` | `bin/04_normalize_hvg.py` | Outer-join merge, norm, HVG, PCA | Preserves per-strain HPV metadata on `var` |
| 05 `INTEGRATE` | `bin/05_integrate.py` | Harmony and scVI (optional scANVI) | Checkpoints saved in `05_integrate/checkpoint` |
| 06 `INTEGRATION_EVAL` | `bin/06_integration_eval.py` | Label-free mixing/structure eval | Selects the primary `X_integrated` embedding |
| 07 `CLUSTER` | `bin/07_cluster.py` | Multi-resolution Leiden | Picks the finest resolution with min cluster >= 0.1% and mean silhouette >= 0.05 (else best silhouette) |
| 08 `CELLTYPIST`, `POPV`, `MARKER_SCORE` | `bin/08_annotate.py` | Three annotation voters | Primary HNSCC CellTypist model + marker scoring (`--marker-unknown-gate floor` or `margin`); popV writes `Unknown` without a reference |
| 09 `CONSENSUS` | `bin/09_consensus.py` | Ontology harmonization & voting | Maps labels to coarse ontology with agreement tiers |
| 06b `INTEGRATION_BENCHMARK` | `bin/06b_integration_benchmark.py` | Full scIB panel | Evaluates against `consensus_coarse` (report only) |
| 10 `EXPORT_SEURAT`, `COMPILE_REPORT` | `bin/export_seurat.py`, `bin/build_seurat_rds.R`, `bin/10_compile_report.py` | Seurat export & HTML report | Malignant CNV calls live separately in `validation/` |

## 🎛️ Parameters

Defaults live in `nextflow.config`:

| Parameter | Default | Description |
|---|---|---|
| `downstream_cellranger_dir` | `<set me>` | Cell Ranger input directory |
| `downstream_results_dir` / `--outdir` | `results/downstream` | Output directory |
| `downstream_samples` | `all` | Sample filter |
| `downstream_qc_nmads`, `_min_genes`, `_min_counts`, `_max_mito` | `5`, `200`, `500`, `20` | Step 01 QC thresholds |
| `downstream_ambient_method` | `cellbender` | `cellbender` or `none` |
| `containers_dir` | `<repository>/containers` | Directory holding `.sif` images |
| `downstream_cellbender_sif`, `_epochs`, `_cuda` | `<containers_dir>/cellbender_0.3.0.sif`, `150`, `true` | CellBender container & GPU toggle |
| `downstream_hvg_n_genes`, `_n_pcs`, `_n_neighbors` | `3000`, `50`, `30` | Normalization & neighbor graph |
| `downstream_integration_methods`, `_batch_key`, `_label_key` | `harmony,scVI`; `sample_id`; `consensus_coarse` | Integration & evaluation keys |
| `downstream_scvi_n_latent`, `_n_epochs` | `30`, `400` | scVI dimensions & max epochs |
| `downstream_leiden_resolutions` | `0.3,0.5,0.8,1.0,1.5,2.0` | Step 07 Leiden grid |
| `downstream_doublet_expected_rate`, `_use_solo` | `0.08`, `false` | Scrublet rate & optional SOLO diagnostics |
| `downstream_celltypist_model`, `_hnscc_reference` | `<set me>` | Step 08 model & popV reference |
| `downstream_marker_unknown_gate` | `floor` | Marker Unknown gate (`floor` or `margin`) |
| `downstream_export_seurat`, `_seurat_sif`, `_seurat_project` | `true`, `<containers_dir>/seurat.sif`, `ScForge_HNSCC_atlas` | Seurat export options |
| `python_bin` | `python3` | Python 3.12 interpreter (checked at launch unless `-stub`) |

## Resources and scheduling

`conf/base.config` sizes cohort-wide steps for the full 1.59M-cell atlas (override with `withName` for smaller cohorts):

| Label | Processes | Base allocation | Measured full-atlas peak |
|---|---|---|---|
| `low_memory` | `LOAD_AND_QC`, `DOUBLET_DETECT`, `AMBIENT_RNA_CPU` | 4 CPUs, 16 GB, 2 h (`AMBIENT_RNA_CPU`: 8 CPUs, 32 GB, 2–6 h) | 0.8–1.1 GB median, 4.6–7.2 GB max (~1 min) |
| `high_memory` | `MERGE_AND_NORMALIZE`, `INTEGRATION_EVAL`, `INTEGRATION_BENCHMARK`, `CLUSTER`, `CELLTYPIST`, `MARKER_SCORE`, `CONSENSUS`, `EXPORT_SEURAT`, `COMPILE_REPORT` | 16 CPUs, 768 GB, 24 h | 205–608 GB (`CONSENSUS` 608 GB, `CELLTYPIST` 448 GB, `MERGE` 401 GB, `MARKER_SCORE` 288 GB / 16 h) |
| `gpu` | `AMBIENT_RNA`, `INTEGRATE`, `POPV` | `AMBIENT_RNA`: 4 CPUs, 64–128 GB, 2–6 h; `INTEGRATE`/`POPV`: 16 CPUs, 480 GB, 24 h | `AMBIENT_RNA` 7.7 GB med / 35 GB max (26 min med, 2 h max); `INTEGRATE` 216 GB (9 h); `POPV` 207 GB (1.4 h) |

CellBender's bundled PyTorch supports CUDA compute capabilities up to 8.6 (V100/A100/L40); H100 GPUs need a rebuilt image. For scVI/popV, verify GPU support in your environment (`python -c "import torch; print(torch.cuda.get_arch_list())"`). When running CellBender on CPU (`--downstream_cellbender_cuda false`), increase the walltime limit on **`AMBIENT_RNA_CPU`**.

## Reproducibility

* **Seeds & numerics:** Scrublet uses seed 42 on raw counts and is identical across runs on one machine, though borderline doublet scores can shift slightly across CPU/BLAS stacks.
* **Environment:** `uv.lock` pins Python 3.12.11, anndata 0.12.10, scanpy 1.12, numpy 2.4.4, scipy 1.17.1, scikit-learn 1.8.0, scvi-tools 1.4.2, harmonypy 0.2.0, celltypist 1.7.1, scrublet 0.2.3, popv 0.6.0, and pandas 2.3.3.
* **CellBender & clustering:** Step 02 always uses `sc.read_10x_h5` and lets CellBender estimate expected cells automatically (`uns["ambient_correction"]` logs Cell Ranger's count for provenance). Step 07 records raw Leiden selection in `07_cluster/stats/selected_resolution.json`; coarsened clusters and marker tables are written afterward by [`release/finish_atlas`](finish_atlas.md).

## 🧪 Tests

```bash
uv run pytest tests/downstream tests/test_downstream_workflow.py
```
