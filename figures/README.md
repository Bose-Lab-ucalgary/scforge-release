# 📊 figures/

Scripts that build figure caches and render the seven manuscript figures. See [`docs/figures.md`](../docs/figures.md) for environment details, memory requirements, and hosted inputs.

```bash
uv sync --extra figures
export HNSCOPE_RELEASE_DIR=/path/to/record    HNSCOPE_INPUTS_DIR=/path/to/record
export HNSCOPE_CACHE_DIR=/path/to/cache       HNSCOPE_OUT_DIR=/path/to/out

$PY scripts/fetch_inputs.py --dest "$HNSCOPE_INPUTS_DIR" --only figures
SBATCH_ARGS="--partition=<yours>" figures/render.sh --sbatch everything
figures/render.sh fig1                             # render one figure locally
```

`figures/render.sh` accepts `fig1`..`fig7`, `all` (all seven figures), `cache` (all caches), `everything` (caches + figures), or any single cache script name, with optional `--sbatch` and `--dry-run` flags. Figures read only from caches (< 1 min, <= 3 GB RAM), while atlas-scanning caches (`extract_atlas`, `extract_l2_markers`) take up to 3 min and 10 GB.

## Figures

Outputs go to `$HNSCOPE_OUT_DIR/Figure<N>_<name>.{pdf,svg,png}` (`HNSCOPE_DRAFT=1` writes 200 dpi PNGs only).

| Script | Figure | Inputs (plus `$HNSCOPE_RELEASE_DIR/metadata`) |
|---|---|---|
| `fig1_pipeline.py` | 1, pipeline & measurement design | `atlas/{01_qc,02_ambient,03_doublets}/stats`, `code_inputs/figure_inputs/sample_processing_summary.tsv`, cache `obs` & `hpv_pairwise_identity.csv`, `code_inputs/figure_inputs/{pipeline_steps.png,non10x_samples.tsv,genome.fa.fai}`, `code_inputs/validation_stats/v3_chemistry_*` |
| `fig2_resource.py` | 2, cohort resource | Release atlas (`obs` index via h5py), cache `obs`, `code_inputs/figure_inputs/headneck_tract.png` |
| `fig3_atlas.py` | 3, integrated atlas | Caches `obs`, `embeddings`, `annotation`, `percell_entropy`, `marker_expr` |
| `fig4_hpv.py` | 4, HPV quantification | `per_sample/*.tar.*` (viral tables), `code_inputs/validation_stats/v3_concordance_umi_sweep.tsv`, caches `obs`, `hpv_gene_atlas`, `hpv_compartment_overlap` (auto-builds `strain`, `persample`, `persample_strain`, `hpv16_gene` if absent) |
| `fig5_validation.py` | 5, validation & CNV | Caches `obs`, `cnv_cells_12`, `code_inputs/validation_stats/{loso_concordance,loso_per_compartment,marker_auroc,puram_transfer_concordance}.csv`, `hpv_percell_obs.parquet` |
| `fig6_reuse.py` | 6, downstream reuse | `atlas/07_cluster/stats`, caches `obs`, `embeddings`, `qc_obs`, `l2_markers`, `code_inputs/validation_stats/hpv_percell_obs.parquet` |
| `fig7_integration.py` | 7, batch integration | Caches `obs`, `embeddings`, `percell_entropy`, `integration_qc`, `code_inputs/validation_stats/scib_metrics.csv` |

Set `HNSCOPE_VALIDATION_STATS_DIR=<out>/validation/stats` to plot from your own validation run instead of the hosted stats ([`docs/validation.md`](../docs/validation.md)).

## Caches

Built into `$HNSCOPE_CACHE_DIR` in order by `figures/render.sh cache`:

| Script | Writes | Reads | Cost |
|---|---|---|---|
| `extract_atlas.py` | `obs`, `hpv_gene_atlas`, `hpv_compartment`, `marker_expr` | Atlas `obs`, `counts_raw` (streamed) | 6.5 GB, 3 min |
| `extract_annotation.py` | `annotation` | Atlas `obs` | 10 s |
| `extract_embeddings.py` | `embeddings` (aligned to `obs`) | Atlas `obsm` | 5 s |
| `extract_qc_obs.py` | `qc_obs` | Atlas `obs` | 12 s |
| `extract_l2_markers.py` | `l2_markers` | Atlas `counts_raw` (marker genes, streamed) | 9.9 GB, 3 min |
| `extract_cnv_cells.py` | `cnv_cells_12` | `code_inputs/numbat_out/*.cnv.h5ad` | 8 s |
| `extract_hpv_overlap.py` | `hpv_compartment_overlap` (Fig 4c) | `obs` cache, atlas `obs` index, viral tables of `per_sample/*.tar.*` | 1.1 GB, minutes (reads the xz archives, up to 8 in parallel) |
| `compute_percell_entropy.py` | `percell_entropy` (300k subsample) | Atlas `obsm` | 1.4 GB, 3 min |
| `compute_integration_qc.py` | `integration_qc`, `integration_qc_sensitivity` (Fig 7b) | Atlas `obsm`, release metadata | 1.2 GB, 1 min |
| `compute_hpv_identity.py` | `hpv_pairwise_identity.csv` (Fig 1d) | `code_inputs/figure_inputs/hpv_genomes.fa`, `assets/hpv_genes.gtf` | 1 min |
| `null_model_ilisi.py` | Prints empirical iLISI ceiling (`render.sh null_model_ilisi`) | Atlas `obsm` | 1 GB, 20 s |

Shared helpers live in `hnscope_style.py` (palettes, canvas layout, env loaders), `page_fit.py` (ink-based Nature column width fit), `svg_layers.py`, `oklch_palette.py`, and `audit_crop.py`.

Tests live in `tests/figures/` and `tests/test_integration_qc.py`.
