# 🧬 scforge-release

Nextflow and Python workflows to rebuild the **HNSCope** single-cell RNA-seq atlas of head and neck squamous cell carcinoma (HNSCC) with HPV quantification, and to redraw the figures for the data descriptor. This repository holds code, configuration, and small cohort tables only. 
> **Release record:** [10.5281/zenodo.24949993](https://doi.org/10.5281/zenodo.24949993). The test suite (including workflow stub runs), `reference.nf`, `upstream.nf` and `downstream.nf` run without it. `release/`, `validation/` and `figures/` read files of the record, which `scripts/fetch_inputs.py` downloads from the URLs in [`assets/hosted_inputs.tsv`](assets/hosted_inputs.tsv).

## 🗺️ Pipeline overview

The 388 cohort libraries span 13 public studies (375 from SRA/ENA, 13 from GSA-Human) and feed into the 310-sample integrated atlas. Each stage has its own entry point and guide.

| Stage | Entry point | Purpose | Docs |
|---|---|---|---|
| 1 | `workflows/reference.nf` | Build the hybrid GRCh38 + 8 HPV Cell Ranger reference and verify viral contigs | [docs/reference.md](docs/reference.md) |
| 2 | `workflows/upstream.nf` | Fetch reads, run Cell Ranger, and quantify per-cell HPV UMIs | [docs/upstream.md](docs/upstream.md) |
| 3 | `workflows/downstream.nf` | QC, CellBender, Scrublet, merge, integration, clustering, annotation, report, Seurat | [docs/downstream.md](docs/downstream.md) |
| 4 | `release/finish_atlas/run_finish_atlas.sh` | Coarsen Leiden clusters, build full-cohort UMAPs, and compute DE markers (in-place) | [docs/finish_atlas.md](docs/finish_atlas.md) |
| 5 | `release/run_release.sh` | Add the sample-level columns to `obs`, write field dictionary, export Seurat and CSV | [docs/release.md](docs/release.md), [docs/metadata.md](docs/metadata.md) |
| 6 | `figures/render.sh` | Build figure caches and render the seven manuscript figures | [docs/figures.md](docs/figures.md), [figures/README.md](figures/README.md) |
| | `validation/run_validation.sh` | Run annotation, HPV, and Numbat checks (`append_validation_obs.py` runs between 4 and 5) | [docs/validation.md](docs/validation.md) |

See [`docs/methods_map.md`](docs/methods_map.md) for a Methods-to-code index and [`containers/README.md`](containers/README.md) for the Apptainer recipes. *(In the codebase, the pipeline engine goes by its original name **ScForge**, while **HNSCope** refers to the atlas resource.)*

```
reference.nf ─► upstream.nf ─► downstream.nf ─► finish_atlas ─► validation/append ─► run_release.sh ─► figures/render.sh
(GRCh38+8 HPV)  (FASTQ → CR    (QC → atlas)     (clusters,      (validation obs)     (release files    (7 figures)
                 → HPV UMIs)                     UMAP, markers)                        & Seurat export)
```

## Sample subsets

| Subset | Count | Definition |
|---|---|---|
| Cohort | 388 | Libraries with a Cell Ranger matrix in [`assets/samples.tsv`](assets/samples.tsv) (out of 505 candidate experiments; 117 are non-10x or companion libraries) |
| In scope | 341 | Excludes 47 out-of-scope libraries (28 TCR/V(D)J libraries without GEX, 19 sorted or antigen-specific T-cell preparations) |
| Downstream run | 311 | Excludes 30 non-cancer/control samples outside the atlas scope |
| Atlas | 310 | Drops 1 sample below the 50-cell floor after QC and doublet filtering |

[`assets/atlas_samples.txt`](assets/atlas_samples.txt) lists the 310 atlas IDs (one per line). Pass `--downstream_samples assets/atlas_samples.txt` to rebuild that exact set, or omit it to process all Cell Ranger folders found.

## 📦 Release record layout

The data of the release is one record (`HNSCOPE_RELEASE_DIR`; 71 files, 46.7 GB). The same directory is `HNSCOPE_INPUTS_DIR`:

```
<record root>/
├── metadata/              metadata.tsv (388x39), metadata_master_full.tsv (505x54), study_summary.tsv, hpv_expression_concordance.tsv,
│                          hpv_strict_gate.tsv, atlas_metadata_dictionary.{tsv,json}, COLUMN_DICTIONARY.md
├── atlas/                 24.9 GB
│   ├── final_atlas.h5ad            14.1 GB   310 samples, 1,586,161 cells (X log-normalized, counts layers, embeddings, labels)
│   ├── final_atlas.rds             1.6 GB   Seurat v5 object, with load_atlas_seurat.R
│   ├── final_atlas_bpcells.tar.xz   8.6 GB   BPCells directory final_atlas_bpcells/ (unpack beside the .rds)
│   └── <stage>.tar.xz           01_qc ... 10_report, methods, dashboard_figures: statistics, figures and tables per stage
├── per_sample/            13 archives <study>.tar.xz: per sample filtered/raw feature-barcode matrices (.h5), metrics_summary.csv, <sample>_hpv_quant.csv
├── code_inputs/           reference, CellTypist model, Numbat outputs, validation statistics, figure inputs
├── MANIFEST.sha256        SHA-256 of every file
└── LICENSE                CC BY 4.0
```

The code reads the stage and per-sample archives directly (the members it needs are unpacked once into `HNSCOPE_CACHE_DIR`). Raw sequencing reads and BAMs are not part of the record; `upstream.nf` downloads the reads again and regenerates the BAMs.

## Install

Run everything **from the repository root** (`nextflow.config` relies on relative paths). Python 3.12 (`>=3.12,<3.13`) is required.

1. Install Nextflow `>=24.04` and Java `17–25` ([install guide](https://www.nextflow.io/docs/latest/install.html)). The pipeline is tested on Nextflow `25.10` (both default and `NXF_SYNTAX_PARSER=v2` parsers) with Java 23.
2. Create the Python 3.12 environment with [uv](https://docs.astral.sh/uv/):

   ```bash
   git clone <repo-url> scforge-release && cd scforge-release
   uv sync --extra figures          # creates Python 3.12 .venv from uv.lock
   PY=$(pwd)/.venv/bin/python       # pass this as --python_bin to workflows
   ```

   `uv.lock` pins the exact versions of numpy, scanpy, scvi-tools, harmonypy, and torch used for the atlas. Avoid running `uv lock --upgrade`, as newer `harmonypy` breaks step 05.
3. Build the CellBender, Seurat, and Numbat `.sif` images with Apptainer using [`containers/README.md`](containers/README.md), then pass their folder via `--containers_dir`.
4. Download and unpack Cell Ranger 9.0.1 from [10x Genomics](https://www.10xgenomics.com/support/software/cell-ranger/downloads), then pass its directory with `--cellranger_path` (or add it to `PATH`).
5. For `upstream.nf` only, make sure `sra-tools` (`prefetch`, `fasterq-dump`) and `aria2c` (GSA-Human) are on `PATH`.
6. A GPU is optional, though it speeds up CellBender, scVI, and popV considerably (see [Resources and runtime](#resources-and-runtime)).

Run a quick install sanity check without any data:

```bash
uv run pytest tests/test_repo_hygiene.py tests/test_dependencies.py -q
```

> 🌐 **Internet access:** Compute nodes need outbound network access for NCBI lookups (`reference.nf` unless `--verify_offline_cache` is set, and `upstream.nf`), FASTQ downloads, and CellTypist's built-in immune models on first run.

## Data access

| Input | Source | Consumer |
|---|---|---|
| Raw sequencing reads (388 libraries) | SRA/ENA (375 libraries, 12 studies) via `upstream.nf --start_step study`; GSA-Human `HRA003921` (13 libraries) via `bin/stage_gsa_study.py` ([GSA access guide](https://ngdc.cncb.ac.cn/gsa-human/document/GSA-Human_Request_Guide_for_Users_us.pdf)) | `upstream.nf` |
| Human reference `refdata-gex-GRCh38-2024-A` | [10x Genomics reference downloads](https://www.10xgenomics.com/support/software/cell-ranger/downloads#reference-downloads) | `reference.nf` |
| HPV genomes & annotations (8 types) | PaVE GFF3 files (`https://pave.niaid.nih.gov`), listed in [docs/reference.md](docs/reference.md) | `reference.nf` |
| Cell Ranger 9.0.1 | [10x Genomics downloads](https://www.10xgenomics.com/support/software/cell-ranger/downloads) | `reference.nf`, `upstream.nf` |
| Release record (atlas, metadata, per-sample files, code inputs) | [10.5281/zenodo.24949993](https://doi.org/10.5281/zenodo.24949993); files listed in [`assets/hosted_inputs.tsv`](assets/hosted_inputs.tsv) | `figures/`, `validation/`, `release/`, `downstream` |

The Numbat outputs were produced with the image `pkharchenkolab/numbat-rbase:v1.4.2@sha256:27d1ab4fba1a81ebe2d0a7191828c95f0a6ea8e9ee819a4534dc7000c31bb4e8`, which `containers/numbat.def` pulls. Most inputs of the record (validation stats, Numbat outputs, per-cell HPV tables, a rebuilt CellTypist model and reference) can be regenerated from code in this repo; only the figure artwork and `non10x_samples.tsv` cannot. Zenodo lists the files without folders and under descriptive names (for example `HNSCope_count_matrices_GSE139324.tar.xz`); `scripts/fetch_inputs.py` downloads each file from its `url` and places it at the `relpath` of `assets/hosted_inputs.tsv`, which restores the record layout (`per_sample/GSE139324.tar.xz`).

```bash
export HNSCOPE_RELEASE_DIR=/path/to/record HNSCOPE_INPUTS_DIR=/path/to/record   # one directory: the record root
$PY scripts/fetch_inputs.py --list
$PY scripts/fetch_inputs.py --dest "$HNSCOPE_INPUTS_DIR" --only figures   # groups: figures, validation, downstream, celltypist_training
```

### Environment variables

Scripts in `figures/`, `validation/`, and `release/` locate files through these environment variables (and fail fast naming any missing variable):

| Variable | Purpose | Used by |
|---|---|---|
| `HNSCOPE_RELEASE_DIR` | Root of the release record (`metadata/` + `atlas/`) | `figures/`, `validation/`, tests |
| `HNSCOPE_INPUTS_DIR` | Directory with `code_inputs/` and `per_sample/` (the record root; files downloaded by `fetch_inputs.py`) | `figures/`, `validation/` |
| `HNSCOPE_OUT_DIR` | Output directory for validation tables and rendered figures | `figures/`, `validation/` |
| `HNSCOPE_CACHE_DIR` | Intermediate parquet/table cache directory for figures | `figures/` |
| `HNSCOPE_METADATA_DIR` | Override metadata directory (defaults to `$HNSCOPE_RELEASE_DIR/metadata`) | `figures/`, `validation/` |
| `HNSCOPE_VALIDATION_STATS_DIR` | Override validation stats directory (defaults to `$HNSCOPE_INPUTS_DIR/code_inputs/validation_stats`) | `figures/` |
| `HNSCOPE_DRAFT`, `HNSCOPE_FONT_SCALE`, `HNSCOPE_TEXT_DUMP` | Optional figure flags (`1` for 200 dpi PNG only, font scale, text-extent dump) | `figures/` |
| `SCFORGE_CONTAINERS_DIR`, `SCFORGE_*_SIF` | Apptainer directory or explicit `.sif` paths (`SEURAT`, `NUMBAT`, `CELLBENDER`) | `release/`, `validation/`, step 02 |
| `SCFORGE_SEURAT_PROJECT` | Seurat project name (default `ScForge_HNSCC_atlas`) | `release/run_release.sh` |
| `SCFORGE_DOWNSTREAM_RUN`, `SCFORGE_REQUIRE_HEAVYDEPS` | Finished downstream run path and strict dependency flag for pytest | `tests/downstream/` |

## 🖥️ Cluster configuration

Workflows ship with no hardcoded queues, accounts, or site paths. Put scheduler settings in a git-ignored `site.config` in the repo root (modeled on [`conf/slurm.example.config`](conf/slurm.example.config)) and pass `-c site.config -profile site`:

```groovy
// site.config
profiles {
    site {
        apptainer.enabled = true
        process {
            executor       = 'slurm'
            queue          = 'my_cpu_partition'
            clusterOptions = '<your scheduler options, e.g. account>'
            withLabel: 'gpu' {
                cpus           = 16
                memory         = '256 GB'
                time           = '12h'
                queue          = 'my_gpu_partition'
                clusterOptions = '<your scheduler options> --gres=gpu:1'
            }
        }
    }
}
```

A few Nextflow details to keep in mind on HPC systems:

* **Use `-profile site` with `-c`.** Under Nextflow `NXF_SYNTAX_PARSER=v2`, passing `-c` hides profiles defined in `nextflow.config`, so define `apptainer.enabled = true` and your profile inside `site.config`. For single-machine runs, use `-profile local` instead.
* **`withLabel` / `withName` blocks replace rather than merge.** If you override a label from `conf/base.config`, repeat `cpus`, `memory`, and `time`. For small test cohorts, lower the 480–768 GB defaults using `withName` overrides ([docs/downstream.md#resources-and-scheduling](docs/downstream.md#resources-and-scheduling)).
* **CPU-only CellBender runs as `AMBIENT_RNA_CPU`.** Setting `--downstream_cellbender_cuda false` routes step 02 to `AMBIENT_RNA_CPU` (~35 h/sample on CPU), so raise its time limit if running CellBender without GPUs.
* **Use `$PY` and absolute paths.** Cluster nodes often default `python3` to system Python 3.6, and tasks run inside isolated work directories on shared filesystems. Always pass `--python_bin $PY` and absolute paths from the repo root.
* **HDF5 file locking.** `nextflow.config` exports `HDF5_USE_FILE_LOCKING=FALSE` to prevent concurrent-reader `BlockingIOError` on shared filesystems. Export it yourself if invoking `bin/` scripts manually.
* **Expected selector warnings.** `WARN: There's no process matching config selector` lines are normal because `conf/base.config` configures processes across all three workflows.

## ⚡ Quick start

Run these commands from the repository root with `$PY` and `HNSCOPE_INPUTS_DIR` exported.

### 1. Build the hybrid reference (~40 min, 64 GB)

```bash
nextflow run workflows/reference.nf -c site.config -profile site \
    --human_refdata /path/to/refdata-gex-GRCh38-2024-A \
    --pave_gff_dir /path/to/pave_gffs \
    --cellranger_path /path/to/cellranger-9.0.1 \
    --python_bin $PY --outdir /path/to/reference_out
```

See [docs/reference.md](docs/reference.md) for offline verification options.

### 2. Run upstream alignment & viral counting (days at full scale)

```bash
nextflow run workflows/upstream.nf -c site.config -profile site --start_step study \
    --samples assets/samples.tsv \
    --transcriptome /path/to/reference_out/GRCh38_HPV \
    --cellranger_path /path/to/cellranger-9.0.1 \
    --python_bin $PY --outdir /path/to/upstream_out
```

Use `--start_step sra|fastq|prepare|cellranger` for pre-staged inputs, or `--samples all` outside the 388-sample cohort ([docs/upstream.md](docs/upstream.md)).

### 3. Run the downstream atlas pipeline

```bash
$PY scripts/fetch_inputs.py --dest "$HNSCOPE_INPUTS_DIR" --only downstream
nextflow run workflows/downstream.nf -c site.config -profile site \
    --downstream_cellranger_dir /path/to/upstream_out \
    --containers_dir /path/to/containers \
    --downstream_samples assets/atlas_samples.txt \
    --downstream_celltypist_model "$HNSCOPE_INPUTS_DIR/code_inputs/celltypist_hnscc_coarse.pkl" \
    --downstream_sample_metadata "$HNSCOPE_RELEASE_DIR/metadata/metadata.tsv" \
    --python_bin $PY --outdir /path/to/downstream_out
```

Both `--downstream_celltypist_model` and `--downstream_sample_metadata` are optional. If your matrices lack `outs/raw_feature_bc_matrix.h5`, pass `--downstream_ambient_method none` to skip CellBender and keep uncorrected counts ([docs/downstream.md](docs/downstream.md)).

### 4. Finish clustering, full-cohort UMAPs, and markers (~70 min, 136 GB)

```bash
PYTHON=$PY release/finish_atlas/run_finish_atlas.sh /path/to/downstream_out
```

> ⚠️ `run_finish_atlas.sh` modifies `final_atlas.h5ad` in place, so copy the file first if you want to keep the raw workflow output ([docs/finish_atlas.md](docs/finish_atlas.md)).

### 5. Validate & package the release

```bash
# Run validation (below), append validation columns to a copy of the finished atlas, then package
cp /path/to/downstream_out/final_atlas.h5ad /path/to/atlas_validated.h5ad
$PY validation/append_validation_obs.py --atlas /path/to/atlas_validated.h5ad
PYTHON=$PY SCFORGE_SEURAT_SIF=/path/to/seurat.sif \
    release/run_release.sh --report-dir /path/to/downstream_out/10_report \
    /path/to/atlas_validated.h5ad "$HNSCOPE_RELEASE_DIR/metadata" /path/to/release_out
```

If you skip validation columns, pass `final_atlas.h5ad` directly to `release/run_release.sh` ([docs/release.md](docs/release.md)).

### 6. Smoke test all three workflows (no data required)

```bash
S=$(mktemp -d)
mkdir -p $S/refdata/fasta $S/refdata/genes $S/pave $S/ref $S/ready/SRX0000001 \
         $S/dn/S1/outs/filtered_feature_bc_matrix $S/dn/S2/outs/filtered_feature_bc_matrix
touch $S/refdata/fasta/genome.fa $S/refdata/genes/genes.gtf $S/cellranger \
      $S/dn/S1/outs/raw_feature_bc_matrix.h5 $S/dn/S2/outs/raw_feature_bc_matrix.h5 \
      $S/ready/SRX0000001/SRX0000001_S1_L001_R{1,2}_001.fastq.gz
chmod +x $S/cellranger
for t in HPV16 HPV18 HPV31 HPV33 HPV35 HPV45 HPV52 HPV58; do touch $S/pave/${t}REF.gff; done

nextflow run workflows/reference.nf  -profile local,test -stub --human_refdata $S/refdata --pave_gff_dir $S/pave --outdir $S/o1
nextflow run workflows/upstream.nf   -profile local,test -stub --start_step cellranger --cellranger_input_dir $S/ready --samples all --transcriptome $S/ref --cellranger_path $S --python_bin $PY --outdir $S/o2
nextflow run workflows/downstream.nf -profile local,test -stub --downstream_cellranger_dir $S/dn --outdir $S/o3
```

## ➕ Adding a new dataset

The atlas is rebuilt from scratch rather than extended by projection, because HVG selection, Harmony/scVI integration, and clustering change when new cells are added.

1. Append your libraries to a copy of `assets/samples.tsv` (or place `<sample>/*.fastq.gz` in a folder and use `--start_step fastq|prepare|cellranger --samples all`).
2. Run `workflows/upstream.nf` to generate Cell Ranger outputs and viral counts.
3. Add your samples to a metadata table with a `sample_id` column (matching [docs/metadata.md](docs/metadata.md) if running validation or figures).
4. Run `workflows/downstream.nf` with `--downstream_samples` covering `assets/atlas_samples.txt` plus your new IDs, followed by `run_finish_atlas.sh`, `validation/`, and `release/`.

## 📊 Figures & validation

Both `figures/` and `validation/` read from the release record via `HNSCOPE_*` environment variables ([docs/figures.md](docs/figures.md), [docs/validation.md](docs/validation.md)).

```bash
export HNSCOPE_RELEASE_DIR=/path/to/record   HNSCOPE_INPUTS_DIR=/path/to/record
export HNSCOPE_CACHE_DIR=/path/to/cache       HNSCOPE_OUT_DIR=/path/to/out

# Validation
$PY scripts/fetch_inputs.py --dest "$HNSCOPE_INPUTS_DIR" --only validation
PYTHON=$PY validation/run_validation.sh cheap                                       # quick checks (~30 GB RAM for percell_tag)
SBATCH_ARGS="--partition=<yours>" PYTHON=$PY validation/run_validation.sh --sbatch all

# Figures
$PY scripts/fetch_inputs.py --dest "$HNSCOPE_INPUTS_DIR" --only figures
SBATCH_ARGS="--partition=<yours>" PYTHON=$PY figures/render.sh --sbatch everything  # caches + Figure1..Figure7
PYTHON=$PY figures/render.sh fig3                                                   # single figure locally
```

## Resources and runtime

Measured on a 3-sample subset (2.5k–4k cells/sample) and from Nextflow traces of a full 311-sample (1.59M-cell) run. Resource defaults live in `conf/base.config`.

| Step | Measured footprint |
|---|---|
| `reference.nf` (`cellranger mkref`) | ~40 min, ~60 GB RAM, 8 CPUs (`--memgb 64`) |
| `upstream.nf` (`cellranger count`) | Configured at 16 CPUs, 160 GB (escalates on retry), 48 h limit |
| `downstream.nf` CellBender (GPU) | 13–16 min (3-sample); 26 min median, up to 2 h (full run); 8 GB median, 35 GB peak (~35 h on CPU) |
| `downstream.nf` (3 samples, no CellBender) | 20 tasks, ~35 min, 8 cores / 16 GB |
| `downstream.nf` cohort steps (1.59M cells) | Merge 401 GB, CellTypist 448 GB, marker score 288 GB, consensus 608 GB, cluster 222 GB, integrate 216 GB (9 h GPU), popV 207 GB, report 206 GB |
| `release/finish_atlas` | 70 min, 136 GB peak ([docs/finish_atlas.md#resources](docs/finish_atlas.md#resources)) |
| `release/run_release.sh` | 32 min, 90 GB peak, 8 CPUs (request 120 GB) |
| Figure caches & scripts | Caches <= 3 min / <= 10 GB; each figure < 1 min / < 3.1 GB |

A full cohort build needs a node with >= 640 GB RAM, ideally one GPU for CellBender and scVI, and ~33 TB of temporary upstream disk (~14 TB raw FASTQ + 11 TB prepared FASTQ + 7.4 TB Cell Ranger + BAMs, which can be removed after viral counting) plus ~0.5 TB for downstream outputs.

> 🎲 **Determinism:** Scrublet uses seed 42 (exact on one machine, minor numerical drift on borderline cells across CPUs/BLAS). GPU steps (CellBender, scVI) and the full-cohort FAISS UMAP (`random_state=None`) are not bit-reproducible, whereas clustering, keep masks, and marker tables are deterministic given the atlas ([docs/downstream.md#reproducibility](docs/downstream.md#reproducibility), [docs/finish_atlas.md#determinism](docs/finish_atlas.md#determinism)).

## Tests

```bash
uv run pytest -q
```

This runs all unit tests, hygiene checks (`tests/test_repo_hygiene.py`), dependency checks, real Harmony/scVI smoke checks (`tests/downstream/test_integrate_real.py`), and workflow stub runs under both Nextflow parsers (submit as a batch job on a cluster). Release integration tests skip automatically unless `HNSCOPE_RELEASE_DIR` is set.

## 📁 Repository layout

```
workflows/   reference.nf, upstream.nf, downstream.nf          conf/        base, local, test, slurm example
bin/         pipeline step scripts                            scforge/     shared Python helpers
validation/  Technical Validation scripts + launcher            release/     finish_atlas/, obs annotation, dictionary, Seurat
containers/  Apptainer recipes                                  figures/     caches, figure scripts, launcher
assets/      samples.tsv, atlas_samples.txt, hpv_types, GTF, hosted_inputs.tsv
docs/        per-stage guides + methods map                     tests/       unit and workflow tests
scripts/     fetch_inputs.py, CellTypist reference builder & trainer
```

## 📝 Citation & License

Cite via [`CITATION.cff`](CITATION.cff). See [`CHANGELOG.md`](CHANGELOG.md) for release notes. Released under the MIT License ([`LICENSE`](LICENSE)).
