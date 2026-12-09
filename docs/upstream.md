# 🌊 Upstream: reads to Cell Ranger to HPV counts

`workflows/upstream.nf` takes the 388 libraries in `assets/samples.tsv` from public reads (SRA/ENA and GSA-Human) through Cell Ranger 9.0.1 and per-cell HPV UMI quantification against the hybrid reference from [`workflows/reference.nf`](reference.md).

```
reads ──► validate ──► prepare ──► screen ──► cellranger count ──► HPV UMI counts
          FASTQ       R1/R2 roles  10x gate   <outdir>/cellranger  <outdir>/hpv_quantification
                      + whitelist
                        rescue
```

## 🧰 Requirements

* **Nextflow `>=24.04` & Java `17–25`** (tested on Nextflow 25.10 under both default and `NXF_SYNTAX_PARSER=v2`).
* **Cell Ranger 9.0.1** (checked up front by `CHECK_CELLRANGER`, which stops immediately if missing).
* **Python 3.12 (`--python_bin`)** with `pysam`, `pandas`, `pysradb`, and `openpyxl`.
* **`sra-tools`** (`prefetch`, `fasterq-dump`) for `--start_step study|sra`, and **`aria2c`** for staging GSA-Human studies.

## 📥 Inputs

`assets/samples.tsv` defines the 388-library cohort (`sample_id`, `study`, `source`, `accessions`, `chemistry_override`, `whitelist_rescue`). Passing `--samples` accepts this table, `all` (no cohort filter), or a comma-separated ID list; non-empty values in `chemistry_override` take precedence over `assets/sample_chemistry_overrides.tsv`.

A few cohort-filtering rules to know:
* Missing `--samples` files or runs where zero samples survive the filter fail loudly rather than running empty.
* Use `--samples all` when processing libraries outside the 388-sample cohort.
* `--start_step cellranger` requires directories named like accessions (`SRX*`, `SRR*`, `HRX*`, `HRR*`). `fastq`, `sra`, and `prepare` accept arbitrary folder names and regroup `SRR` IDs under their `SRX` via NCBI.

## 🚪 Entry points

Set `--start_step` to begin at any stage:

| `--start_step` | Input | Downstream stages |
|---|---|---|
| `study` | `--samples` (or `--study_ids`) | Resolve ENA/NCBI runs, download reads, then as `fastq` |
| `sra` | `--sra_input_dir` (`*.sra`) | Extract FASTQ, validate, prepare, screen, count, HPV |
| `fastq` | `--fastq_input_dir` (`<sample>/*.fastq.gz` or loose files) | Validate, prepare, screen, count, HPV |
| `prepare` | `--validated_input_dir` | Prepare, screen, count, HPV |
| `cellranger` | `--cellranger_input_dir` (`<sample>/<sample>_S1_L00N_R{1,2}_001.fastq.gz`) | Screen, count, HPV |

The pre-count screen accepts 24–35 bp R1 reads or any folder carrying a `preparation_report.json` confirming 10x structure. If you stage 150 bp 5' reads (such as GSA-Human) manually for `--start_step cellranger`, either enter at `fastq` or pass `--cellranger_screen_inputs false`.

## 🚀 Recipes

Run from the repository root:

```bash
nextflow run workflows/upstream.nf -c site.config -profile site <entry> \
    --samples assets/samples.tsv \
    --transcriptome /path/to/reference_out/GRCh38_HPV \
    --cellranger_path /path/to/cellranger-9.0.1 \
    --python_bin /path/to/venv/bin/python \
    --outdir /path/to/upstream_out
```

For SRA studies, pass `--start_step study` and tune `--study_download_mode` (`sra`, `ena`, or `auto` for SRA-first with ENA fallback). You can also reuse cached `.sra` files with `--study_sra_cache_dir` or save raw FASTQs with `--fastq_raw_dir`.

### GSA-Human (HRA003921)

GSA-Human downloads and MD5 checks run separately via `bin/stage_gsa_study.py` so network hiccups stay decoupled from SLURM compute jobs:

```bash
$PY bin/stage_gsa_study.py HRA003921 --base data/gsa-human-china-hra
nextflow run workflows/upstream.nf ... --start_step fastq \
    --fastq_input_dir data/gsa-human-china-hra/HRA003921/fastq_raw
```

Pass `--retry` to re-fetch only failed files, or `--mapping-tsv` to override the GSA run table. Staged files already use Cell Ranger naming, so `PREPARE_CELLRANGER` links lanes through unchanged (`SC5P-R2` for the 13 GEX libraries; their 13 companion TCR libraries are marked `skip`).

### Whitelist rescue & chemistry overrides

Length and base-entropy heuristics can misclassify 10x reads with long R1 sequences or 3-file SRA layouts. When `--barcode_whitelist_rescue true` (default) is active, rejected FASTQs have their first 16 bp matched against the Cell Ranger barcode whitelists (`<cellranger_path>/lib/python/cellranger/barcodes` or `--barcode_whitelist_dir`), rescuing any file with `>= 15%` exact matches. If no whitelist files are found, `PREPARE_CELLRANGER` exits with code 78 instead of silently skipping the check.

[`assets/sample_chemistry_overrides.tsv`](../assets/sample_chemistry_overrides.tsv) pins explicit `--chemistry=<value>` flags where `--chemistry=auto` fails (notably 3' v2 vs 5' ambiguity on low-complexity libraries), marks `skip` for non-GEX libraries (CITE-seq/TCR/BCR), and uses `auto` to lift the bulk veto on Cell Ranger-named pass-through libraries.

## 📂 Outputs

```
<outdir>/
├── cellranger/<sample_id>/outs/                  # filtered & raw matrices, possorted BAM + .bai, metrics
├── hpv_quantification/<sample_id>_hpv_quant.csv  # sample_id, cell_barcode, gene_id, gene_name, hpv_type, umi_count
├── manifest.tsv                                  # sample_id, origin, relative path
├── sample_status.tsv                             # per-sample stage and failure status (written even on run failure)
├── status_events.tsv                             # raw event log
└── screening/, verification/, study_resolution/, metadata/
```

`bin/quantify_hpv_genes.py` deduplicates UMIs per `(cell, gene)` over filtered barcodes (`MAPQ >= 10`), credits each UMI to every overlapping viral gene exon (`chrHPV*` intervals from `<transcriptome>/genes/genes.gtf[.gz]`, or `--hpv_genes_gtf`), and auto-detects library strandness per sample. Use `bin/merge_cohorts.py merge --source LABEL=PATH ...` to merge multiple upstream runs into one symlinked `cellranger/` tree.

## ⚠️ Failure handling

`--cellranger_failure_mode` controls Cell Ranger failures: `best_effort` (default, skip failed samples and log them), `hybrid` (let running jobs finish then stop), or `strict` (stop immediately). OOM and walltime exits (`137`, `140`, ...) retry automatically with escalating memory (`160 GB * attempt`).

## ⚙️ Key parameters

| Parameter | Default | Meaning |
|---|---|---|
| `--start_step` | `fastq` | Entry point (`study`, `sra`, `fastq`, `prepare`, `cellranger`) |
| `--samples` | `assets/samples.tsv` | Cohort table, `all`, or comma-separated IDs |
| `--transcriptome` | required | Hybrid reference directory (`GRCh38_HPV`) |
| `--cellranger_path` | `cellranger` on `PATH` | Directory containing `cellranger` |
| `--python_bin` | `python3` | Python 3.12 interpreter with `pysam`, `pandas`, `pysradb`, `openpyxl` |
| `--outdir` | `results/upstream` | Output directory |
| `--study_ids` | from `--samples` | Optional study ID filter for `--start_step study` |
| `--study_download_mode` | `auto` | `sra`, `ena`, or `auto` |
| `--study_sra_cache_dir`, `--fastq_raw_dir` | none | Optional caches for `.sra` or extracted FASTQs |
| `--sample_chemistry_overrides_file` | `assets/sample_chemistry_overrides.tsv` | Chemistry overrides & `skip` list |
| `--hpv_genes_gtf` | from reference | Override HPV GTF for viral quantification |
| `--run_hpv_quantification`, `--hpv_min_mapq`, `--create_bam` | `true`, `10`, `true` | Viral BAM quantifier controls |
| `--scratch_dir`, `--keep_scratch_on_failure` | none, `false` | Optional node-local scratch for Cell Ranger |
| `--publish_mode` | `copy` | `copy`, `symlink`, or `link` |
| `--barcode_whitelist_rescue`, `--barcode_whitelist_dir` | `true`, from Cell Ranger | Whitelist rescue toggle & path |
| `--strict_10x_validation`, `--valid_r1_min`, `--valid_r1_max` | `true`, `24`, `35` | Prepare-step 10x R1 gate |
| `--cellranger_screen_inputs`, `--cellranger_require_r2`, `--skip_validation` | `true`, `true`, `false` | Pre-count screen & FASTQ validation flags |
| `--ncbi_cache_dir` | task workdir | Private `0700` NCBI lookup cache |
| `--cellranger_failure_mode`, `--stop_before_cellranger`, `--origin_label` | `best_effort`, `false`, `upstream` | Failure policy, early stop, manifest tag |

## 🧪 Smoke test & tests

```bash
S=$(mktemp -d); mkdir -p $S/ready/SRX0000001 $S/ref
touch $S/ready/SRX0000001/SRX0000001_S1_L001_R{1,2}_001.fastq.gz $S/cellranger
chmod +x $S/cellranger
nextflow run workflows/upstream.nf -profile local,test -stub --start_step cellranger \
    --cellranger_input_dir $S/ready --samples all --transcriptome $S/ref \
    --cellranger_path $S --python_bin $PY --outdir $S/out
```

Run the full upstream unit and workflow test suite with `uv run pytest tests/upstream tests/test_upstream_workflow.py tests/test_upstream_preflight.py`.
