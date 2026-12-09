# 📦 Release packaging: obs annotation, field dictionary & Seurat export

`release/run_release.sh` takes a finished (and optionally validation-annotated) atlas plus the release metadata tables and writes the final release artifacts into a new `OUTDIR`:

```bash
export PYTHON=$(pwd)/.venv/bin/python
export SCFORGE_SEURAT_SIF=/path/to/seurat.sif    # defaults to containers/seurat.sif

release/run_release.sh [--skip-rds] [--reuse-bpcells DIR] [--report-dir DIR | --skip-report-csv] \
    final_atlas.h5ad "$HNSCOPE_RELEASE_DIR/metadata" OUTDIR
```

The source atlas is opened read-only and `OUTDIR` must not already exist. At 44 GB, run this as a batch job requesting ~120 GB RAM (measured 90 GB peak, 32 min on 8 CPUs with `--reuse-bpcells`; rebuilding BPCells matrices from scratch adds ~26 min and ~35 GB).

## ⚙️ Steps

| Step | Script | Output in `OUTDIR` |
|---|---|---|
| 1 | `release/annotate_atlas_obs.py run` | `atlas/final_atlas.h5ad` (copy of the atlas whose `obs` carries the per-sample columns of `metadata_master_full.tsv`) |
| 2 | `release/build_metadata_dictionary.py` | `metadata/atlas_metadata_dictionary.{tsv,json}` (column census, vocabularies, missingness, and descriptions) |
| 3 | `bin/export_seurat.py` + `bin/build_seurat_rds.R` | `seurat/final_atlas.rds`, `final_atlas_bpcells/`, `load_atlas_seurat.R` |
| 4 | `release/write_full_obs_csv.py` | `10_report/stats/full_obs_metadata.csv.gz` (using `--report-dir` or `<atlas dir>/10_report` as column template) |

## 📥 Inputs

`run_release.sh` expects three inputs:
* `final_atlas.h5ad` from `workflows/downstream.nf` after [`release/finish_atlas`](finish_atlas.md) (and `validation/append_validation_obs.py` if shipping validation columns).
* `<release>/metadata/metadata_master_full.tsv` with one row per library keyed by `sample_id` ([metadata.md](metadata.md)).
* `<atlas dir>/10_report/stats/full_obs_metadata.csv.gz` as the column template for step 4.

## 🔍 How `annotate_atlas_obs.py` fills `obs`

`annotate_atlas_obs.py` adds the sample-level annotation columns from `metadata_master_full.tsv` to the `obs` of a copy of the HDF5 atlas: the columns the `obs` lacks (`donor_id`, `chemistry_kit`, `chemistry_source`, `library_is_gex`, the derived columns) are added and the existing per-sample columns are updated from the table; the other columns of the `obs` are not touched. The columns of `RELEASE_EXCLUDE` (`hpv_status_flag`, `qc_flags`) are not written to the obs (`--exclude` sets the list).

`X`, `layers`, `raw`, `obsm`, `var`, and `uns` are never modified and are verified by SHA-256 against the source file, alongside per-sample constancy checks. Unrecognized shared columns or missing mirror columns cause the run to abort. You can preview changes first with `plan`:

```bash
$PY release/annotate_atlas_obs.py plan --src final_atlas.h5ad --master metadata_master_full.tsv
$PY release/annotate_atlas_obs.py run  --src final_atlas.h5ad --dst annotated.h5ad --master metadata_master_full.tsv --workers 8
```

Shared metadata table discovery lives in `scforge/release_tables.py` (`HNSCOPE_METADATA_DIR`, falling back to `$HNSCOPE_RELEASE_DIR/metadata`).
