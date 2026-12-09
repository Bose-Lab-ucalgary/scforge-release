# 🏷️ Sample metadata

Release metadata lives in `$HNSCOPE_RELEASE_DIR/metadata/` as four TSVs: `metadata.tsv` (388 cohort libraries), `metadata_master_full.tsv` (505 candidate libraries), `study_summary.tsv`, and `hpv_expression_concordance.tsv`.

| Consumer | Files read | Purpose |
|---|---|---|
| `workflows/downstream.nf` (`--downstream_sample_metadata`) | Any TSV/CSV with `sample_id` | Copies every column into `obs` during step 04 |
| `release/run_release.sh` ([release.md](release.md)) | `metadata_master_full.tsv` | Adds the per-sample columns to the `obs` of the release atlas |
| `figures/`, `validation/` | All four metadata TSVs | Per-sample clinical/technical labels via `scforge/release_tables.py` |

## 📋 Schema

Every table is keyed by `sample_id` (the SRX/ERX/DRX/HRX experiment accession). Column descriptions for the atlas live in `atlas_metadata_dictionary.tsv` (written by `release/run_release.sh` step 2).

| Group | Columns |
|---|---|
| Sample & study | `sample_id`, `biosample`, `patient_id`, `donor_id`, `study_accession`, `geo_series`, `release_date_canonical`, `organism`, `library_strategy`, `library_type`, `library_is_gex`, `curated` |
| Clinical & donor | `sex`, `age_years`, `age_group`, `ethnicity`, `country`, `t_stage`, `n_stage`, `m_canonical`, `tnm_prefix`, `stage_group`, `smoking_status`, `alcohol_use`, `treatment_status` |
| Tissue | `tissue_raw`, `tissue_category`, `tissue_class_canonical`, `primary_site`, `subsite`, `subsite_laterality` |
| Sequencing & Cell Ranger | `instrument_model`, `chemistry`, `chemistry_source`, `chemistry_kit`, `n_runs`, `total_spots`, `n_reads`, `est_cells`, `mean_reads_per_cell_canonical`, `median_genes_per_cell_canonical`, `valid_barcode_pct_canonical`, `sequencing_saturation` |
| HPV | `hpv_status` (author-reported), `hpv_measured_status`, `hpv_dominant_type`, `hpv_types`, `hpv_pos_cells`, `hpv_total_umis`, `pct_hpv_cells`, `hpv_concordance`, `hpv_status_flag`, `hpv_candidate_positive`, `hpv_expression_evidence` |

`hpv_status_flag` is a column of the TSV tables. The atlas file of the record (`final_atlas.h5ad`, `final_atlas.rds`) stores the obs columns it was built with, among them `hpv_status_flag` and `qc_flags`. For an atlas that `release/run_release.sh` annotates, the obs gets the per-sample columns of `metadata_master_full.tsv` except `hpv_status_flag` and `qc_flags` (`RELEASE_EXCLUDE` in `release/annotate_atlas_obs.py`), and the dictionary and the per-cell CSV list the columns of that obs.

A few key conventions:
* `donor_id` is `<study_accession>-<patient_id>` (with `Pri`/`Met` suffixes and spaces stripped) or `<study_accession>-<sample_id>` when `patient_id` is blank; use `donor_id` rather than `patient_id` when counting donors.
* `hpv_status` preserves the source study's reported status, while `hpv_measured_status` reflects measured viral UMIs.
* `chemistry_kit` groups chemistries into `3prime_v2`, `3prime_v3`, or `5prime`; `chemistry_source` is `cellranger_auto` (detected by Cell Ranger) or `cellranger_specified` (passed to Cell Ranger).
* Every field is held in one column. `m_canonical`, `release_date_canonical`, `tissue_class_canonical` and the three `*_canonical` Cell Ranger metrics are numbers or normalised values; the other fields keep their field name.

## ➕ Adding custom samples

`downstream.nf` only requires `sample_id` in `--downstream_sample_metadata` and copies any extra columns straight to `obs`. If you want to run `figures/` or `validation/` on an extended cohort, include the columns above using the same vocabularies.

## 🧪 Tests

```bash
uv run pytest tests/test_release_tables.py tests/release
```
