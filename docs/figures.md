# 🎨 Figures and hosted inputs

`figures/` draws the seven manuscript figures from the release record. See [`figures/README.md`](../figures/README.md) for the per-script input matrix and cache list.

```
release record ──► caches (extract_*.py, compute_*.py) ──► fig1 ... fig7 ──► Figure<N>_<name>.{pdf,svg,png}
code_inputs/ ────────►       (numbat outputs, artwork)                ▲
validation stats, per-sample archives, HPV contigs ──────────────────┘
```

## 🔧 Environment variables

Every script resolves paths through `figures/hnscope_style.py` and `scforge/release_tables.py` and errors naming any missing variable:

| Variable | Purpose |
|---|---|
| `HNSCOPE_RELEASE_DIR` | Root of the release record (`metadata/`, `atlas/`) |
| `HNSCOPE_INPUTS_DIR` | Record root: holds `code_inputs/` and `per_sample/` (populated by `scripts/fetch_inputs.py`); the same directory as `HNSCOPE_RELEASE_DIR` |
| `HNSCOPE_CACHE_DIR` | Output directory for intermediate figure caches |
| `HNSCOPE_OUT_DIR` | Output directory for `Figure<N>_<name>.{pdf,svg,png}` |
| `HNSCOPE_METADATA_DIR` | Optional metadata override (default `$HNSCOPE_RELEASE_DIR/metadata`) |
| `HNSCOPE_VALIDATION_STATS_DIR` | Optional validation stats override (default `$HNSCOPE_INPUTS_DIR/code_inputs/validation_stats`) |
| `HNSCOPE_DRAFT`, `HNSCOPE_FONT_SCALE`, `HNSCOPE_TEXT_DUMP` | Optional switches (`1` for 200 dpi PNG only, font scale default `1.10`, text-extent dump) |

## 🚀 Running

```bash
$PY scripts/fetch_inputs.py --dest "$HNSCOPE_INPUTS_DIR" --only figures
SBATCH_ARGS="--partition=<yours>" figures/render.sh --sbatch everything
figures/render.sh fig3                                # render one figure locally
```

Individual figure scripts only read caches and take under a minute and <= 3.1 GB RAM (`Fig 1`: 0.5 GB, `Fig 2`: 0.8 GB, `Fig 3`: 2.2 GB, `Fig 4`: 0.4 GB, `Fig 5`: 0.9 GB, `Fig 6`: 3.0 GB, `Fig 7`: 1.7 GB). Cache builders range from seconds to 3 min (`extract_atlas.py` peaks at 6.5 GB; `extract_l2_markers.py` at 9.9 GB; others < 1.5 GB). Existing caches are reused unless deleted; `fig4_hpv.py` builds its four small viral caches on demand from the `*_hpv_quant.csv` members of `per_sample/*.tar*` (unpacked once into `$HNSCOPE_CACHE_DIR/hpv_quantification/`).

`extract_hpv_overlap.py` builds the Fig 4c table (`hpv_compartment_overlap.parquet`) by summing per-cell overlap-counted viral UMIs from those tables, which therefore yields higher UMI totals than `extract_atlas.py`'s single-assignment per-gene counts (`hpv_compartment.parquet`).

## Hosted inputs

[`assets/hosted_inputs.tsv`](../assets/hosted_inputs.tsv) lists the files of the release record that the code reads (`name`, `relpath`, `size_bytes`, `sha256`, `url`, `needed_by`, tagged by `figures`, `validation`, `release`, `downstream`, `celltypist_training` and `record`); `relpath` is the path inside the record, so `fetch_inputs.py --dest "$HNSCOPE_INPUTS_DIR"` rebuilds the record layout and `HNSCOPE_RELEASE_DIR` and `HNSCOPE_INPUTS_DIR` name that directory. `--only figures` (33.7 GB) fetches everything the figures read: the metadata tables, `final_atlas.h5ad`, the four stage archives of Fig 1 and 6, `per_sample/` and `code_inputs/`; `--only record` fetches all files of the record except README, LICENSE and MANIFEST. `url` points to the file on the Zenodo record [10.5281/zenodo.24949993](https://doi.org/10.5281/zenodo.24949993), where each file has a descriptive name (the file names are listed in the record README); `fetch_inputs.py` saves it at its `relpath`.

```bash
$PY scripts/fetch_inputs.py --list
$PY scripts/fetch_inputs.py --dest "$HNSCOPE_INPUTS_DIR" --only figures
```

Downloads stream to a temporary file, verify byte size and SHA-256 before moving into place, skip files that already match locally, and unpack plain `.tar` archives in place (the compressed `per_sample/*.tar.*` archives are read directly by the code).

| Group | Files | Size | Contents |
|---|---|---|---|
| `metadata/` | 8 | 0.6 MB | Per-sample tables, hpv gate table, atlas dictionary, `COLUMN_DICTIONARY.md` |
| `atlas/final_atlas.h5ad` | 1 | 14.1 GB | Atlas (AnnData) |
| `atlas/<stage>.tar.xz` | 13 | 0.55 GB | Statistics and figures of each pipeline stage (Figs 1 and 6 read `01_qc`, `02_ambient`, `03_doublets`, `07_cluster`) |
| `atlas/final_atlas.rds`, `final_atlas_bpcells.tar.xz`, `load_atlas_seurat.R` | 3 | 10.2 GB | Seurat export (tag `release`) |
| `code_inputs/celltypist_hnscc_coarse.pkl` | 1 | 143.5 kB | HNSCC coarse CellTypist model ([celltypist_model.md](celltypist_model.md)) |
| `per_sample/` | 13 | 18.2 GB | One archive per study: Cell Ranger matrices, metrics and per-cell viral CSVs of every sample |
| `code_inputs/figure_inputs/` | 6 | 3.7 MB | Artwork for Figs 1a & 2a, processing summary and barcode-check tables (Fig 1), `genome.fa.fai`, `hpv_genomes.fa` (the eight HPV contigs, Fig 1d) |
| `code_inputs/validation_stats/` | 10 | 13.1 MB | Validation summary tables read by Figs 1, 4, 5, 7 ([validation.md](validation.md)) |
| `code_inputs/numbat_out/` | 12 | 1.4 GB | Precomputed Numbat `.cnv.h5ad` outputs for the 12-sample panel |
| `code_inputs/hnscc_harmonized_reference.h5ad` | 1 | 2.3 GB | Harmonized HNSCC reference (`GSE103322` + `GSE164690`) ([validation.md](validation.md#hosted-inputs)) |

## 🧪 Tests

```bash
uv run pytest tests/figures tests/test_fetch_inputs.py tests/test_integration_qc.py
```
