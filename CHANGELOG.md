# Changelog

## [1.0.0] - unreleased

- Release record layout: `metadata/`, `atlas/` (atlas files and one archive per stage), `per_sample/<study>.tar.xz` and `code_inputs/`; `HNSCOPE_RELEASE_DIR` and `HNSCOPE_INPUTS_DIR` name the same directory. `scforge/archives.py` reads the stage and per-sample archives, and `assets/hosted_inputs.tsv` lists the files of the record by path, size and SHA-256.
- `workflows/reference.nf`: hybrid GRCh38 + 8 HPV Cell Ranger reference with a sequence-level strain check (`docs/reference.md`).
- `workflows/upstream.nf`: reads (SRA, GSA-Human) to Cell Ranger to per-gene HPV UMI counts for the 388-sample cohort, with a Cell Ranger pre-flight check, per-sample chemistry overrides and the barcode-whitelist rescue (`docs/upstream.md`).
- `workflows/downstream.nf`: Cell Ranger outputs to the atlas (QC, CellBender, doublets, merge, scVI/Harmony, Leiden, CellTypist/popV/marker consensus, report, Seurat export), with resources by process label (`docs/downstream.md`). The `scforge` package holds the shared code of the steps.
- `release/`: `finish_atlas/` (coarsened clustering, full-cohort UMAP, marker table), and `run_release.sh` (atlas obs from the release metadata, field dictionary, Seurat export, per-cell table) (`docs/finish_atlas.md`, `docs/release.md`, `docs/metadata.md`).
- `validation/`: the Technical Validation scripts (annotation reliability, HPV validation, the 12-sample Numbat panel, report) with one launcher (`validation/run_validation.sh`, local or SLURM) and environment-variable inputs (`scforge.validation_io`) (`docs/validation.md`).
- `figures/`: the seven figure scripts, their cache builders and shared style, with every input read from `HNSCOPE_RELEASE_DIR`, `HNSCOPE_INPUTS_DIR`, `HNSCOPE_CACHE_DIR` and `HNSCOPE_OUT_DIR`, and one launcher (`figures/render.sh`, local or SLURM) (`docs/figures.md`).
- `assets/`: the cohort table, the chemistry overrides, the HPV type table, the list of atlas samples, the Numbat panel and the list of hosted files; `scripts/fetch_inputs.py` downloads the hosted files with a checksum check.
- `scripts/build_hnscc_reference.py`, `scripts/train_hnscc_celltypist.py`: the CellTypist reference builder and trainer (`docs/celltypist_model.md`).
- `containers/`: Apptainer recipes for the CellBender, Seurat + BPCells and Numbat images; `--containers_dir` / `SCFORGE_CONTAINERS_DIR` locate the images.
- `uv.lock` pins the numeric and integration stack; `tests/` holds unit tests and stub runs of the three workflows under both Nextflow script parsers.
- `README.md`: overview of the entry points, install, data access, site configuration, a quick start per entry point, resources.
