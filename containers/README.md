# 📦 Container images

Three pipeline tools run inside [Apptainer](https://apptainer.org) containers. Keep the `.def` recipes here and build the `.sif` images locally (1.5–21 GB each, git-ignored). By default, workflows look in `containers/`, or wherever `--containers_dir` (Nextflow) / `SCFORGE_CONTAINERS_DIR` (shell launchers) points. You can also override individual images directly.

| Image | Recipe | Base | Used by | Default filename | Override |
|---|---|---|---|---|---|
| CellBender 0.3.0 | [`cellbender.def`](cellbender.def) | `us.gcr.io/broad-dsde-methods/cellbender:0.3.0` (`@sha256` pinned) | `AMBIENT_RNA` (`bin/02_ambient_rna.py`) | `cellbender_0.3.0.sif` | `--downstream_cellbender_sif`, `SCFORGE_CELLBENDER_SIF` |
| Seurat 5.0.0 + BPCells 0.3.1 | [`seurat.def`](seurat.def) | `satijalab/seurat:5.0.0` + pinned BPCells | `EXPORT_SEURAT` (`bin/build_seurat_rds.R`), `release/run_release.sh` step 3 | `seurat.sif` | `--downstream_seurat_sif`, `SCFORGE_SEURAT_SIF` |
| Numbat 1.4.2 | [`numbat.def`](numbat.def) | `pkharchenkolab/numbat-rbase:v1.4.2@sha256:27d1ab4fba1a81ebe2d0a7191828c95f0a6ea8e9ee819a4534dc7000c31bb4e8` (includes cellsnp-lite, Eagle2, samtools, 1000G ref) | `numbat` step in [`validation/run_validation.sh`](../validation/run_validation.sh) | `numbat.sif` | `SCFORGE_NUMBAT_SIF` |

## 🔨 Building the images

```bash
apptainer build containers/cellbender_0.3.0.sif containers/cellbender.def   # ~2.3 GB, ~15 min
apptainer build --fakeroot containers/seurat.sif containers/seurat.def      # ~1.5 GB, ~40 min
apptainer build containers/numbat.sif containers/numbat.def                 # ~21 GB; plain pull (not rebuilt locally)
```

Set `APPTAINER_CACHEDIR` and `APPTAINER_TMPDIR` to a scratch directory with enough space for unpacking the 21 GB Numbat layers. All three recipes need internet access (Docker registries and GitHub for BPCells) and run a `%test` block at the end of the build.

```bash
nextflow run workflows/downstream.nf --containers_dir /shared/scforge_images ...
SCFORGE_CONTAINERS_DIR=/shared/scforge_images validation/run_validation.sh --sbatch numbat
```

## 📌 Notes & pins

* **Cell Ranger** is not containerized due to its license; install 9.0.1 separately and pass `--cellranger_path`.
* **Python steps** run via `--python_bin` (or `PYTHON`) using the environment in `pyproject.toml` (`uv sync`).
* **Pins:** CellBender is pinned by image digest (`0.3.0`) and Numbat by tag and manifest digest (`v1.4.2@sha256:27d1ab4fba1a81ebe2d0a7191828c95f0a6ea8e9ee819a4534dc7000c31bb4e8`). Seurat compiles BPCells at commit `adc4a3c3` and pins 283 R packages via the Posit Package Manager snapshot `2026-07-01` (matching the base image's R 4.2.0).
