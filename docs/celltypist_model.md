# 🧠 HNSCC CellTypist model

Step 08 (`bin/08_annotate.py --method celltypist`) uses `celltypist_hnscc_coarse.pkl` to classify both immune and non-immune cells across the whole tumor. The binary `.pkl` is a hosted input (`143 kB`, [`assets/hosted_inputs.tsv`](../assets/hosted_inputs.tsv)), and the scripts to build and train it live in `scripts/`.

| Field | Value |
|---|---|
| File | `celltypist_hnscc_coarse.pkl` (143,452 bytes) |
| Download | `$PY scripts/fetch_inputs.py --dest "$HNSCOPE_INPUTS_DIR" --only downstream` (`code_inputs/celltypist_hnscc_coarse.pkl`) |
| SHA-256 | `448876aaf3a07ffdea7b3b6ea54702415ec8b76dd2fd63c9aa1c1004b2ac2414` |
| CellTypist version | `1.7.1` |
| Classes (9) | `B_cell`, `Endothelial`, `Epithelial`, `Fibroblast`, `Mast`, `Myeloid`, `NK`, `Pericyte`, `T_cell` |
| Training set | 129,457 cells (`GSE103322`, `GSE164690`), `harmonized_coarse`, `log1p(CPM/1e4)`, 1,358 features |

Pass the model with `--downstream_celltypist_model /path/to/celltypist_hnscc_coarse.pkl`. Step 08 also loads CellTypist's built-in immune models (`Immune_All_Low`, `Immune_All_High`) on first run (requires outbound internet on the compute node). If you omit the custom model, only the built-in immune models run.

```
GEO GSE103322 + GSE164690 ──► scripts/build_hnscc_reference.py ──► hnscc_harmonized_reference.h5ad (129,457 cells, 4.6 GB)
                                                                      │
                                                                      ▼
                                                  scripts/train_hnscc_celltypist.py --mode train ──► celltypist_hnscc_coarse.pkl + .json
```

## 🏗️ Build the harmonized reference

`scripts/build_hnscc_reference.py --base DIR` reads two public GEO datasets from `DIR/raw/`:

| Study | Cells kept | Labels |
|---|---|---|
| `GSE103322` (Puram 2017, oral cavity, Smart-seq2) | 5,559 | Author per-cell labels mapped to the 9 coarse classes (`label_source = author`) |
| `GSE164690` (Kürten 2021, 6 HPV+ / 12 HPV−, 10x) | 123,898 | No per-cell GEO labels; assigned using the authors' published marker panels + CD45 sort guardrail + `Unknown` gate (`label_source = marker_derived_published_scheme`) |

Place `raw/GSE103322/GSE103322_HNSCC_all_data.txt.gz` and the extracted 10x triplets under `raw/GSE164690/extracted/`. Unmapped cells are dropped and logged to `label_harmonization_map.tsv`, `reference_summary.md`, and `composition_study_hpv_coarse.tsv`. Submit as a batch job (~4.3 GB counts).

## 🎯 Train & evaluate

```bash
$PY scripts/train_hnscc_celltypist.py --mode train --ref hnscc_harmonized_reference.h5ad \
    --out-model celltypist_hnscc_coarse.pkl --use-sgd --n-jobs 16     # ~16 cores, 120 GB, a few hours
$PY scripts/train_hnscc_celltypist.py --mode loso --ref hnscc_harmonized_reference.h5ad --out-dir loso_cv --use-sgd --n-jobs 16
$PY scripts/train_hnscc_celltypist.py --mode validate --ref hnscc_harmonized_reference.h5ad --model celltypist_hnscc_coarse.pkl
```

Training runs `celltypist.train` on `log1p(CPM/1e4)` with feature selection, `balance_cell_type=True`, and mini-batch SGD (`max_iter=300`, `batch_number=100`, `batch_size=1000`, `random_state=0`). `--mode loso` evaluates two-fold leave-one-study-out transfer; `--mode validate` runs a quick fit check on a balanced slice of the reference.

Tests: `tests/test_build_hnscc_reference.py` and `tests/test_train_hnscc_celltypist.py`.
