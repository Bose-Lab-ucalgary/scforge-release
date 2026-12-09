# 🧬 Hybrid reference (GRCh38 + 8 HPV)

`workflows/reference.nf` builds the hybrid Cell Ranger reference (`GRCh38_HPV/`) used across the pipeline by combining the 10x GRCh38 human reference with eight high-risk HPV contigs.

| Component | Details |
|---|---|
| Human base | 10x `refdata-gex-GRCh38-2024-A` (GENCODE v44) |
| HPV panel | HPV16, 18, 31, 33, 35, 45, 52, 58 ([`assets/hpv_types.tsv`](../assets/hpv_types.tsv)) |
| Viral contigs | `chrHPV16` ... `chrHPV58`, built from PaVE GFF3 files + embedded `##FASTA` |
| Output | `<outdir>/GRCh38_HPV/` (standard `cellranger mkref` layout) |

## 📥 Inputs

1. Download and unpack `refdata-gex-GRCh38-2024-A` from 10x Genomics (`fasta/genome.fa` and `genes/genes.gtf[.gz]`).
2. Download the GFF3 reference genome (including its trailing `##FASTA` section) for each of the 8 types from [PaVE](https://pave.niaid.nih.gov) and place them in one folder named `<pave_id>.gff` (`HPV16REF.gff` ... `HPV58REF.gff`).
3. Install Cell Ranger 9.0.1 and pass its directory via `--cellranger_path` or put `cellranger` on `PATH`.

| Type | Contig | PaVE ID | GenBank | Length (bp) |
|---|---|---|---|---|
| HPV16 | `chrHPV16` | `HPV16REF` | `NC_001526.4` | 7,906 |
| HPV18 | `chrHPV18` | `HPV18REF` | `X05015.1` | 7,857 |
| HPV31 | `chrHPV31` | `HPV31REF` | `J04353.1` | 7,912 |
| HPV33 | `chrHPV33` | `HPV33REF` | `M12732.1` | 7,909 |
| HPV35 | `chrHPV35` | `HPV35REF` | `X74477.1` | 7,879 |
| HPV45 | `chrHPV45` | `HPV45REF` | `X74479.1` | 7,858 |
| HPV52 | `chrHPV52` | `HPV52REF` | `X74481.1` | 7,942 |
| HPV58 | `chrHPV58` | `HPV58REF` | `D90400.1` | 7,824 |

*(Note: the PaVE HPV18 genome differs from `X05015.1` at 12 bases, which is negligible compared to inter-type divergence so strain verification still matches HPV18 cleanly.)*

## 🚀 Running

Run from the repository root with `--outdir` on a filesystem shared across compute nodes.

```bash
nextflow run workflows/reference.nf \
    --human_refdata   /path/to/refdata-gex-GRCh38-2024-A \
    --pave_gff_dir    /path/to/pave_gffs \
    --cellranger_path /path/to/cellranger-9.0.1 \
    --python_bin      /path/to/venv/bin/python \
    --outdir          /path/to/reference_out \
    -c site.config -profile site
```

`CELLRANGER_MKREF` runs under the `high_memory` label (16 CPUs, 128 GB, 8 h by default) and passes `--nthreads` and `--memgb` from the task allocation. On real inputs with 8 CPUs and `--memgb 64`, `cellranger mkref` took ~39 min and 58.8 GB RAM (~40 min end-to-end).

### Smoke test

```bash
S=$(mktemp -d); mkdir -p $S/refdata/fasta $S/refdata/genes $S/pave
touch $S/refdata/fasta/genome.fa $S/refdata/genes/genes.gtf
for t in HPV16 HPV18 HPV31 HPV33 HPV35 HPV45 HPV52 HPV58; do touch $S/pave/${t}REF.gff; done
nextflow run workflows/reference.nf -profile local,test -stub \
    --human_refdata $S/refdata --pave_gff_dir $S/pave --outdir $S/out
```

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `--human_refdata` | required | Path to `refdata-gex-GRCh38-2024-A` |
| `--pave_gff_dir` | required | Folder containing the 8 PaVE GFF3 files |
| `--cellranger_path` | `cellranger` on `PATH` | Directory containing `cellranger` |
| `--python_bin` | `python3` | Python 3.7+ interpreter for stdlib helper scripts |
| `--outdir` | `results/reference` | Output directory |
| `--genome_name` | `GRCh38_HPV` | Name of the built reference folder |
| `--hpv_types_tsv` | `assets/hpv_types.tsv` | Type-to-contig/accession table |
| `--verify_offline_cache` | none | Optional FASTA of the 8 NCBI genomes for offline verification |

## ⚙️ Pipeline steps

| Step | What it does |
|---|---|
| `PREP_HPV` | Extracts contig FASTA and Cell Ranger GTF (`gene`, `transcript`, `exon`, `CDS`) per PaVE GFF; keeps spliced isoforms like `E6*` and `E1^E4` as multi-exon genes |
| `MERGE_FASTAS`, `MERGE_GTFS` | Appends sorted HPV contigs/records after the human reference |
| `VALIDATE_FASTA`, `VALIDATE_GTF` | Checks that all 8 viral contigs, IDs, and biotypes are present and well-formed |
| `CELLRANGER_MKREF` | Builds `GRCh38_HPV/` in the Nextflow work directory |
| `ASSESS_REFERENCE` | Cross-checks FASTA, GTF, and STAR index contigs, start codons, biotypes, and gene IDs |
| `VERIFY_HPV_STRAINS` | Verifies every viral contig by sequence (details below) |
| `PUBLISH_REFERENCE` | Copies `GRCh38_HPV/` to `<outdir>` only after assessment and strain verification pass |
| `CREATE_MANIFEST` | Writes `build_manifest.json` last as a completion marker |

### Strain verification

`bin/verify_hpv_strains.py` prevents contig mislabeling by comparing 21-mer Jaccard similarity of every `chrHPV*` contig against its NCBI canonical sequence (`assets/hpv_types.tsv`), requiring the expected type to win with Jaccard `>= 0.30`.

Compute nodes normally fetch the 8 GenBank genomes online and save them to `<outdir>/qc/hpv_canonical_refseqs.fasta`. To run offline, pass that file (or a FASTA with `>HPV<type> <accession>` headers and 7,700–8,050 bp sequences) via `--verify_offline_cache`. If either assessment or verification fails, nothing is published to `<outdir>/GRCh38_HPV/`.

## 📂 Outputs

```
<outdir>/
├── GRCh38_HPV/                         # Cell Ranger reference (fasta/, genes/, star/, reference.json)
├── artifacts/hpv/                      # Per-type chrHPVxx.fa and chrHPVxx.gtf
├── qc/hybrid_fasta_qc.json
├── qc/hybrid_gtf_qc.json
├── qc/hybrid_reference_assessment.md
├── qc/hpv_strain_verification.{json,txt}
└── build_manifest.json
```

## 🧪 Tests

Requires Java 17+ for Nextflow workflow tests:

```bash
uv run pytest tests/reference -v
```
