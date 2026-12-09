#!/usr/bin/env bash
# Turn the atlas built by the downstream workflow and the release metadata into the release files.
#
#   release/run_release.sh [--skip-rds] [--reuse-bpcells DIR] [--report-dir DIR | --skip-report-csv] ATLAS.h5ad METADATA_DIR OUTDIR
#
#   ATLAS.h5ad     final_atlas.h5ad written by workflows/downstream.nf and finished by release/finish_atlas (44 GB; it is only read)
#   METADATA_DIR   the release's metadata/ directory ($HNSCOPE_RELEASE_DIR/metadata); metadata_master_full.tsv is read
#   OUTDIR         new directory (must not exist); written:
#                    atlas/      final_atlas.h5ad (obs written from the master)
#                    metadata/   atlas_metadata_dictionary.{tsv,json}
#                    seurat/     final_atlas.rds, final_atlas_bpcells/, load_atlas_seurat.R   (unless --skip-rds)
#                    10_report/stats/full_obs_metadata.csv.gz   the per-cell export of the obs (unless --skip-report-csv)
#
# The steps run in this order and the script stops at the first failure:
#   1  obs            release/annotate_atlas_obs.py run         copy the atlas, write the master's per-sample columns into the copy's obs, verify
#   2  dictionary     release/build_metadata_dictionary.py   per-column census of the atlas
#   3  seurat export  bin/export_seurat.py + bin/build_seurat_rds.R (the same two commands as the EXPORT_SEURAT process of
#                     workflows/downstream.nf), run on the atlas inside the Seurat container
#   4  per-cell CSV   release/write_full_obs_csv.py: the downstream report's full_obs_metadata.csv.gz written from the obs, in the
#                     column convention of the report's own copy (--report-dir, default <ATLAS dir>/10_report)
#
# --report-dir DIR   the downstream 10_report directory (holds stats/full_obs_metadata.csv.gz, the column template of step 4)
#
# Environment:  PYTHON               interpreter with the project's dependencies (default: python3)
#               SCFORGE_SEURAT_SIF   Seurat v5 + BPCells image (step 3; default $SCFORGE_CONTAINERS_DIR/seurat.sif,
#                                    that directory defaulting to <repository>/containers)
#               SCFORGE_SEURAT_PROJECT  Seurat project name (default: ScForge_HNSCC_atlas)
#               ANNOTATE_WORKERS        verify workers of step 1 (default: 8)
#
# Heavy: steps 1 and 3 copy and read the whole atlas; submit the script as a batch job with ~192 GB of memory
# (step 3 with the matrices rebuilt needs a few hours).  --reuse-bpcells DIR reuses the on-disk BPCells matrices of an
# earlier export of an atlas with identical matrices (step 1 changes metadata only), which skips most of step 3.
set -euo pipefail

SKIP_RDS=0
SKIP_CSV=0
REPORT_DIR=""
REUSE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --skip-rds) SKIP_RDS=1; shift ;;
    --skip-report-csv) SKIP_CSV=1; shift ;;
    --report-dir) REPORT_DIR="${2:?--report-dir needs a directory}"; shift 2 ;;
    --reuse-bpcells) REUSE="${2:?--reuse-bpcells needs a directory}"; shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    --*) echo "unknown option $1" >&2; exit 3 ;;
    *) break ;;
  esac
done
[ $# -eq 3 ] || { echo "usage: release/run_release.sh [--skip-rds] [--reuse-bpcells DIR] [--report-dir DIR | --skip-report-csv] ATLAS.h5ad METADATA_DIR OUTDIR" >&2; exit 3; }
[ -z "$REUSE" ] || [ "$SKIP_RDS" -eq 0 ] || { echo "--reuse-bpcells has no meaning with --skip-rds (no Seurat export is built)" >&2; exit 3; }
[ -z "$REPORT_DIR" ] || [ "$SKIP_CSV" -eq 0 ] || { echo "--report-dir has no meaning with --skip-report-csv" >&2; exit 3; }
ATLAS="$1"; METADATA_DIR="$2"; OUTDIR="$3"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(dirname "$HERE")"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

die() { echo "ABORT: $*" >&2; exit 2; }
ts()  { date '+[%H:%M:%S]'; }

[ -f "$ATLAS" ] || die "atlas not found: $ATLAS"
[ -d "$METADATA_DIR" ] || die "metadata directory not found: $METADATA_DIR"
[ -f "$METADATA_DIR/metadata_master_full.tsv" ] || die "metadata_master_full.tsv not found in $METADATA_DIR (pass the release's metadata/ directory)"
[ ! -e "$OUTDIR" ] || die "$OUTDIR exists: choose a new directory (nothing is overwritten)"
ATLAS="$(readlink -f "$ATLAS")"; METADATA_DIR="$(readlink -f "$METADATA_DIR")"
OUTDIR="$(readlink -m "$OUTDIR")"
case "$OUTDIR" in "$METADATA_DIR"|"$METADATA_DIR"/*) die "OUTDIR must not be inside METADATA_DIR" ;; esac
if [ "$SKIP_RDS" -eq 0 ]; then
  SCFORGE_SEURAT_SIF="${SCFORGE_SEURAT_SIF:-${SCFORGE_CONTAINERS_DIR:-$REPO/containers}/seurat.sif}"
  [ -f "$SCFORGE_SEURAT_SIF" ] \
    || die "step 3 needs SCFORGE_SEURAT_SIF (the Seurat v5 + BPCells image; build it from containers/seurat.def, see containers/README.md; not found: $SCFORGE_SEURAT_SIF); set it or pass --skip-rds"
  command -v apptainer >/dev/null || die "step 3 needs apptainer on PATH (or pass --skip-rds)"
fi
TEMPLATE=""
if [ "$SKIP_CSV" -eq 0 ]; then
  TEMPLATE="${REPORT_DIR:-$(dirname "$ATLAS")/10_report}/stats/full_obs_metadata.csv.gz"
  [ -f "$TEMPLATE" ] || die "step 4 needs the downstream report's stats/full_obs_metadata.csv.gz ($TEMPLATE not found): pass --report-dir or --skip-report-csv"
fi
mkdir -p "$OUTDIR/metadata" "$OUTDIR/atlas"

echo "$(ts) [1/4] atlas obs from the release metadata"
"$PYTHON" "$HERE/annotate_atlas_obs.py" run --src "$ATLAS" --dst "$OUTDIR/atlas/final_atlas.h5ad" \
  --master "$METADATA_DIR/metadata_master_full.tsv" --workers "${ANNOTATE_WORKERS:-8}"

echo "$(ts) [2/4] atlas field dictionary"
"$PYTHON" "$HERE/build_metadata_dictionary.py" --atlas "$OUTDIR/atlas/final_atlas.h5ad" --outdir "$OUTDIR/metadata"

if [ "$SKIP_RDS" -eq 1 ]; then
  echo "$(ts) [3/4] Seurat export skipped (--skip-rds)"
else
  echo "$(ts) [3/4] Seurat export"
  mkdir -p "$OUTDIR/seurat"
  H5="$OUTDIR/atlas/final_atlas.h5ad"
  "$PYTHON" "$REPO/bin/export_seurat.py" --input "$H5" --out-dir "$OUTDIR/seurat/seurat_bundle"
  EXTRA=()
  if [ -n "$REUSE" ]; then EXTRA=(--reuse-bpcells "$(readlink -f "$REUSE")"); fi
  BIND=(-B "$OUTDIR" -B "$REPO/bin")
  [ -z "$REUSE" ] || BIND+=(-B "$(readlink -f "$REUSE")")
  ( cd "$OUTDIR/seurat" && apptainer exec --cleanenv "${BIND[@]}" "$SCFORGE_SEURAT_SIF" \
      Rscript "$REPO/bin/build_seurat_rds.R" --bundle seurat_bundle --output final_atlas.rds \
        --h5ad "$H5" --project "${SCFORGE_SEURAT_PROJECT:-ScForge_HNSCC_atlas}" ${EXTRA[@]+"${EXTRA[@]}"} )
  # the loader re-points the .rds to the sibling final_atlas_bpcells/; with reused matrices that sibling is a link to them
  [ -z "$REUSE" ] || ln -s "$(readlink -f "$REUSE")" "$OUTDIR/seurat/final_atlas_bpcells"
  cp "$REPO/bin/load_atlas_seurat.R" "$OUTDIR/seurat/load_atlas_seurat.R"
fi
if [ "$SKIP_CSV" -eq 1 ]; then
  echo "$(ts) [4/4] per-cell CSV skipped (--skip-report-csv)"
else
  echo "$(ts) [4/4] per-cell CSV of the obs"
  "$PYTHON" "$HERE/write_full_obs_csv.py" --h5ad "$OUTDIR/atlas/final_atlas.h5ad" --src "$ATLAS" \
    --master "$METADATA_DIR/metadata_master_full.tsv" --template "$TEMPLATE" \
    --out "$OUTDIR/10_report/stats/full_obs_metadata.csv.gz"
fi
echo "$(ts) done: $OUTDIR"
