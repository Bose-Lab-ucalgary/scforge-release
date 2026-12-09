#!/usr/bin/env bash
# Build the figure caches and draw the seven figures, locally or as SLURM jobs.
#
#   figures/render.sh [--dry-run] [--sbatch] STEP [STEP ...]
#
# STEP is one of
#   fig1 ... fig7     one figure -> $HNSCOPE_OUT_DIR/Figure<N>_*.{pdf,svg,png}
#   all               all seven figures (one job each under --sbatch)
#   cache             every cache the figures read, built from the atlas and the hosted inputs, in dependency order:
#                     extract_atlas, extract_annotation, extract_embeddings, extract_qc_obs, extract_l2_markers,
#                     extract_cnv_cells, extract_hpv_overlap, compute_percell_entropy, compute_integration_qc, compute_hpv_identity
#   everything        cache, then all
#   or the name of a single cache script (extract_atlas, compute_integration_qc, ...), or null_model_ilisi (prints the
#   empirical iLISI ceiling; not part of cache)
#
# Environment (README.md, section 'Figures'; all four are required; a missing one stops the script naming it):
#   HNSCOPE_RELEASE_DIR      the release record root (metadata/, atlas/)
#   HNSCOPE_INPUTS_DIR       code_inputs/ and per_sample/ of the record (the same directory as HNSCOPE_RELEASE_DIR; python scripts/fetch_inputs.py --dest $HNSCOPE_INPUTS_DIR --only figures)
#   HNSCOPE_CACHE_DIR        where the caches are written and read
#   HNSCOPE_OUT_DIR          where the figures are written
#   HNSCOPE_DRAFT=1          PNG only, 200 dpi
#   PYTHON                   interpreter with the project and its `figures` extra (default: python3)
#   SBATCH_ARGS              options of your site for every submitted job (partition, account)
#
# Resources (the requests of --sbatch, about twice the peak resident memory at full scale): a figure reads only
# the caches (peak: Fig 1 0.5 GB, 2 0.8, 3 2.2, 4 0.4, 5 0.9, 6 3.0, 7 1.7; each under a minute). The cache steps that read the
# 44 GB atlas stream it in row blocks (peak: extract_atlas 6.5 GB and extract_l2_markers 9.9 GB, about three minutes each;
# compute_percell_entropy 1.4 GB, compute_integration_qc 1.2 GB). Run them as jobs, not on a login node.
# --dry-run prints the commands and runs nothing. --sbatch submits one job per step; the cache steps are chained
# with afterok dependencies, and `everything` makes every figure wait for the last cache step.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(dirname "$HERE")"
PYTHON="${PYTHON:-python3}"

declare -A SCRIPT=( [fig1]=fig1_pipeline.py [fig2]=fig2_resource.py [fig3]=fig3_atlas.py [fig4]=fig4_hpv.py
  [fig5]=fig5_validation.py [fig6]=fig6_reuse.py [fig7]=fig7_integration.py )
# step -> cpus, memory, walltime
declare -A RES=( [fig1]="2 8G 00:30:00" [fig2]="2 8G 00:30:00" [fig3]="4 16G 00:30:00" [fig4]="2 8G 00:30:00"
  [fig5]="2 8G 00:30:00" [fig6]="4 16G 00:30:00" [fig7]="4 16G 00:30:00"
  [extract_atlas]="4 16G 01:00:00" [extract_annotation]="2 4G 00:30:00" [extract_embeddings]="2 4G 00:30:00"
  [extract_qc_obs]="2 4G 00:30:00" [extract_l2_markers]="4 24G 01:00:00" [extract_cnv_cells]="2 4G 00:30:00" [extract_hpv_overlap]="8 8G 01:00:00"
  [compute_percell_entropy]="8 8G 01:00:00" [compute_integration_qc]="8 8G 01:00:00" [compute_hpv_identity]="1 2G 00:30:00"
  [null_model_ilisi]="8 8G 00:30:00" )
CACHE_STEPS="extract_atlas extract_annotation extract_embeddings extract_qc_obs extract_l2_markers extract_cnv_cells extract_hpv_overlap compute_percell_entropy compute_integration_qc compute_hpv_identity"
FIG_STEPS="fig1 fig2 fig3 fig4 fig5 fig6 fig7"
OTHER_STEPS="null_model_ilisi"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "error: $*" >&2; exit 2; }

DRY=0; SB=0; STEPS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --sbatch) SB=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option $1 (see --help)" ;;
    *) STEPS+=("$1") ;;
  esac
  shift
done
[ ${#STEPS[@]} -gt 0 ] || { usage; exit 2; }

# expand groups, keep order, drop repeats
EXP=()
add() { local s; for s in "$@"; do case " ${EXP[*]-} " in *" $s "*) ;; *) EXP+=("$s") ;; esac; done; }
for s in "${STEPS[@]}"; do
  case "$s" in
    everything) add $CACHE_STEPS $FIG_STEPS ;;
    cache) add $CACHE_STEPS ;;
    all|figures) add $FIG_STEPS ;;
    *) case " $FIG_STEPS $CACHE_STEPS $OTHER_STEPS " in *" $s "*) add "$s" ;; *) die "unknown step '$s' (fig1..fig7, all, cache, everything, or one of: $CACHE_STEPS $OTHER_STEPS)" ;; esac ;;
  esac
done

for v in HNSCOPE_RELEASE_DIR HNSCOPE_INPUTS_DIR HNSCOPE_CACHE_DIR HNSCOPE_OUT_DIR; do
  [ -n "${!v:-}" ] || die "environment variable $v is not set (see README.md, section 'Figures', and --help)"
done

script_of() { if [ -n "${SCRIPT[$1]+x}" ]; then echo "${SCRIPT[$1]}"; else echo "$1.py"; fi; }
run_cmd() { echo "cd '$REPO' && PYTHONPATH='$REPO'\"\${PYTHONPATH:+:\$PYTHONPATH}\" '$PYTHON' 'figures/$(script_of "$1")'"; }

LAST_CACHE=""; PREV=""
for s in "${EXP[@]}"; do
  cmd="$(run_cmd "$s")"
  if [ "$SB" -eq 0 ]; then
    echo "=== $s"
    if [ "$DRY" -eq 1 ]; then echo "$cmd"; else bash -c "$cmd"; fi
    continue
  fi
  read -r cpus mem time <<<"${RES[$s]}"
  dep=()
  case " $CACHE_STEPS " in
    *" $s "*) [ -z "$PREV" ] || dep=(--dependency="afterok:$PREV") ;;
    *) [ -z "$LAST_CACHE" ] || dep=(--dependency="afterok:$LAST_CACHE") ;;
  esac
  logdir="$HNSCOPE_OUT_DIR/logs"
  args=(--parsable --job-name="hnscope_$s" --cpus-per-task="$cpus" --mem="$mem" --time="$time" --output="$logdir/${s}_%j.log" "${dep[@]}")
  if [ "$DRY" -eq 1 ]; then
    echo "sbatch ${SBATCH_ARGS:-} ${args[*]} --export=ALL --wrap \"$cmd\""
    jid="DRYRUN_$s"
  else
    mkdir -p "$logdir"
    # shellcheck disable=SC2086
    jid="$(sbatch ${SBATCH_ARGS:-} "${args[@]}" --export=ALL --wrap "$cmd")"
    echo "submitted $s: job $jid"
  fi
  case " $CACHE_STEPS " in *" $s "*) PREV="$jid"; LAST_CACHE="$jid" ;; esac
done
