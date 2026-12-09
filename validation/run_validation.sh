#!/usr/bin/env bash
# One launcher for the Technical Validation steps (docs/validation.md), locally or as SLURM jobs.
#
#   validation/run_validation.sh [--dry-run] [--sbatch] STEP [STEP ...] [-- EXTRA ARGS]
#
# STEP is one step or a group:
#   consensus_tiers immune_subtypes marker_auroc per_study loso puram_transfer scib      (annotation)
#   concordance percell_tag gsa_recheck tme_contrast chemistry strain                    (HPV)
#   numbat      the 12-sample Numbat panel (one array task per sample; needs SCFORGE_NUMBAT_SIF)
#   tropism     HPV x malignant cells (needs percell_tag and numbat)
#   append      append the validation columns to a COPY of the atlas (needs --atlas in EXTRA ARGS)
#   report      the roll-up validation_summary.md
#   groups: annotation, hpv, cheap (the steps that take minutes: they read the obs, and percell_tag the viral columns of the counts), all (annotation + hpv + report; not numbat, tropism, append)
# Steps of a group run in dependency order. EXTRA ARGS go to the steps that take them (--atlas: every step but tropism and report;
# --meta-dir: concordance, percell_tag, gsa_recheck, tme_contrast, chemistry; --out-dir: every step), e.g. -- --atlas /path/final_atlas.h5ad.
#
# Environment (README.md, section 'Data access'):
#   HNSCOPE_OUT_DIR          outputs go to $HNSCOPE_OUT_DIR/validation/ (required with --sbatch; or pass -- --out-dir DIR)
#   HNSCOPE_RELEASE_DIR      the deposited release (atlas, metadata)
#   HNSCOPE_INPUTS_DIR       hosted inputs (puram_transfer reference, numbat Cell Ranger files)
#   PYTHON                   interpreter with the project's dependencies (default: python3)
#   SBATCH_ARGS              options for every submitted job, e.g. the partition and the account of your site
#   SCFORGE_NUMBAT_SIF       the Numbat apptainer image (numbat step; default $SCFORGE_CONTAINERS_DIR/numbat.sif,
#                            and that directory defaults to <repository>/containers)
#   NUMBAT_PARALLEL          array tasks of numbat that run at once (default 3)
#
# --dry-run prints the commands and runs nothing. --sbatch submits one job per step, chained with
# afterany dependencies: a step that does not meet its gate exits 1 after writing all of its outputs (sacct shows the job
# as FAILED), and the chain goes on; a step that crashes leaves its outputs missing and the next step stops with a
# message saying so. The repository is put in front of any PYTHONPATH you have.
# Locally the steps run one after the other and the exit status is the highest one.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(dirname "$HERE")"
PYTHON="${PYTHON:-python3}"

# step -> cpus, memory, walltime (the steps that read the obs need at most 1.4 GB and percell_tag 29 GB, each in under 3 minutes on the full atlas)
declare -A SCRIPT=( [consensus_tiers]=v1_consensus_tiers.py [immune_subtypes]=v1_immune_subtypes.py [marker_auroc]=v2_marker_auroc.py
  [per_study]=v2_per_study.py [loso]=v2_loso.py [puram_transfer]=v2_puram_transfer.py [scib]=v2_scib.py
  [concordance]=v3_concordance.py [percell_tag]=v3_percell_tag.py [gsa_recheck]=v3_gsa_recheck.py [tme_contrast]=v3_tme_contrast.py
  [chemistry]=v3_chemistry.py [strain]=v3_strain_pc.py [tropism]=v3_tropism.py [numbat]=numbat_12.py
  [append]=append_validation_obs.py [report]=build_validation_report.py )
declare -A RES=( [consensus_tiers]="2 8G 00:30:00" [immune_subtypes]="16 128G 04:00:00" [marker_auroc]="8 128G 03:00:00"
  [per_study]="1 4G 00:30:00" [loso]="16 360G 08:00:00" [puram_transfer]="8 128G 03:00:00" [scib]="12 128G 04:00:00"
  [concordance]="2 8G 00:30:00" [percell_tag]="4 48G 01:00:00" [gsa_recheck]="2 8G 00:30:00" [tme_contrast]="2 8G 00:30:00"
  [chemistry]="2 8G 00:30:00" [strain]="2 8G 00:30:00" [tropism]="4 32G 01:00:00" [numbat]="16 480G 24:00:00"
  [append]="4 64G 02:00:00" [report]="2 8G 00:30:00" )
declare -A GROUP=( [annotation]="consensus_tiers immune_subtypes marker_auroc per_study loso puram_transfer scib"
  [hpv]="concordance percell_tag gsa_recheck tme_contrast chemistry strain"
  [cheap]="consensus_tiers per_study concordance percell_tag gsa_recheck tme_contrast chemistry strain"
  [all]="consensus_tiers immune_subtypes marker_auroc per_study loso puram_transfer scib concordance percell_tag gsa_recheck tme_contrast chemistry strain report" )
STEPS_LIST="consensus_tiers immune_subtypes marker_auroc per_study loso puram_transfer scib concordance percell_tag gsa_recheck tme_contrast chemistry strain numbat tropism append report"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "error: $*" >&2; exit 2; }

DRY=0; SB=0; STEPS=(); EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --dry-run) DRY=1; shift ;;
    --sbatch) SB=1; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    -*) die "unknown option $1 (see --help)" ;;
    *) STEPS+=("$1"); shift ;;
  esac
done
[ ${#STEPS[@]} -gt 0 ] || { usage >&2; exit 2; }

# expand groups, check names
EXPANDED=()
for s in "${STEPS[@]}"; do
  if [ -n "${GROUP[$s]:-}" ]; then read -r -a g <<< "${GROUP[$s]}"; EXPANDED+=("${g[@]}")
  elif [ -n "${SCRIPT[$s]:-}" ]; then EXPANDED+=("$s")
  else die "unknown step '$s'; steps: $STEPS_LIST; groups: annotation hpv cheap all"; fi
done

# the number of samples of the Numbat panel is the number of rows of the sample file
panel_size() { grep -c . "$REPO/assets/numbat_validation_samples.txt"; }

# the EXTRA args one step takes: an option a script does not know would stop it ("unrecognized arguments")
declare -A NO_ATLAS=( [tropism]=1 [report]=1 )
declare -A WITH_META=( [concordance]=1 [percell_tag]=1 [gsa_recheck]=1 [tme_contrast]=1 [chemistry]=1 )
STEP_EXTRA=()
step_extra() {
  local step="$1" i=0 a opt takes_value take
  STEP_EXTRA=()
  while [ "$i" -lt "${#EXTRA[@]}" ]; do
    a="${EXTRA[$i]}"; opt="${a%%=*}"; takes_value=0; [ "$opt" = "$a" ] && [[ "$a" == --* ]] && takes_value=1
    take=1
    case "$opt" in
      --atlas) [ -z "${NO_ATLAS[$step]:-}" ] || take=0 ;;
      --meta-dir) [ -n "${WITH_META[$step]:-}" ] || take=0 ;;
    esac
    if [ "$take" -eq 1 ]; then STEP_EXTRA+=("$a"); fi
    i=$((i + 1))
    if [ "$takes_value" -eq 1 ] && [ "$i" -lt "${#EXTRA[@]}" ] && [[ "${EXTRA[$i]}" != --* ]]; then
      if [ "$take" -eq 1 ]; then STEP_EXTRA+=("${EXTRA[$i]}"); fi
      i=$((i + 1))
    fi
  done
}

# command of a step as a shell-quoted string; @TASK@ stands for the array task id (numbat: $2 is the panel index of a local run)
step_command() {
  local step="$1" idx="${2:-@TASK@}" extra=() cmd=()
  cmd=("$PYTHON" "$HERE/${SCRIPT[$step]}")
  if [ "$step" = numbat ]; then
    local sif="${SCFORGE_NUMBAT_SIF:-${SCFORGE_CONTAINERS_DIR:-$REPO/containers}/numbat.sif}"
    # no image named and none in the default place: stop, also for a dry run (nothing says where it would be)
    if [ -z "${SCFORGE_NUMBAT_SIF:-}" ] && [ ! -f "$sif" ]; then
      die "numbat needs SCFORGE_NUMBAT_SIF (the Numbat apptainer image; build it from containers/numbat.def, see containers/README.md; default $sif)"
    fi
    # a dry run only prints the command; a real run (or a submission) needs the image to exist
    if [ "$DRY" -eq 0 ] && [ ! -f "$sif" ]; then
      die "numbat image not found: $sif (SCFORGE_NUMBAT_SIF, or build containers/numbat.def, see containers/README.md)"
    fi
    cmd+=(--index "$idx")
    cmd+=(--sif "$sif")
  fi
  step_extra "$step"
  if [ ${#STEP_EXTRA[@]} -gt 0 ]; then cmd+=("${STEP_EXTRA[@]}"); fi
  local out; out="$(printf 'PYTHONPATH=%q ' "$REPO${PYTHONPATH:+:$PYTHONPATH}"; printf '%q ' "${cmd[@]}")"
  printf '%s' "${out% }"
}

JID=""
submit() {   # $1 step, $2 dependency job id or ""; sets JID
  local step="$1" dep="$2" cpus mem wall opts=() cmdstr
  read -r cpus mem wall <<< "${RES[$step]}"
  [ -n "${HNSCOPE_OUT_DIR:-}" ] || [ "$DRY" -eq 1 ] || die "--sbatch needs HNSCOPE_OUT_DIR for the job logs (README.md, section 'Data access')"
  local logdir="${HNSCOPE_OUT_DIR:-\$HNSCOPE_OUT_DIR}/validation/logs"
  [ "$DRY" -eq 1 ] || mkdir -p "$logdir"
  opts=(--job-name="val_$step" --cpus-per-task="$cpus" --mem="$mem" --time="$wall")
  if [ "$step" = numbat ]; then
    opts+=(--array="1-$(panel_size)%${NUMBAT_PARALLEL:-3}" --output="$logdir/${step}_%A_%a.log")
  else
    opts+=(--output="$logdir/${step}_%j.log")
  fi
  [ -z "$dep" ] || opts+=(--dependency="afterany:$dep")
  cmdstr="$(step_command "$step")"
  cmdstr="${cmdstr//@TASK@/\$SLURM_ARRAY_TASK_ID}"
  if [ "$DRY" -eq 1 ]; then
    echo "sbatch --parsable ${SBATCH_ARGS:-} ${opts[*]} --wrap '$cmdstr'"
    JID="dry-$step"
  else
    # the job keeps the step's exit status (sacct shows a step whose gate is not met as FAILED, with its outputs written);
    # the afterany dependency lets the chain go on
    # shellcheck disable=SC2086
    JID="$(sbatch --parsable ${SBATCH_ARGS:-} "${opts[@]}" --wrap "$cmdstr")"
    echo "submitted $step as job $JID" >&2
  fi
}

if [ "$SB" -eq 1 ]; then
  prev=""
  for step in "${EXPANDED[@]}"; do
    submit "$step" "$prev"
    prev="$JID"
  done
  exit 0
fi

worst=0
for step in "${EXPANDED[@]}"; do
  tasks=(@TASK@)
  if [ "$step" = numbat ]; then read -r -a tasks <<< "$(seq 1 "$(panel_size)" | tr '\n' ' ')"; fi   # a local run takes the panel in array order
  for task in "${tasks[@]}"; do
    cmdstr="$(step_command "$step" "$task")"
    if [ "$DRY" -eq 1 ]; then echo "$cmdstr"; continue; fi
    echo "=== $step${task/@TASK@/}: $(date '+%F %T')" >&2
    rc=0; eval "env $cmdstr" || rc=$?
    echo "=== $step${task/@TASK@/}: exit $rc" >&2
    [ "$rc" -le "$worst" ] || worst="$rc"
  done
done
exit "$worst"
