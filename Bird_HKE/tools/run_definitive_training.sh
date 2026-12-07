#!/usr/bin/env bash
# Detached structured training lanes, using the same GPU=model:scenario syntax
# as comparison_models/scripts/run_definitive_training.sh.
# Example:
# bash Bird_HKE/tools/run_definitive_training.sh --batch 64 --val-batch 128 --workers 16 \
#     1=cg:FD vit:FD local:FD
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PYTHON="$(command -v python)"
SESSION=birdhke-train
BATCH=32
VAL_BATCH=64
WORKERS=8
GPUS=()
JOBS=()
die() { echo "LAUNCHER REFUSED: $*" >&2; exit 2; }
while [ "$#" -gt 0 ]; do
  case "$1" in
    --batch) [ "$#" -ge 2 ] || die "$1 needs a value"; BATCH="$2"; shift 2 ;;
    --val-batch) [ "$#" -ge 2 ] || die "$1 needs a value"; VAL_BATCH="$2"; shift 2 ;;
    --workers) [ "$#" -ge 2 ] || die "$1 needs a value"; WORKERS="$2"; shift 2 ;;
    --session) [ "$#" -ge 2 ] || die "$1 needs a value"; SESSION="$2"; shift 2 ;;
    *=*)
      gpu="${1%%=*}"; spec="${1#*=}"
      [[ "$gpu" =~ ^[0-9]+$ ]] || die "Invalid GPU: $gpu"
      GPUS+=("$gpu"); JOBS+=("$spec"); shift ;;
    *:*)
      [ "${#GPUS[@]}" -gt 0 ] || die "Start with GPU=model:scenario"
      i=$(( ${#GPUS[@]} - 1 ))
      JOBS[$i]="${JOBS[$i]} $1"; shift ;;
    *) die "Unknown argument: $1" ;;
  esac
done
[ "${#GPUS[@]}" -gt 0 ] || die "No GPU lanes specified"
[[ "$BATCH" =~ ^[1-9][0-9]*$ ]] && (( 64 % BATCH == 0 )) || die "Batch must divide 64"
[[ "$VAL_BATCH" =~ ^[1-9][0-9]*$ ]] || die "Invalid validation batch"
[[ "$WORKERS" =~ ^[0-9]+$ ]] || die "Invalid workers"
TMUX=(env -u LD_LIBRARY_PATH tmux)
declare -A seen_jobs seen_gpus
for i in "${!GPUS[@]}"; do
  gpu="${GPUS[$i]}"
  [[ ! "${seen_gpus[$gpu]+yes}" ]] || die "GPU $gpu has two lanes"
  seen_gpus[$gpu]=1
  [[ -n "${JOBS[$i]}" ]] || die "Empty lane"
  for spec in ${JOBS[$i]}; do
    [[ "$spec" =~ ^(local|cg|sum|vit|vision):(FD|OS|CS)$ ]] || die "Invalid run: $spec"
    [[ ! "${seen_jobs[$spec]+yes}" ]] || die "Duplicate run: $spec"
    seen_jobs[$spec]=1
  done
  if "${TMUX[@]}" has-session -t "=structured-gpu$gpu" 2>/dev/null; then
    die "Old structured-gpu$gpu session exists; check it before relaunching"
  fi
  if "${TMUX[@]}" list-windows -t "=$SESSION" -F '#{window_name}' 2>/dev/null | grep -Fxq "structured-gpu$gpu"; then
    die "Window $SESSION:structured-gpu$gpu already exists"
  fi
done
for i in "${!GPUS[@]}"; do
  gpu="${GPUS[$i]}"
  win="structured-gpu$gpu"
  lane="$(mktemp "${TMPDIR:-/tmp}/birdhke_structured_gpu${gpu}_XXXXXX")"
  log="$ROOT/structured_gpu$gpu.log"
  args=()
  for spec in ${JOBS[$i]}; do args+=("${spec/:/_}"); done
  {
    echo 'set -o pipefail'
    printf 'trap %q EXIT\n' "rm -f -- $(printf %q "$lane")"
    printf 'cd %q\n' "$ROOT"
    printf 'export PATH=%q\n' "$PATH"
    if [ -n "${LD_LIBRARY_PATH:-}" ]; then printf 'export LD_LIBRARY_PATH=%q\n' "$LD_LIBRARY_PATH"; else echo 'unset LD_LIBRARY_PATH'; fi
    if [ -n "${CONDA_PREFIX:-}" ]; then printf 'export CONDA_PREFIX=%q\n' "$CONDA_PREFIX"; fi
    if [ -n "${BIRD_HKE_TRAINED_MODELS_ROOT:-}" ]; then printf 'export BIRD_HKE_TRAINED_MODELS_ROOT=%q\n' "$BIRD_HKE_TRAINED_MODELS_ROOT"; else echo 'unset BIRD_HKE_TRAINED_MODELS_ROOT'; fi
    printf 'export CUDA_VISIBLE_DEVICES=%q\n' "$gpu"
    printf '%q ' "$PYTHON" -u Bird_HKE/tools/launch_structured_training.py --gpu 0 --batch "$BATCH" --val-batch "$VAL_BATCH" --workers "$WORKERS" --jobs "${args[@]}"
    printf '2>&1 | tee -a %q\n' "$log"
  } > "$lane"
  command="$(printf 'bash %q' "$lane")"
  if "${TMUX[@]}" has-session -t "=$SESSION" 2>/dev/null; then
    "${TMUX[@]}" new-window -d -t "$SESSION:" -n "$win" "$command"
  else
    "${TMUX[@]}" new-session -d -s "$SESSION" -n "$win" -c "$ROOT" "$command"
  fi
  echo "GPU $gpu -> $SESSION:$win | ${JOBS[$i]} | $log"
done
echo "Detached training lanes launched. Monitor with tail -f structured_gpu*.log."
