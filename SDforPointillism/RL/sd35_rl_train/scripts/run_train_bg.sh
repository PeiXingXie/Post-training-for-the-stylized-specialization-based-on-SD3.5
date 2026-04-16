#!/usr/bin/env bash
set -euo pipefail

# Run RL training in background (survives terminal close).
# - Captures full stdout/stderr into output_dir/logs/
# - Writes pid/pgid/log path into output_dir/
#
# Usage:
#   bash scripts/run_train_bg.sh --output_dir /abs/path/to/run ... (any train.py args)
#
# Stop:
#   bash scripts/stop_train_bg.sh --output_dir /abs/path/to/run

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OUTPUT_DIR=""
NUM_PROCESSES_ARG=""

TRAIN_ARGS=()

_take_output_dir() {
  local a="$1"
  local b="$2"
  if [[ -z "${OUTPUT_DIR}" && "$a" == "--output_dir" ]]; then
    OUTPUT_DIR="$b"
  elif [[ -z "${OUTPUT_DIR}" && "$a" == --output_dir=* ]]; then
    OUTPUT_DIR="${a#--output_dir=}"
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output_dir)
      OUTPUT_DIR="${2:-}"; shift 2;;
    --output_dir=*)
      OUTPUT_DIR="${1#--output_dir=}"; shift 1;;
    --num_processes)
      NUM_PROCESSES_ARG="${2:-}"; shift 2;;
    --num_processes=*)
      NUM_PROCESSES_ARG="${1#--num_processes=}"; shift 1;;
    *)
      TRAIN_ARGS+=("$1"); shift 1;;
  esac
done

if [[ -z "${OUTPUT_DIR}" ]]; then
  echo "ERROR: --output_dir is required for background run." >&2
  echo "Example: bash scripts/run_train_bg.sh --output_dir /path/to/outputs/run_007 --base_model_path ... (other args)" >&2
  exit 2
fi

mkdir -p "${OUTPUT_DIR}/logs"

ts="$(date +%Y%m%d_%H%M%S)"
LOG_PATH="${OUTPUT_DIR}/logs/accelerate_launch_${ts}.log"
PID_PATH="${OUTPUT_DIR}/train_bg.pid"
PGID_PATH="${OUTPUT_DIR}/train_bg.pgid"
CMD_PATH="${OUTPUT_DIR}/train_bg.cmd"
INFO_PATH="${OUTPUT_DIR}/train_bg.info"

echo "cd \"$ROOT_DIR\" && accelerate launch --num_processes <N> scripts/train.py --output_dir \"${OUTPUT_DIR}\" ${TRAIN_ARGS[*]}" > "${CMD_PATH}"

NUM_PROCESSES="${NUM_PROCESSES_ARG:-${NUM_PROCESSES:-}}"

if [[ -n "${NUM_PROCESSES}" ]]; then
  LAUNCH_CMD=(accelerate launch --num_processes "${NUM_PROCESSES}" scripts/train.py --output_dir "${OUTPUT_DIR}" "${TRAIN_ARGS[@]}")
else
  # Keep default behavior if user didn't specify.
  LAUNCH_CMD=(accelerate launch scripts/train.py --output_dir "${OUTPUT_DIR}" "${TRAIN_ARGS[@]}")
fi

echo "Launching in background..."
echo "  output_dir: ${OUTPUT_DIR}"
echo "  log:        ${LOG_PATH}"

# Start a new session so closing the terminal won't send SIGHUP to the training.
(
  umask 022
  exec setsid nohup "${LAUNCH_CMD[@]}" >> "${LOG_PATH}" 2>&1 < /dev/null
) &

pid="$!"
echo "${pid}" > "${PID_PATH}"

# Best-effort PGID capture
sleep 0.2
pgid="$(ps -o pgid= -p "${pid}" 2>/dev/null | tr -d ' ' || true)"
if [[ -n "${pgid}" ]]; then
  echo "${pgid}" > "${PGID_PATH}"
fi

{
  echo "pid=${pid}"
  echo "pgid=${pgid}"
  echo "log=${LOG_PATH}"
  echo "started_at=${ts}"
} > "${INFO_PATH}"

echo "Done."
echo "  pid file:   ${PID_PATH}"
echo "  pgid file:  ${PGID_PATH}"
echo "  info file:  ${INFO_PATH}"
echo "To stop: bash scripts/stop_train_bg.sh --output_dir \"${OUTPUT_DIR}\""

