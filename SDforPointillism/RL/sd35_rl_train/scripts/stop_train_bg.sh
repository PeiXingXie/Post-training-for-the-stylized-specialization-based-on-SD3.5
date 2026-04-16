#!/usr/bin/env bash
set -euo pipefail

# Stop background RL training started by run_train_bg.sh
#
# Usage:
#   bash scripts/stop_train_bg.sh --output_dir /abs/path/to/run
#
# It will try SIGTERM first, then SIGKILL after a timeout.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OUTPUT_DIR=""
if [[ "${1:-}" == "--output_dir" && -n "${2:-}" ]]; then
  OUTPUT_DIR="$2"
elif [[ "${1:-}" == --output_dir=* ]]; then
  OUTPUT_DIR="${1#--output_dir=}"
fi

if [[ -z "${OUTPUT_DIR}" ]]; then
  echo "ERROR: --output_dir is required." >&2
  exit 2
fi

PID_PATH="${OUTPUT_DIR}/train_bg.pid"
PGID_PATH="${OUTPUT_DIR}/train_bg.pgid"
INFO_PATH="${OUTPUT_DIR}/train_bg.info"

pid=""
pgid=""
if [[ -f "${PID_PATH}" ]]; then
  pid="$(cat "${PID_PATH}" | tr -d ' \n' || true)"
fi
if [[ -f "${PGID_PATH}" ]]; then
  pgid="$(cat "${PGID_PATH}" | tr -d ' \n' || true)"
fi

if [[ -z "${pid}" && -z "${pgid}" ]]; then
  echo "ERROR: no pid/pgid found under ${OUTPUT_DIR} (expected ${PID_PATH} / ${PGID_PATH})." >&2
  exit 3
fi

_is_running() {
  local p="$1"
  [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null
}

echo "Stopping training..."
echo "  output_dir: ${OUTPUT_DIR}"
[[ -n "${pid}" ]] && echo "  pid:        ${pid}"
[[ -n "${pgid}" ]] && echo "  pgid:       ${pgid}"
[[ -f "${INFO_PATH}" ]] && echo "  info:       ${INFO_PATH}"

term_sent=0
if [[ -n "${pgid}" ]]; then
  # kill process group (preferred)
  if kill -TERM -- "-${pgid}" 2>/dev/null; then
    term_sent=1
  fi
fi

if [[ "${term_sent}" -eq 0 && -n "${pid}" ]]; then
  kill -TERM "${pid}" 2>/dev/null || true
fi

timeout_sec="${STOP_TIMEOUT_SEC:-30}"
deadline=$(( $(date +%s) + timeout_sec ))

while true; do
  if [[ -n "${pid}" && "$(_is_running "${pid}" && echo yes || echo no)" == "no" ]]; then
    break
  fi
  now="$(date +%s)"
  if (( now >= deadline )); then
    break
  fi
  sleep 1
done

if [[ -n "${pid}" && "$(_is_running "${pid}" && echo yes || echo no)" == "yes" ]]; then
  echo "Process still running after ${timeout_sec}s; sending SIGKILL..."
  if [[ -n "${pgid}" ]]; then
    kill -KILL -- "-${pgid}" 2>/dev/null || true
  fi
  kill -KILL "${pid}" 2>/dev/null || true
fi

echo "Stopped (or already exited)."

