#!/usr/bin/env bash
set -euo pipefail

GPU="${1:-0}"
PORT="${2:-18080}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${ROOT_DIR}/logs/clip" "${ROOT_DIR}/run"

TS="$(date +%Y%m%d_%H%M%S)"
LOG="${ROOT_DIR}/logs/clip/clip_gpu${GPU}_port${PORT}_${TS}.log"
PID_FILE="${ROOT_DIR}/run/clip_gpu${GPU}_port${PORT}.pid"

echo "Launching GPU=${GPU} on port=${PORT} (log: ${LOG})"
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONPATH="${ROOT_DIR}/src"

EXTRA_ARGS=()
if [[ $# -gt 2 ]]; then
  EXTRA_ARGS=("${@:3}")
fi

if [[ -f "${PID_FILE}" ]]; then
  old_pid="$(cat "${PID_FILE}" || true)"
  if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" >/dev/null 2>&1; then
    echo "[WARN] clip server already running pid=${old_pid} gpu=${GPU} port=${PORT}"
    exit 0
  fi
fi

(
  cd "${ROOT_DIR}"
  # 用 setsid + stdin=/dev/null（若 setsid 不存在则回退），确保终端退出不会影响后台进程
  SETSID=()
  if command -v setsid >/dev/null 2>&1; then
    SETSID=(setsid)
  fi
  nohup "${SETSID[@]}" python3 -m clip_eval.serve </dev/null \
    --host "0.0.0.0" \
    --port "${PORT}" \
    --device "cuda:0" \
    "${EXTRA_ARGS[@]}" \
    >"${LOG}" 2>&1 &
  echo $! > "${PID_FILE}"
)

pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
sleep 0.5
if kill -0 "${pid}" >/dev/null 2>&1; then
  ok=0
  for _ in $(seq 1 30); do
    if ! kill -0 "${pid}" >/dev/null 2>&1; then
      break
    fi
    if curl -s -m 1 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      ok=1
      break
    fi
    sleep 1
  done

  if [[ "${ok}" == "1" ]]; then
    echo "[OK] started clip server pid=${pid} (gpu=${GPU}, port=${PORT})"
  else
    echo "[WARN] clip server pid=${pid} started, but /health not ready yet (port=${PORT})."
    echo "[WARN] check logs: ${LOG}"
  fi
else
  echo "[ERROR] clip server exited quickly, pid=${pid}"
  rm -f "${PID_FILE}" || true
  echo "[ERROR] last log lines:"
  tail -n 50 "${LOG}" || true
  exit 1
fi

