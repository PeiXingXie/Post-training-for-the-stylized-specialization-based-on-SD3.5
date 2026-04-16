#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

mkdir -p "${ROOT_DIR}/logs/clip" "${ROOT_DIR}/run"

LOG_FILE="${ROOT_DIR}/logs/clip/supervisor_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="${ROOT_DIR}/run/clip_supervisor.pid"

echo "[INFO] root=${ROOT_DIR}"
echo "[INFO] log=${LOG_FILE}"

if [[ -f "${PID_FILE}" ]]; then
  old_pid="$(cat "${PID_FILE}" || true)"
  if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" >/dev/null 2>&1; then
    echo "[WARN] clip supervisor already running pid=${old_pid}"
    exit 0
  fi
fi

# default args (can be overridden by CLI)
GPUS="0"
BASE_PORT="18080"

args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  if [[ "${args[$i]}" == "--gpus" ]] && [[ $((i+1)) -lt ${#args[@]} ]]; then
    GPUS="${args[$((i+1))]}"
  fi
  if [[ "${args[$i]}" == "--base-port" ]] && [[ $((i+1)) -lt ${#args[@]} ]]; then
    BASE_PORT="${args[$((i+1))]}"
  fi
done

(
  cd "${ROOT_DIR}"
  export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
  # 用 setsid + stdin=/dev/null（若 setsid 不存在则回退），确保终端退出不会影响后台进程
  SETSID=()
  if command -v setsid >/dev/null 2>&1; then
    SETSID=(setsid)
  fi
  nohup "${SETSID[@]}" python3 -m clip_eval.supervisor "$@" </dev/null \
    > "${LOG_FILE}" 2>&1 &
  echo $! > "${PID_FILE}"
)

pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
sleep 0.5

if ! kill -0 "${pid}" >/dev/null 2>&1; then
  echo "[ERROR] clip supervisor exited quickly, pid=${pid}"
  rm -f "${PID_FILE}" || true
  echo "[ERROR] last log lines:"
  tail -n 80 "${LOG_FILE}" || true
  exit 1
fi

# Wait for /health on all ports (best-effort)
IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
ok=1
for idx in "${!GPU_ARR[@]}"; do
  port=$((BASE_PORT + idx))
  ready=0
  for _ in $(seq 1 45); do
    if ! kill -0 "${pid}" >/dev/null 2>&1; then
      break
    fi
    if curl -s -m 1 "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 1
  done
  if [[ "${ready}" != "1" ]]; then
    ok=0
    echo "[WARN] /health not ready yet on port=${port}"
  fi
done

if [[ "${ok}" == "1" ]]; then
  echo "[OK] started clip supervisor pid=${pid} (gpus=${GPUS}, base_port=${BASE_PORT})"
else
  echo "[WARN] clip supervisor pid=${pid} started, but not all ports are ready yet."
  echo "[WARN] check logs: ${LOG_FILE}"
fi

