#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

mkdir -p "${ROOT_DIR}/logs" "${ROOT_DIR}/run"

LOG_FILE="${ROOT_DIR}/logs/supervisor_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="${ROOT_DIR}/run/supervisor.pid"

echo "[INFO] root=${ROOT_DIR}"
echo "[INFO] log=${LOG_FILE}"

if [[ -f "${PID_FILE}" ]]; then
  old_pid="$(cat "${PID_FILE}" || true)"
  if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" >/dev/null 2>&1; then
    echo "[WARN] supervisor already running pid=${old_pid}"
    exit 0
  fi
fi

(
  cd "${ROOT_DIR}"
  # 用 `--` 分隔，避免顶层 CLI 误解析后续参数（如 --config）
  nohup python3 -m localserver supervisor -- --config "configs/default.yaml" "$@" \
    > "${LOG_FILE}" 2>&1 &
  echo $! > "${PID_FILE}"
)

pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
sleep 0.5
if kill -0 "${pid}" >/dev/null 2>&1; then
  # 尝试等待路由端口就绪（避免“pid 存活但端口未监听/已秒退”的误判）
  router_port="9000"
  args=("$@")
  for ((i=0; i<${#args[@]}; i++)); do
    if [[ "${args[$i]}" == "--router-port" ]] && [[ $((i+1)) -lt ${#args[@]} ]]; then
      router_port="${args[$((i+1))]}"
    fi
  done

  ok=0
  for _ in $(seq 1 30); do
    if ! kill -0 "${pid}" >/dev/null 2>&1; then
      break
    fi
    if curl -s -m 1 "http://127.0.0.1:${router_port}/health" >/dev/null 2>&1; then
      ok=1
      break
    fi
    sleep 1
  done

  if [[ "${ok}" == "1" ]]; then
    echo "[OK] started supervisor pid=${pid} (router_port=${router_port})"
  else
    echo "[WARN] supervisor pid=${pid} started, but router not ready yet (router_port=${router_port})."
    echo "[WARN] check logs: ${LOG_FILE}"
  fi
else
  echo "[ERROR] supervisor exited quickly, pid=${pid}"
  rm -f "${PID_FILE}" || true
  echo "[ERROR] last log lines:"
  tail -n 50 "${LOG_FILE}" || true
  exit 1
fi

