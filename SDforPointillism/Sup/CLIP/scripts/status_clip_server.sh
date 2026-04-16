#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

RUN_DIR="${ROOT_DIR}/run"
SUP_PID_FILE="${RUN_DIR}/clip_supervisor.pid"

if [[ ! -d "${RUN_DIR}" ]]; then
  echo "[INFO] no run dir: ${RUN_DIR}"
  exit 0
fi

if [[ -f "${SUP_PID_FILE}" ]]; then
  sup_pid="$(cat "${SUP_PID_FILE}" 2>/dev/null || true)"
  if [[ -n "${sup_pid}" ]] && kill -0 "${sup_pid}" >/dev/null 2>&1; then
    echo "[OK] supervisor running pid=${sup_pid}"
  else
    echo "[WARN] supervisor stale (pid file exists: ${sup_pid})"
  fi
else
  echo "[INFO] no supervisor pid file"
fi

shopt -s nullglob
pid_files=("${RUN_DIR}"/clip_gpu*_port*.pid)
shopt -u nullglob

if [[ ${#pid_files[@]} -eq 0 ]]; then
  echo "[INFO] no clip pid files under ${RUN_DIR}"
  exit 0
fi

for pf in "${pid_files[@]}"; do
  pid="$(cat "${pf}" 2>/dev/null || true)"
  name="$(basename "${pf}")"
  # name: clip_gpu${gpu}_port${port}.pid
  port="$(echo "${name}" | sed -n 's/.*_port\([0-9]\+\)\.pid/\1/p')"

  if [[ -n "${pid}" ]] && kill -0 "${pid}" >/dev/null 2>&1; then
    echo "[OK] running ${name} pid=${pid}"
    if [[ -n "${port}" ]]; then
      if curl -s -m 1 "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
        echo "      health: ok (port=${port})"
      else
        echo "      health: fail (port=${port})"
      fi
    fi
  else
    echo "[WARN] stale ${name} pid=${pid}"
  fi
done

