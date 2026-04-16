#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PID_FILE="${ROOT_DIR}/run/clip_supervisor.pid"

if [[ ! -f "${PID_FILE}" ]]; then
  echo "[INFO] no clip supervisor pid file: ${PID_FILE}"
  exit 0
fi

pid="$(cat "${PID_FILE}" || true)"
if [[ -z "${pid}" ]]; then
  echo "[INFO] empty pid file"
  rm -f "${PID_FILE}" || true
  exit 0
fi

if kill -0 "${pid}" >/dev/null 2>&1; then
  echo "[INFO] stopping clip supervisor pid=${pid}"
  kill "${pid}" || true
  for _ in $(seq 1 60); do
    if kill -0 "${pid}" >/dev/null 2>&1; then
      sleep 1
    else
      break
    fi
  done
  if kill -0 "${pid}" >/dev/null 2>&1; then
    echo "[WARN] clip supervisor still alive, SIGKILL"
    kill -9 "${pid}" || true
  fi
else
  echo "[INFO] clip supervisor not running pid=${pid}"
fi

rm -f "${PID_FILE}" || true
echo "[OK] clip supervisor stopped"

