#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

RUN_DIR="${ROOT_DIR}/run"
SUP_PID_FILE="${RUN_DIR}/clip_supervisor.pid"

PORTS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ports) PORTS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -f "${SUP_PID_FILE}" ]]; then
  pid="$(cat "${SUP_PID_FILE}" 2>/dev/null || true)"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" >/dev/null 2>&1; then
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
    echo "[INFO] clip supervisor not running (pid file exists: ${pid})"
  fi
  rm -f "${SUP_PID_FILE}" || true
fi

if [[ ! -d "${RUN_DIR}" ]]; then
  echo "[INFO] no run dir: ${RUN_DIR}"
  exit 0
fi

targets=()
if [[ -n "${PORTS}" ]]; then
  IFS=',' read -r -a port_arr <<< "${PORTS}"
  for p in "${port_arr[@]}"; do
    p="$(echo "${p}" | xargs)"
    [[ -z "${p}" ]] && continue
    shopt -s nullglob
    for pf in "${RUN_DIR}"/clip_gpu*_port"${p}".pid; do
      targets+=("${pf}")
    done
    shopt -u nullglob
  done
else
  shopt -s nullglob
  targets=("${RUN_DIR}"/clip_gpu*_port*.pid)
  shopt -u nullglob
fi

if [[ ${#targets[@]} -eq 0 ]]; then
  echo "[INFO] no target clip pid files under ${RUN_DIR}"
  exit 0
fi

for pf in "${targets[@]}"; do
  pid="$(cat "${pf}" 2>/dev/null || true)"
  name="$(basename "${pf}")"
  if [[ -z "${pid}" ]]; then
    echo "[INFO] empty pid file: ${name}"
    rm -f "${pf}" || true
    continue
  fi

  if kill -0 "${pid}" >/dev/null 2>&1; then
    echo "[INFO] stopping ${name} pid=${pid}"
    kill "${pid}" || true
    for _ in $(seq 1 60); do
      if kill -0 "${pid}" >/dev/null 2>&1; then
        sleep 1
      else
        break
      fi
    done
    if kill -0 "${pid}" >/dev/null 2>&1; then
      echo "[WARN] still alive, SIGKILL: ${name} pid=${pid}"
      kill -9 "${pid}" || true
    fi
  else
    echo "[INFO] not running ${name} pid=${pid}"
  fi

  rm -f "${pf}" || true
done

echo "[OK] stopped"

