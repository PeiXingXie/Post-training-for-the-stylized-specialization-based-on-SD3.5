#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PID_FILE="${ROOT_DIR}/run/supervisor.pid"

if [[ -f "${PID_FILE}" ]]; then
  pid="$(cat "${PID_FILE}" || true)"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" >/dev/null 2>&1; then
    echo "[OK] supervisor running pid=${pid}"
  else
    echo "[WARN] supervisor not running (pid file exists: ${pid})"
  fi
else
  echo "[INFO] no pid file"
fi

if [[ -f "${ROOT_DIR}/run/effective_config.json" ]]; then
  router_port="$(python3 - <<'PY'
import json
from pathlib import Path
cfg = json.loads(Path("run/effective_config.json").read_text())
print(cfg.get("router",{}).get("port",9000))
PY
)"
  echo "[INFO] probing http://127.0.0.1:${router_port}/health"
  curl -s "http://127.0.0.1:${router_port}/health" || true
  echo
fi

