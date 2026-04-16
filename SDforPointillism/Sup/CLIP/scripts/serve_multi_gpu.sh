#!/usr/bin/env bash
set -euo pipefail

GPUS="0"
BASE_PORT="18080"
HOST="0.0.0.0"
MODEL_NAME="ViT-B-32"
PRETRAINED="laion2b_s34b_b79k"
PRECISION="fp16"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2 ;;
    --base-port) BASE_PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    --pretrained) PRETRAINED="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

IFS=',' read -r -a GPU_ARR <<< "${GPUS}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${ROOT_DIR}/logs/clip" "${ROOT_DIR}/run"

TS="$(date +%Y%m%d_%H%M%S)"

for idx in "${!GPU_ARR[@]}"; do
  gpu="${GPU_ARR[$idx]}"
  port=$((BASE_PORT + idx))
  log="${ROOT_DIR}/logs/clip/clip_gpu${gpu}_port${port}_${TS}.log"
  pid_file="${ROOT_DIR}/run/clip_gpu${gpu}_port${port}.pid"

  if [[ -f "${pid_file}" ]]; then
    old_pid="$(cat "${pid_file}" || true)"
    if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" >/dev/null 2>&1; then
      echo "[WARN] clip server already running pid=${old_pid} gpu=${gpu} port=${port}"
      continue
    fi
  fi

  echo "Launching GPU=${gpu} on port=${port} (log: ${log})"
  (
    cd "${ROOT_DIR}"
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export PYTHONPATH="${ROOT_DIR}/src"
    # 用 setsid + stdin=/dev/null（若 setsid 不存在则回退），确保终端退出不会影响后台进程
    SETSID=()
    if command -v setsid >/dev/null 2>&1; then
      SETSID=(setsid)
    fi
    nohup "${SETSID[@]}" python3 -m clip_eval.serve </dev/null \
      --host "${HOST}" \
      --port "${port}" \
      --device "cuda:0" \
      --model-name "${MODEL_NAME}" \
      --pretrained "${PRETRAINED}" \
      --precision "${PRECISION}" \
      >"${log}" 2>&1 &
    echo $! > "${pid_file}"
  )
done

echo "Done. Use: tail -f logs/clip/*.log"

