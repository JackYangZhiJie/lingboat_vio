#!/usr/bin/env bash
set -euo pipefail

# Manage RelVO-E2E + optional LingBot-Map 2.0 Teacher HTTP server on port 8765.
# Uses the existing host conda env (/home/miji001/Program/lingbot/envs/lingbot-map2)
# so both RelVO-E2E and LingBot-Map 2.0 (flashinfer) run natively with zero installs.
#
# Usage:
#   ./scripts/ops/deploy/start_relvo_server.sh [start|restart|stop|status|logs]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/pyproject.toml" ]]; then
  HOST_DIR="${SCRIPT_DIR}"
else
  HOST_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
fi

ACTION="${1:-restart}"
PORT="${RELVO_PORT:-8765}"
PYTHON="${RELVO_PYTHON:-/home/miji001/Program/lingbot/envs/lingbot-map2/bin/python}"
CKPT="${RELVO_CKPT:-${HOST_DIR}/weights/relvo_step30000_infer.pt}"
TEACHER_REPO="${RELVO_TEACHER_REPO:-/home/miji001/Program/lingbot/lingbot-map-v2}"
PID_FILE="${HOST_DIR}/logs/relvo_server.pid"
LOG_FILE="${HOST_DIR}/logs/relvo_server.log"

mkdir -p "${HOST_DIR}/logs"

stop_server() {
  # Remove legacy docker container if it still exists and holds port 8765
  if command -v docker >/dev/null 2>&1; then
    docker rm -f lingbot-relvo >/dev/null 2>&1 || true
  fi
  if [[ -f "${PID_FILE}" ]]; then
    local pid
    pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
      for _ in $(seq 1 20); do
        kill -0 "${pid}" 2>/dev/null || break
        sleep 0.25
      done
      kill -9 "${pid}" 2>/dev/null || true
    fi
    rm -f "${PID_FILE}"
  fi
  # Ensure no orphaned relvo_server.py remains on this repo
  pkill -f "scripts/ops/deploy/relvo_server.py" 2>/dev/null || true
}

start_server() {
  if [[ ! -x "${PYTHON}" ]]; then
    echo "[error] Python not found: ${PYTHON}" >&2
    exit 1
  fi
  cd "${HOST_DIR}"
  LINGBOT_ROOT="${LINGBOT_ROOT:-/home/miji001/Program/lingbot}"
  export CUDA_HOME="${LINGBOT_ROOT}/envs/lingbot-map2"
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export TMPDIR="${LINGBOT_ROOT}/tmp"
  export XDG_CACHE_HOME="${LINGBOT_ROOT}/cache/xdg"
  export HF_HOME="${LINGBOT_ROOT}/cache/hf"
  export TORCH_HOME="${LINGBOT_ROOT}/cache/torch"
  export TRITON_CACHE_DIR="${LINGBOT_ROOT}/cache/triton"
  export TORCHINDUCTOR_CACHE_DIR="${LINGBOT_ROOT}/cache/torchinductor"
  export FLASHINFER_WORKSPACE_BASE="${LINGBOT_ROOT}/cache/flashinfer"
  export CUDA_CACHE_PATH="${LINGBOT_ROOT}/cache/cuda"
  export PYTHONNOUSERSITE=1
  export PYTHONPATH="${HOST_DIR}/src"
  export PYTHONUNBUFFERED=1
  mkdir -p "${TMPDIR}" "${XDG_CACHE_HOME}" "${HF_HOME}" "${TORCH_HOME}" \
    "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${FLASHINFER_WORKSPACE_BASE}" "${CUDA_CACHE_PATH}"
  nohup "${PYTHON}" scripts/ops/deploy/relvo_server.py \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --ckpt "${CKPT}" \
    --model-config configs/model_relvo_e2e.yaml \
    --train-config configs/train_relvo_a100.yaml \
    --calib configs/camera_calib.yaml \
    --outputs-root outputs/odom \
    --teacher-repo "${TEACHER_REPO}" \
    --teacher-python "${PYTHON}" \
    >> "${LOG_FILE}" 2>&1 < /dev/null &
  local pid=$!
  echo "${pid}" > "${PID_FILE}"
  echo "[ok] relvo_server started (pid=${pid}) -> http://0.0.0.0:${PORT}"
  echo "[log] ${LOG_FILE}"
}

case "${ACTION}" in
  start)
    stop_server
    start_server
    ;;
  restart)
    stop_server
    sleep 0.5
    start_server
    ;;
  stop)
    stop_server
    echo "[ok] relvo_server stopped"
    ;;
  status)
    if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
      echo "[ok] running pid=$(cat "${PID_FILE}")"
      curl -s "http://127.0.0.1:${PORT}/health" || true
      echo ""
    else
      echo "[stopped] relvo_server not running"
      exit 1
    fi
    ;;
  logs)
    tail -n 60 -f "${LOG_FILE}"
    ;;
  *)
    echo "Usage: $0 [start|restart|stop|status|logs]" >&2
    exit 1
    ;;
esac
