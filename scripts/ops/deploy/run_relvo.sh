#!/usr/bin/env bash
set -euo pipefail

# Run any RelVO-E2E CLI command inside the prebuilt PyTorch 2.7.1 + CUDA 12.8 container.
# Examples:
#   ./scripts/ops/deploy/run_relvo.sh video data/videos/demo.mp4 --fps 10 --t-base-cam
#   ./scripts/ops/deploy/run_relvo.sh images data/frames/seq_0001 --calib configs/camera_calib.yaml --plot
#   ./scripts/ops/deploy/run_relvo.sh shard data/processed/val_0001.npz --plot
#   ./scripts/ops/deploy/run_relvo.sh pytest tests/test_relvo_e2e.py
#   ./scripts/ops/deploy/run_relvo.sh exec python3 scripts/test/odometry/run_odometry.py --help

IMAGE="${RELVO_IMAGE:-192.168.1.5:5000/lingbot-mono-vo:0.0.1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/pyproject.toml" ]]; then
  HOST_DIR="${SCRIPT_DIR}"
else
  HOST_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
fi
CKPT="/workspace/weights/relvo_step30000_infer.pt"
MODEL_CFG="configs/model_relvo_e2e.yaml"
TRAIN_CFG="configs/train_relvo_a100.yaml"

CMD="${1:-help}"
shift || true

run_in_docker() {
  docker run --rm --gpus all --ipc=host \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e MPLCONFIGDIR=/tmp/matplotlib \
    -e PYTHONPATH=/workspace/src \
    -v "${HOST_DIR}:/workspace" \
    -w /workspace \
    --entrypoint "$1" \
    "${IMAGE}" "${@:2}"
}

case "${CMD}" in
  video)
    run_in_docker python3 scripts/test/odometry/video_to_odometry.py "$@" \
      --ckpt "${CKPT}" --model-config "${MODEL_CFG}" --train-config "${TRAIN_CFG}"
    ;;
  images)
    run_in_docker python3 scripts/test/odometry/run_odometry.py --images "$@" \
      --ckpt "${CKPT}" --model-config "${MODEL_CFG}" --train-config "${TRAIN_CFG}" --mode incremental
    ;;
  shard)
    run_in_docker python3 scripts/test/odometry/run_odometry.py --shard "$@" \
      --ckpt "${CKPT}" --model-config "${MODEL_CFG}" --train-config "${TRAIN_CFG}" --mode incremental
    ;;
  pytest)
    run_in_docker pytest "$@"
    ;;
  exec)
    run_in_docker "$@"
    ;;
  *)
    cat <<'EOF'
Usage: ./scripts/ops/deploy/run_relvo.sh <command> [args...]

Commands:
  video <mp4|dir> [extra args]    Run video_to_odometry.py with relvo_step30000_infer.pt
  images <folder> [extra args]    Run run_odometry.py --images with relvo_step30000_infer.pt
  shard <npz> [extra args]        Run run_odometry.py --shard with relvo_step30000_infer.pt
  pytest [args]                   Run pytest inside prebuilt container
  exec <cmd> [args]               Run arbitrary command inside prebuilt container
EOF
    ;;
esac
