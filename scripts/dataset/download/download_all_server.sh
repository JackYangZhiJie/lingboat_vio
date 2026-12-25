#!/usr/bin/env bash
# One-command server bootstrap for downloading weights + open-source datasets.
#
# IMPORTANT: TartanGround stores ~1000 sub-sequences per scene (each ~1.6 GB for
# front RGB + depth). Always keep MAX_SEQ_PER_SCENE small on the first run,
# otherwise a single scene can exceed 1 TB.
#
# Usage:
#   # Quick smoke download (TUM + 2 seq/scene from 2 TartanGround scenes + 2 GrandTour missions + weights):
#   HF_MIRROR=1 PRESET=smoke MAX_SEQ_PER_SCENE=2 MAX_DOWNLOAD_GB=60 bash scripts/dataset/download/download_all_server.sh
#
#   # Medium scale training download in background:
#   nohup env HF_MIRROR=1 PRESET=medium MAX_SEQ_PER_SCENE=8 DATASETS="tartanground grandtour" \
#       bash scripts/dataset/download/download_all_server.sh > logs/download.log 2>&1 &
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

PRESET="${PRESET:-smoke}"
DATASETS="${DATASETS:-tum_rgbd tartanground grandtour}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/data/raw}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$ROOT/weights}"
WORKERS="${WORKERS:-8}"
HF_MIRROR="${HF_MIRROR:-1}"
MAX_SEQ_PER_SCENE="${MAX_SEQ_PER_SCENE:-2}"
MAX_DOWNLOAD_GB="${MAX_DOWNLOAD_GB:-60}"
EXTRACT="${EXTRACT:-0}"
SKIP_WEIGHTS="${SKIP_WEIGHTS:-0}"

mkdir -p "$ROOT/logs" "$OUTPUT_DIR" "$WEIGHTS_DIR"

MIRROR_FLAG=()
if [ "$HF_MIRROR" = "1" ]; then
  MIRROR_FLAG=(--hf-mirror)
fi

EXTRACT_FLAG=()
if [ "$EXTRACT" = "1" ]; then
  EXTRACT_FLAG=(--extract)
fi

echo "============================================================"
echo "LingBot-Mono-VO Server Downloader"
echo "  PRESET            : $PRESET"
echo "  DATASETS          : $DATASETS"
echo "  MAX_SEQ_PER_SCENE : $MAX_SEQ_PER_SCENE"
echo "  MAX_DOWNLOAD_GB   : $MAX_DOWNLOAD_GB"
echo "  OUTPUT_DIR        : $OUTPUT_DIR"
echo "  WEIGHTS_DIR       : $WEIGHTS_DIR"
echo "  HF_MIRROR         : $HF_MIRROR"
echo "============================================================"

if [ "$SKIP_WEIGHTS" != "1" ]; then
  echo "[1/2] Downloading student weights (DINOv2-S + SkySeg); v1 teacher is retired..."
  python3 scripts/train/model/download_weights.py \
    --weights-dir "$WEIGHTS_DIR" \
    --source modelscope \
    "${MIRROR_FLAG[@]}"
else
  echo "[1/2] Skipping weight download (SKIP_WEIGHTS=1)."
fi

echo "[2/2] Downloading datasets..."
# shellcheck disable=SC2086
python3 scripts/dataset/download/download_datasets.py \
  --dataset $DATASETS \
  --preset "$PRESET" \
  --output-dir "$OUTPUT_DIR" \
  --workers "$WORKERS" \
  --max-sequences-per-scene "$MAX_SEQ_PER_SCENE" \
  --max-download-gb "$MAX_DOWNLOAD_GB" \
  "${MIRROR_FLAG[@]}" \
  "${EXTRACT_FLAG[@]}"

echo "Done! Data saved under $OUTPUT_DIR and weights under $WEIGHTS_DIR."
