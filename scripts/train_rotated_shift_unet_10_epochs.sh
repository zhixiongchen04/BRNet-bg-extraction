#!/usr/bin/env bash
set -euo pipefail

TRAIN_DATA="${TRAIN_DATA:-results/stack_fov_overlap/22_4/4_6.tif}"
RESULTS_DIR="${RESULTS_DIR:-results/rotated_shift_unet_10ep}"
EXP_NAME="${EXP_NAME:-offset1_3x3}"
BLIND_REGION_OFFSET="${BLIND_REGION_OFFSET:-1}"
DEVICE_CPU_FLAG="${DEVICE_CPU_FLAG:-}"
N_CPU="${N_CPU:-0}"

python -m src.train_rotated_shift_unet \
  --noisy-data "$TRAIN_DATA" \
  --results-dir "$RESULTS_DIR" \
  --exp-name "$EXP_NAME" \
  --n-epochs 10 \
  --patch-size 1 128 128 \
  --patch-interval 1 64 64 \
  --batch-size 16 \
  --unet-channels 96 128 192 256 \
  --blind-region-offset "$BLIND_REGION_OFFSET" \
  --lr 5e-4 \
  --checkpoint-interval 1 \
  --checkpoint-interval-batch -1 \
  --n-cpu "$N_CPU" \
  $DEVICE_CPU_FLAG
