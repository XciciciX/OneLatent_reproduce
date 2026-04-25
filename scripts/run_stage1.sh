#!/usr/bin/env bash
# Stage 1: CoT Cold Start
# Single GPU:   bash scripts/run_stage1.sh
# Multi GPU:    GPUS=8 bash scripts/run_stage1.sh

set -euo pipefail

GPUS=${GPUS:-1}
CONFIG=${CONFIG:-configs/stage1.yaml}

if [ "$GPUS" -gt 1 ]; then
    torchrun --nproc_per_node=$GPUS train.py --config "$CONFIG"
else
    python train.py --config "$CONFIG"
fi
