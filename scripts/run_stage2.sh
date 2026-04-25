#!/usr/bin/env bash
# Stage 2: OneLatent Alignment
# Requires: data/gsm8k_aug/targets/ (run prepare_gsm8k.py first)

set -euo pipefail

GPUS=${GPUS:-1}
CONFIG=${CONFIG:-configs/stage2.yaml}

if [ "$GPUS" -gt 1 ]; then
    torchrun --nproc_per_node=$GPUS train.py --config "$CONFIG"
else
    python train.py --config "$CONFIG"
fi
