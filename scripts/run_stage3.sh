#!/usr/bin/env bash
# Stage 3: Focus Fine-tuning

set -euo pipefail

GPUS=${GPUS:-1}
CONFIG=${CONFIG:-configs/stage3.yaml}

if [ "$GPUS" -gt 1 ]; then
    torchrun --nproc_per_node=$GPUS train.py --config "$CONFIG"
else
    python train.py --config "$CONFIG"
fi
