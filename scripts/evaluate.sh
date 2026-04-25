#!/usr/bin/env bash
# Evaluate a trained OneLatent checkpoint on all five benchmarks.
#
# Usage:
#   MODEL_DIR=checkpoints/stage3_epoch015 bash scripts/evaluate.sh

set -euo pipefail

MODEL_DIR=${MODEL_DIR:-"checkpoints/stage3_epoch015"}
DEVICE=${DEVICE:-"cuda"}
BATCH=${BATCH:-8}
MAX_TOKENS=${MAX_TOKENS:-64}
OUTPUT=${OUTPUT:-"results.json"}

python -m eval.evaluate \
    --model_dir      "$MODEL_DIR" \
    --data           "gsm8k:data/gsm8k_aug/test.jsonl,prontoqa:data/prontoqa/test.jsonl,prosqa:data/prosqa/test.jsonl" \
    --device         "$DEVICE" \
    --batch_size     "$BATCH" \
    --max_new_tokens "$MAX_TOKENS" \
    --output         "$OUTPUT"

echo "Results saved → $OUTPUT"
