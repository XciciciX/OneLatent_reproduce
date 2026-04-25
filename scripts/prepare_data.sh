#!/usr/bin/env bash
# Full data preparation pipeline for GSM8K-Aug.
#
# Step 1: Download + preprocess GSM8K, render CoT images.
# Step 2: Extract visual hidden-state targets (.pt files).
#
# Usage:
#   bash scripts/prepare_data.sh
#   LLM_DIM=4096 bash scripts/prepare_data.sh   # for larger models

set -euo pipefail

OUTPUT_DIR=${OUTPUT_DIR:-"data/gsm8k_aug"}
LLM_DIM=${LLM_DIM:-2048}            # hidden dim of your LLM
ENCODER=${ENCODER:-"clip_l"}         # "clip_l" or "dual"
BATCH=${BATCH:-64}
DEVICE=${DEVICE:-"cuda"}
CANVAS=${CANVAS:-1024}

echo "=== Step 1: Download + render ==="
python -m data_prep.prepare_gsm8k \
    --output_dir "$OUTPUT_DIR" \
    --canvas_size "$CANVAS" \
    --render_only \
    --device "$DEVICE"

echo ""
echo "=== Step 2: Extract vision targets ==="
python -m data_prep.extract_targets \
    --image_dir   "$OUTPUT_DIR/images" \
    --output_dir  "$OUTPUT_DIR/targets" \
    --llm_hidden_dim "$LLM_DIM" \
    --encoder_type "$ENCODER" \
    --batch_size  "$BATCH" \
    --device      "$DEVICE" \
    --build_index \
    --index_path  "$OUTPUT_DIR/index.jsonl"

echo ""
echo "Data preparation complete → $OUTPUT_DIR"
