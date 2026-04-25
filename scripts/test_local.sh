#!/usr/bin/env bash
# End-to-end local smoke test using a tiny GPT-2 model and toy data.
#
# What it does:
#   1. Generate 200 synthetic arithmetic samples
#   2. Render CoT images (256x256, fast)
#   3. Extract CLIP-L vision targets
#   4. Stage 1: 2 epochs of CoT cold start
#   5. Stage 2: 2 epochs of latent alignment
#   6. Stage 3: 2 epochs of focus fine-tuning
#   7. Evaluate on toy test set (Acc + OTC)
#   8. Run unit tests
#
# Requires: pip install -r requirements.txt
# Runtime: ~5-10 min on CPU (no GPU needed)

set -euo pipefail

DEVICE=${DEVICE:-"cpu"}   # change to "cuda" if available
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "======================================================"
echo "  OneLatent Local Smoke Test"
echo "  Device: $DEVICE"
echo "======================================================"

# ---- 1. Unit tests first (fast, no model needed) ----
echo ""
echo "=== [0/7] Running unit tests ==="
python -m pytest tests/test_components.py -v --tb=short -x
echo "Unit tests passed."

# ---- 2. Generate toy dataset ----
echo ""
echo "=== [1/7] Generating toy dataset ==="
python -m data_prep.make_toy_data \
    --output_dir data/toy \
    --n_train 200 \
    --n_val   20  \
    --n_test  50

# ---- 3. Render CoT images (tiny canvas for speed) ----
echo ""
echo "=== [2/7] Rendering CoT images ==="
python -c "
import json, sys
from pathlib import Path
from data_prep.render_cot import render_dataset

for split in ('train', 'val'):
    records = [json.loads(l) for l in open(f'data/toy/{split}.jsonl')]
    render_dataset(records, 'data/toy/images', canvas_size=256, padding=8, overwrite=True)
print('Rendered', len(list(Path('data/toy/images').glob('*.png'))), 'images')
"

# ---- 4. Extract vision targets ----
# We use the projector with the LLM hidden dim matching GPT-2 (64 in test, 768 in gpt2)
# For the real test we use gpt2 which has hidden_dim=768
echo ""
echo "=== [3/7] Extracting vision targets (CLIP-L -> dim 768) ==="
python -m data_prep.extract_targets \
    --image_dir      data/toy/images \
    --output_dir     data/toy/targets \
    --llm_hidden_dim 768 \
    --encoder_type   clip_l \
    --batch_size     16 \
    --device         "$DEVICE" \
    --overwrite \
    --build_index \
    --index_path     data/toy/index.jsonl

# ---- 5. Stage 1 ----
echo ""
echo "=== [4/7] Stage 1: CoT Cold Start ==="
python train.py --config configs/test_stage1.yaml

# ---- 6. Stage 2 ----
echo ""
echo "=== [5/7] Stage 2: OneLatent Alignment ==="
python train.py --config configs/test_stage2.yaml

# ---- 7. Stage 3 ----
echo ""
echo "=== [6/7] Stage 3: Focus Fine-tuning ==="
python train.py --config configs/test_stage3.yaml

# ---- 8. Evaluate ----
echo ""
echo "=== [7/7] Evaluation ==="
python -m eval.evaluate \
    --model_dir      checkpoints/test/stage3_epoch002 \
    --data           data/toy/test.jsonl \
    --benchmark      gsm8k \
    --device         "$DEVICE" \
    --batch_size     8 \
    --max_new_tokens 16 \
    --output         results_toy.json

echo ""
echo "======================================================"
echo "  Smoke test complete!  Results: results_toy.json"
echo "======================================================"
