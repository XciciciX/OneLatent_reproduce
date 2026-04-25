#!/usr/bin/env bash
# Full OneLatent training pipeline on a single A100.
#
# Prerequisites:
#   conda activate onelatent
#   pip install flash-attn --no-build-isolation   # for flash_attention_2
#
# Usage:
#   bash scripts/run_a100.sh
#
# To skip data prep (already done):
#   SKIP_DATA=1 bash scripts/run_a100.sh

set -euo pipefail

DEVICE="cuda"
LLM_DIM=1536        # Qwen2-1.5B hidden dim
CANVAS=1024
BATCH_IMG=128       # image batch for CLIP extraction

echo "======================================================="
echo "  OneLatent — Single A100 Run"
echo "======================================================="

# ---- 0. Install flash-attn if missing ----
python -c "import flash_attn" 2>/dev/null || {
    echo "[setup] Installing flash-attn …"
    pip install flash-attn --no-build-isolation -q
}

# ---- 1. Data preparation ----
if [ "${SKIP_DATA:-0}" != "1" ]; then
    echo ""
    echo "=== [1/4] Data preparation ==="
    python -m data_prep.prepare_metamath \
        --output_dir     data/metamath \
        --max_train      100000 \
        --canvas_size    $CANVAS \
        --llm_hidden_dim $LLM_DIM \
        --encoder_type   clip_l \
        --batch_size     $BATCH_IMG \
        --device         $DEVICE
else
    echo "[1/4] Skipping data prep (SKIP_DATA=1)"
fi

# ---- 2. Stage 1 ----
echo ""
echo "=== [2/4] Stage 1: CoT Cold Start ==="
python train.py --config configs/a100_stage1.yaml

# ---- 3. Stage 2 ----
echo ""
echo "=== [3/4] Stage 2: OneLatent Alignment ==="
python train.py --config configs/a100_stage2.yaml

# ---- 4. Stage 3 ----
echo ""
echo "=== [4/4] Stage 3: Focus Fine-tuning ==="
python train.py --config configs/a100_stage3.yaml

# ---- 5. Evaluate ----
echo ""
echo "=== Evaluation ==="
python -m eval.evaluate \
    --model_dir      checkpoints/a100/stage3_epoch015 \
    --data           data/metamath/gsm8k_test.jsonl \
    --benchmark      gsm8k \
    --device         $DEVICE \
    --batch_size     32 \
    --max_new_tokens 32 \
    --output         results_a100.json

echo ""
echo "======================================================="
echo "  Done.  Results → results_a100.json"
echo "======================================================="
