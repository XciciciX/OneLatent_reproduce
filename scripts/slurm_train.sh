#!/bin/bash
#SBATCH --job-name=onelatent_train
#SBATCH --account=bfdz-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=logs/onelatent_train_%j.out
#SBATCH --error=logs/onelatent_train_%j.err

set -e

module load python/miniforge3_pytorch/2.10.0
source $CONDA_PREFIX/etc/profile.d/conda.sh
conda activate onelatent

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs checkpoints/a100

# Install flash-attn if not already present
python -c "import flash_attn" 2>/dev/null || {
    echo "[setup] Installing flash-attn..."
    pip install flash-attn --no-build-isolation -q
}

echo "========================================"
echo "  Stage 1: CoT Cold Start"
echo "========================================"
srun python train.py --config configs/a100_stage1.yaml

echo "========================================"
echo "  Stage 2: OneLatent Alignment"
echo "========================================"
srun python train.py --config configs/a100_stage2.yaml

echo "========================================"
echo "  Stage 3: Focus Fine-tuning"
echo "========================================"
srun python train.py --config configs/a100_stage3.yaml

echo "========================================"
echo "  Evaluation"
echo "========================================"
srun python -m eval.evaluate \
    --model_dir      checkpoints/a100/stage3_epoch015 \
    --data           data/metamath/gsm8k_test.jsonl \
    --benchmark      gsm8k \
    --device         cuda \
    --batch_size     32 \
    --max_new_tokens 32 \
    --output         results_a100.json

echo "Done. Results -> results_a100.json"
