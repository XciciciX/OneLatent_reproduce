#!/bin/bash
#SBATCH --job-name=onelatent_data
#SBATCH --account=bfdz-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/onelatent_data_%j.out
#SBATCH --error=logs/onelatent_data_%j.err

set -e

module load python/miniforge3_pytorch/2.10.0
source $CONDA_PREFIX/etc/profile.d/conda.sh
conda activate onelatent

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs data/metamath

# Download MetaMathQA, render CoT images, extract CLIP-L targets
# --llm_hidden_dim 1536 matches Qwen2-1.5B
srun python -m data_prep.prepare_metamath \
    --output_dir     data/metamath \
    --max_train      100000 \
    --canvas_size    1024 \
    --llm_hidden_dim 1536 \
    --encoder_type   clip_l \
    --batch_size     128 \
    --device         cuda
