#!/bin/bash
#SBATCH --job-name=dleak
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=14
#SBATCH --mem-per-gpu=200G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
# sbatch [--time=HH:MM:SS] scripts/vision/run.sbatch configs/<name>.yaml   (from the repo root)
set -euo pipefail
export DLEAK_ROOT="${DLEAK_ROOT:-/scratch/user/$USER/dleak}"
export HF_HOME="${HF_HOME:-/scratch/user/$USER/hf_cache}"
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run --frozen python -m dleak.run "$1"
