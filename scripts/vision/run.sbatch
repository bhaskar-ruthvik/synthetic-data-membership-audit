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
# sbatch --chdir=<repo> [--time=HH:MM:SS] <repo>/scripts/vision/run.sbatch \
#     configs/<group>/<name>.yaml [students]
# Generation-side methods: add --export=ALL,DLEAK_MODULE=dleak.generation.methods
set -euo pipefail
export DLEAK_ROOT="${DLEAK_ROOT:-/scratch/user/$USER/dleak}"
export HF_HOME="${HF_HOME:-/scratch/user/$USER/hf_cache}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# Compute nodes have no uv; the environment is synced on the login node with uv sync.
.venv/bin/python -m "${DLEAK_MODULE:-dleak.run}" "$@"
