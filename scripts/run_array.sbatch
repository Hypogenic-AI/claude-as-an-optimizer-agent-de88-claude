#!/bin/bash
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:50:00
# A40/L40S excluded: ~2x slower than A100/H200, a 300M-token run would not fit the session time limit.
#SBATCH --exclude=g003,g004,g005,g006,g007,g008,g009,k001,k002,k003
#SBATCH --array=0-11
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
nvidia-smi --query-gpu=name,memory.total --format=csv
export PATH=$HOME/.local/bin:$PATH
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID
export CPATH=$PWD/.pyhdr/cpython-3.12.16-linux-x86_64-gnu/include/python3.12:$CPATH
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" scripts/runs_300M.txt)
echo "ARGS: $ARGS"
eval .venv/bin/python src/harness.py $ARGS
