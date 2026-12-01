#!/bin/bash
# Iteration 18 tuning arrays (tuning seeds 100-103 only; outputs only under results/tuning, never results/ckpt or the manifest).
# RUNS_FILE=scripts/runs_cd_stable.txt (4 tasks): static peak 2e-3 to 60% of the budget, full state saved (--save_state_at_frac 0.6).
# RUNS_FILE=scripts/runs_cd_branches.txt (12 tasks): linear / sqrt / cosine cooldowns 0.6 -> 0 resumed from the identical 60% state.
# 2h limit (T41: ~0.52 s/step on A100 PCIe). A40/L40S excluded (~2x slower); j004-ds excluded (instant env failure, T26).
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --exclude=g003,g004,g005,g006,g007,g008,g009,g010,k001,k002,k003,j004-ds
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
nvidia-smi --query-gpu=name,memory.total --format=csv
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
export CPATH=$PWD/.pyhdr/cpython-3.12.16-linux-x86_64-gnu/include/python3.12:$CPATH
echo "RUNS_FILE: $RUNS_FILE node: $(hostname)"
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$RUNS_FILE")
echo "ARGS: $ARGS"
eval .venv/bin/python src/harness.py $ARGS
