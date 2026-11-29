#!/bin/bash
# Iteration 12: full-budget static LR sweep. 2 extra AdamW-WSD static arms (peak_lr 1.0e-3, 2.0e-3) x seeds 0-5, otherwise
# identical to the existing adamw_wsd_lr1.5e-3 lines in scripts/runs_300M.txt / runs_seeds345.txt (scripts/runs_static_sweep.txt).
# Copy of run_seeds345.sbatch; static arms call no Claude, so the claude-CLI check is dropped. No node pinning.
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:45:00
# A40/L40S excluded: ~2x slower than A100/H200, a 300M-token run would not fit the session time limit.
# j004-ds excluded: failed 'user env retrieval' instantly in iteration 11 (T26).
#SBATCH --exclude=g003,g004,g005,g006,g007,g008,g009,k001,k002,k003,j004-ds
#SBATCH --array=0-11
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
nvidia-smi --query-gpu=name,memory.total --format=csv
export PATH=$HOME/.local/bin:$PATH
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID
export CPATH=$PWD/.pyhdr/cpython-3.12.16-linux-x86_64-gnu/include/python3.12:$CPATH
RUNS_FILE=${RUNS_FILE:-scripts/runs_static_sweep.txt}
echo "RUNS_FILE: $RUNS_FILE node: $(hostname)"
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$RUNS_FILE")
echo "ARGS: $ARGS"
eval .venv/bin/python src/harness.py $ARGS
