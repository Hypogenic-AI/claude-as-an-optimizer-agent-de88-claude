#!/bin/bash
# Iteration 16: fully LIVE Claude Opus 5.5 primary arm claude_agent s0-5 with --step0_decision (first decision at step 0: only set_lr = warmup target)
# + --lr_prior_v3 + --lr_ramp_steps 300 (later LR raises ramp). 11 live decisions each (0.0, 0.1..0.9, 1.0), no --replay_decisions (T18/T19).
# Runs: scripts/runs_opus_step0.txt. j004-ds excluded (instant "user env retrieval" failure, T26).
# 2h00: A100 300M runs took up to 74 min when the cluster was busy (T33); the iter-15 smoke ran at ~0.52 s/step on A100 PCIe (~80 min per run).
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# A40/L40S excluded: ~2x slower than A100/H200, a 300M-token run would not fit the session time limit.
#SBATCH --exclude=g003,g004,g005,g006,g007,g008,g009,g010,k001,k002,k003,j004-ds
#SBATCH --array=0-5
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
nvidia-smi --query-gpu=name,memory.total --format=csv
export PATH=$HOME/.local/bin:$PATH
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID
export CPATH=$PWD/.pyhdr/cpython-3.12.16-linux-x86_64-gnu/include/python3.12:$CPATH
command -v claude || { echo "claude CLI not on PATH"; exit 127; }
RUNS_FILE=${RUNS_FILE:-scripts/runs_opus_step0.txt}
echo "RUNS_FILE: $RUNS_FILE node: $(hostname)"
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$RUNS_FILE")
echo "ARGS: $ARGS"
eval .venv/bin/python src/harness.py $ARGS
