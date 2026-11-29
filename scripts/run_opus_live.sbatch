#!/bin/bash
# Iteration 10 (T18/T19): fully LIVE Claude Opus 5.5 primary arm. claude_agent seeds 0-5 (11 live decisions each, no
# --replay_decisions) + claude_c05 s0, all with --model claude-opus-5-5 (scripts/runs_opus_live.txt). Frozen/static/rule/random
# do not call Claude and are reused unchanged. Copy of run_agent_rerun.sbatch; no node pinning; time raised to 1h45 because the
# GPU idles while each (slower) Opus decision runs.
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:45:00
# A40/L40S excluded: ~2x slower than A100/H200, a 300M-token run would not fit the session time limit.
#SBATCH --exclude=g003,g004,g005,g006,g007,g008,g009,k001,k002,k003
#SBATCH --array=0-6
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
nvidia-smi --query-gpu=name,memory.total --format=csv
export PATH=$HOME/.local/bin:$PATH
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID
export CPATH=$PWD/.pyhdr/cpython-3.12.16-linux-x86_64-gnu/include/python3.12:$CPATH
command -v claude || { echo "claude CLI not on PATH"; exit 127; }
RUNS_FILE=${RUNS_FILE:-scripts/runs_opus_live.txt}
echo "RUNS_FILE: $RUNS_FILE node: $(hostname)"
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$RUNS_FILE")
echo "ARGS: $ARGS"
eval .venv/bin/python src/harness.py $ARGS
