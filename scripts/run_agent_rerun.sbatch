#!/bin/bash
# Rerun of the 3 primary claude_agent seeds: 3% early decision + LR prior block + 97% finalization (--final_review); branch_probe disabled below 8% progress (--probe_min_frac 0.08, see scripts/runs_agent_rerun.txt).
# Iteration 6: adds --uw_fix (update/weight ratios measured vs the previous decision instead of the just-taken snapshot, which was always 0).
# Time limit raised to 70 min: A100 agent runs took ~42 min before; the extra decision/probes add a few minutes.
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:10:00
# A40/L40S excluded: ~2x slower than A100/H200, a 300M-token run would not fit the session time limit.
#SBATCH --exclude=g003,g004,g005,g006,g007,g008,g009,k001,k002,k003
#SBATCH --array=0-2
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
nvidia-smi --query-gpu=name,memory.total --format=csv
export PATH=$HOME/.local/bin:$PATH
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID
export CPATH=$PWD/.pyhdr/cpython-3.12.16-linux-x86_64-gnu/include/python3.12:$CPATH
command -v claude || { echo "claude CLI not on PATH"; exit 127; }
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" scripts/runs_agent_rerun.txt)
echo "ARGS: $ARGS"
eval .venv/bin/python src/harness.py $ARGS
