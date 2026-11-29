#!/bin/bash
# Iteration 9 (seeds 3-5): copy of run_agent_rerun.sbatch with --array=0-8; submit with RUNS_FILE=scripts/runs_seeds345.txt. No node pinning.
# Rerun of the 3 primary claude_agent seeds: 3% early decision + LR prior block + 97% finalization (--final_review); branch_probe disabled below 8% progress (--probe_min_frac 0.08, see scripts/runs_agent_rerun.txt).
# Iteration 6: adds --uw_fix (update/weight ratios measured vs the previous decision instead of the just-taken snapshot, which was always 0).
# Iteration 7b: the finalization decision moves to the true end of budget (--extra_decision_fracs 0.03,1.0 --final_at_end) and
# selects among EMA betas 0.98/0.99/0.995 (--ema_extra_betas 0.99,0.995) and snapshot averages; forward-only, no training tokens.
# Iteration 8: RUNS_FILE=scripts/runs_agent_replay.txt replays the logged iteration-6 decisions 0-9 (--replay_decisions) and makes
# only the end-of-budget finalization live. Submitted per seed with --nodelist pinned to the iteration-6 node (s0 j005-ds A100 80GB
# PCIe, s1/s2 o001 H200) to reduce numerical drift; default RUNS_FILE keeps the iteration-6 behaviour.
# Time limit raised to 70 min: A100 agent runs took ~42 min before; the extra decision/probes add a few minutes.
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:10:00
# A40/L40S excluded: ~2x slower than A100/H200, a 300M-token run would not fit the session time limit.
#SBATCH --exclude=g003,g004,g005,g006,g007,g008,g009,k001,k002,k003
#SBATCH --array=0-8
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
nvidia-smi --query-gpu=name,memory.total --format=csv
export PATH=$HOME/.local/bin:$PATH
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID
export CPATH=$PWD/.pyhdr/cpython-3.12.16-linux-x86_64-gnu/include/python3.12:$CPATH
command -v claude || { echo "claude CLI not on PATH"; exit 127; }
RUNS_FILE=${RUNS_FILE:-scripts/runs_agent_rerun.txt}
echo "RUNS_FILE: $RUNS_FILE node: $(hostname)"
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$RUNS_FILE")
echo "ARGS: $ARGS"
eval .venv/bin/python src/harness.py $ARGS
