#!/bin/bash
# Generalization study runner: one array task = one training run of (TASK, STAGE, index) resolved at start by src/gen_plan.py
# (stages that depend on tuning results read them here; a missing dependency fails the task loudly). One GPU per run.
# Time limit 5h so A40 nodes (~2x slower than A100) can be used; j004-ds excluded (instant 'user env retrieval' failure, T26).
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --exclude=j004-ds,q001,r001
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
nvidia-smi --query-gpu=name,memory.total --format=csv
export PATH=$HOME/.local/bin:$PATH
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
export CPATH=$PWD/.pyhdr/cpython-3.12.16-linux-x86_64-gnu/include/python3.12:$CPATH
IDX=${SLURM_ARRAY_TASK_ID:-0}
echo "TASK=$TASK STAGE=$STAGE IDX=$IDX node=$(hostname) restart=${SLURM_RESTART_COUNT:-0}"
ARGS=$(.venv/bin/python src/gen_plan.py args "$TASK" "$STAGE" "$IDX") || { echo "plan failed: $ARGS"; exit 3; }
echo "ARGS: $ARGS"
[ "$ARGS" = "SKIP" ] && { echo "already finished"; exit 0; }
case "$ARGS" in *"--controller claude"*) command -v claude || { echo "claude CLI not on PATH"; exit 127; };; esac
eval .venv/bin/python src/harness.py $ARGS ${EXTRA_ARGS}
rc=$?
rm -rf /tmp/inductor_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
exit $rc
