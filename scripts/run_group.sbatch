#!/bin/bash
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
# Runs the commands in scripts/jobs/$GROUP/<task>.txt concurrently on one GPU (one command per line).
nvidia-smi --query-gpu=name,memory.total --format=csv
export PATH=$HOME/.local/bin:$PATH
F=scripts/jobs/$GROUP/$SLURM_ARRAY_TASK_ID.txt
while read -r line; do
  [ -z "$line" ] && continue
  echo "LAUNCH $line"
  bash -c ".venv/bin/python src/harness.py $line" &
  sleep 2
done < "$F"
wait
