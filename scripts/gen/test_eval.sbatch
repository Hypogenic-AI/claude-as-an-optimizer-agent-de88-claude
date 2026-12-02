#!/bin/bash
# Generalization study: held-out test loss of every evaluation-seed checkpoint of the given TASKS (src/gen_test_eval.py; cached).
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --exclude=j004-ds,q001,r001
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "TASKS=$TASKS node=$(hostname)"
.venv/bin/python src/gen_test_eval.py $TASKS
