#!/bin/bash
# Generalization study: download + tokenize FineWeb-Edu / codeparrot Python code and fetch GPT-2 base weights (CPU only).
#SBATCH --partition=general
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
echo "node: $(hostname) what: ${WHAT}"
export HF_HUB_DISABLE_PROGRESS_BARS=1
.venv/bin/python src/gen_prep_data.py ${WHAT}
ls -la datasets/fineweb_edu_gpt2 datasets/codeparrot_gpt2 datasets/models/gpt2_hf 2>/dev/null
