#!/bin/bash
# Iteration 10 preflight: one-token Claude Opus 5.5 call from a compute node (T19). No training.
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
export PATH=$HOME/.local/bin:$PATH
echo "node: $(hostname)"
command -v claude || { echo "claude CLI not on PATH"; exit 127; }
cd "$(mktemp -d)"
claude -p "Reply with the single word OK." --model claude-opus-5-5 --output-format json
echo "exit: $?"
