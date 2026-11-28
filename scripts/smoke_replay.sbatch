#!/bin/bash
# Iteration 8 smoke test (code path only, NOT a result): 400-step budget, cadence 0.1 + extra 0.03,1.0 -> 11 decisions;
# decisions 0-9 replay the iteration-6 seed-0 log (--replay_decisions), decision 10 is a live end-of-budget claude -p call
# (--final_at_end / --ema_extra_betas). Throwaway arm name smoke8; its outputs are deleted after inspection.
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --exclude=g003,g004,g005,g006,g007,g008,g009,k001,k002,k003
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
nvidia-smi --query-gpu=name,memory.total --format=csv
export PATH=$HOME/.local/bin:$PATH
export NO_COMPILE=1
command -v claude || { echo "claude CLI not on PATH"; exit 127; }
.venv/bin/python src/harness.py --arm smoke8 --arm_type agent --seed 0 --controller claude --cadence 0.1 --budget_steps 400 \
  --extra_decision_fracs 0.03,1.0 --final_review --final_at_end --ema_extra_betas 0.99,0.995 --lr_prior --probe_min_frac 0.08 --uw_fix \
  --replay_decisions results/archive_iter6_agent \
  --recipe '{"peak_lr":0.0006,"wd":0.1,"clip":1.0,"decay_start":0.9,"decay_shape":"linear","min_lr_ratio":0.1}'
