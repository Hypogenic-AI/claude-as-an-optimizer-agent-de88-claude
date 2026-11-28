#!/bin/bash
# Iteration 7b smoke test (code path only, NOT a result): 400-step budget, cadence 0.5 -> decisions at 3%, 50%, 100%;
# exercises --final_at_end / --ema_extra_betas end-to-end (evidence, ops filtering, beta, final_candidates). Outputs use the
# throwaway arm name smoke7b and are deleted after inspection.
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
nvidia-smi --query-gpu=name,memory.total --format=csv
export PATH=$HOME/.local/bin:$PATH
export NO_COMPILE=1
command -v claude || { echo "claude CLI not on PATH"; exit 127; }
.venv/bin/python src/harness.py --arm smoke7b --arm_type agent --seed 0 --controller claude --cadence 0.5 --budget_steps 400 \
  --extra_decision_fracs 0.03,1.0 --final_review --final_at_end --ema_extra_betas 0.99,0.995 --lr_prior --probe_min_frac 0.08 --uw_fix \
  --recipe '{"peak_lr":0.0006,"wd":0.1,"clip":1.0,"decay_start":0.9,"decay_shape":"linear","min_lr_ratio":0.1}'
