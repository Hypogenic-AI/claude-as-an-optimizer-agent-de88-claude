#!/bin/bash
# Iteration 16 schedule-equivalence gate (CPU only, no training, no Claude call): src/schedule_diff.py
#  (a) attempt-2 (cf3bf83) agent seeds: realised LR/wd/clip/beta2 from their logged ops vs static adamw_wsd_lr2.0e-3
#  (b) scripted step-0 set_lr 2e-3 + 10% start_decay(0.6, linear, 0) through decision_points/step0_filter/apply_ops vs static (tol 1e-9)
# MODE=live reruns the same diff for the iteration-16 live seeds (results/decisions).
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --exclude=j004-ds
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
echo "node: $(hostname)"
export CUDA_VISIBLE_DEVICES=""
MODE=${MODE:-gate_and_attempt2}
O=results/tuning/schedule_gate
if [ "$MODE" = live ]; then
  .venv/bin/python src/schedule_diff.py --mode live --out $O/${LIVE_OUT:-live_iter16_schedule_diff.json} || exit 1
else
  .venv/bin/python src/schedule_diff.py --mode attempt2 --src $O/attempt2_cf3bf83 --out $O/attempt2_schedule_diff.json || exit 1
  .venv/bin/python src/schedule_diff.py --mode gate --out $O/gate_b.json || exit 1
fi
