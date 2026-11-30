#!/bin/bash
# Iteration 16 gate (c) training smoke (NOT a result, no Claude call): tuning seed 100, agent start recipe (6e-4, decay 90%),
# --controller scripted: step-0 set_lr 2e-3 (via --step0_decision + the real step-0 filter) and at 10% start_decay(0.6, linear, 0);
# first 1200 main steps of the full 300M budget (p unchanged). Outputs only under results/tuning/smoke_step0 (never results/ckpt
# or the manifest); the smoke checkpoint is deleted after inspection. Any GPU type is fine; j004-ds excluded (T26).
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --exclude=j004-ds
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "node: $(hostname)"
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID
export CPATH=$PWD/.pyhdr/cpython-3.12.16-linux-x86_64-gnu/include/python3.12:$CPATH
REC='{"peak_lr":0.0006,"wd":0.1,"clip":1.0,"decay_start":0.9,"decay_shape":"linear","min_lr_ratio":0.1}'
OPS='{"0":[{"op":"set_lr","peak_lr":0.002}],"1":[{"op":"start_decay","at_fraction":0.6,"shape":"linear","min_lr_ratio":0.0}]}'
.venv/bin/python src/harness.py --arm smoke_step0 --arm_type smoke --seed 100 --out_dir results/tuning/smoke_step0 \
  --controller scripted --scripted_ops "$OPS" --cadence 0.1 --extra_decision_fracs 1.0 --step0_decision --lr_ramp_steps 300 \
  --test_max_steps 1200 --recipe "$REC" || exit 1
.venv/bin/python src/smoke_step0_check.py || exit 1
