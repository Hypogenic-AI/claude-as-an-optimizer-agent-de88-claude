#!/bin/bash
# Iteration 18 smoke for the tuning-only --save_state_at_frac / --init_state hooks (tuning seed 100, a few hundred steps).
# Same recipe in every run: static peak 2e-3, wd 0.1, clip 1, warmup 200, decay_start 0.03 (step 275, so a shape change shows within
# 400 steps), EMAs 0.98/0.99/0.995. (1) control: uninterrupted to step 400; (2) stable: save at F=0.025 (step 229) and stop;
# (3) resume linear to step 400 (must continue the control: same data index, same LR, ~same loss); (4) resume sqrt to step 400
# (LR must follow 1-sqrt(q) from step 275). Outputs only under results/tuning/smoke_state (never results/ckpt or the manifest).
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
D=results/tuning/smoke_state
LIN='{"peak_lr":0.002,"wd":0.1,"clip":1.0,"decay_start":0.03,"decay_shape":"linear","min_lr_ratio":0.0}'
SQ='{"peak_lr":0.002,"wd":0.1,"clip":1.0,"decay_start":0.03,"decay_shape":"sqrt","min_lr_ratio":0.0}'
E="--arm_type smoke --seed 100 --out_dir $D --ema_extra_betas 0.99,0.995"
.venv/bin/python src/harness.py --arm smk_control $E --test_max_steps 400 --recipe "$LIN" || exit 1
.venv/bin/python src/harness.py --arm smk_stable $E --save_state_at_frac 0.025 --recipe "$LIN" || exit 1
.venv/bin/python src/harness.py --arm smk_resume_linear $E --init_state $D/state/smk_stable_gpt2_small_s100_f0.025.pt --test_max_steps 400 --recipe "$LIN" || exit 1
.venv/bin/python src/harness.py --arm smk_resume_sqrt $E --init_state $D/state/smk_stable_gpt2_small_s100_f0.025.pt --test_max_steps 400 --recipe "$SQ" || exit 1
.venv/bin/python src/smoke_state_check.py $D || exit 1
rm -f $D/ckpt/*.pt $D/state/*.pt
