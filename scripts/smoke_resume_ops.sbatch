#!/bin/bash
# Iteration 19 smoke for the tuning-only --resume_ops hook (tuning seed 100; outputs only under results/tuning/smoke_resume_ops).
# Resume the 60% state of tuning s100 (static 2e-3, step 5494) and apply agent ops through apply_ops() right after resume:
# (1) C1 set_wd 0.2 for 100 steps (logged wd must be 0.2; loss must continue from the saved point);
# (2) C4 set_batch batch_mult 2 for 50 steps (tokens/step must double).
# 1 CPU / 12G is enough (MaxRSS ~4.8 GB in iteration 18) and fits the free A100s on h001. A40/L40S + j004-ds excluded.
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --exclude=g003,g004,g005,g006,g007,g008,g009,g010,k001,k002,k003,j004-ds
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "node: $(hostname)"
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_$SLURM_JOB_ID
export CPATH=$PWD/.pyhdr/cpython-3.12.16-linux-x86_64-gnu/include/python3.12:$CPATH
D=results/tuning/smoke_resume_ops
S=results/tuning/state/cd_stable_lr2.0e-3_gpt2_small_s100_f0.6.pt
LIN='{"peak_lr":0.002,"wd":0.1,"clip":1.0,"decay_start":0.6,"decay_shape":"linear","min_lr_ratio":0.0}'
E="--arm_type smoke --seed 100 --out_dir $D --ema_extra_betas 0.99,0.995 --init_state $S --recipe $LIN"
.venv/bin/python src/harness.py --arm smk_c1_wd0.2 $E --test_max_steps 5594 --resume_ops '[{"op":"set_wd","wd":0.2}]' || exit 1
.venv/bin/python src/harness.py --arm smk_c4_batch2 $E --test_max_steps 5544 --resume_ops '[{"op":"set_batch","batch_mult":2}]' || exit 1
.venv/bin/python src/smoke_resume_ops_check.py $D || exit 1
rm -f $D/ckpt/*.pt
