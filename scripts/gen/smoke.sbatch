#!/bin/bash
# Generalization smoke: pretrained-GPT-2 init on code, Llama on FineWeb, save-and-continue state, resume_ops branch, scheduled ops,
# and ONE live Claude step-0 decision on the code task (transfer variant). Outputs under results/generalization/_smoke (deleted after).
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --exclude=j004-ds
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
nvidia-smi --query-gpu=name,memory.total --format=csv
export PATH=$HOME/.local/bin:$PATH
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${SLURM_JOB_ID}
export CPATH=$PWD/.pyhdr/cpython-3.12.16-linux-x86_64-gnu/include/python3.12:$CPATH
P=.venv/bin/python; O=results/generalization/_smoke
R='{"peak_lr":0.0006,"wd":0.1,"clip":1.0,"decay_start":0.9,"decay_shape":"linear","min_lr_ratio":0.1}'
W='{"peak_lr":0.0003,"wd":0.1,"clip":1.0,"decay_start":0.6,"decay_shape":"linear","min_lr_ratio":0.0}'
set -x
$P src/gen_smoke_check.py init_loss
$P src/harness.py --arm sm_state --arm_type static --task gpt2_code_cpt --seed 100 --recipe "$W" --out_dir $O --budget_steps 100 --save_state_at_frac 0.6 --save_state_continue --ema_extra_betas 0.99,0.995
$P src/harness.py --arm sm_branch --arm_type static --task gpt2_code_cpt --seed 100 --recipe "$W" --out_dir $O --budget_steps 100 --init_state $O/state/sm_state_gpt2_small_v50257_s100_f0.6.pt --resume_ops '[{"op":"set_beta2","beta2":0.99}]' --ema_extra_betas 0.99,0.995
$P src/harness.py --arm sm_sched --arm_type static --task gpt2_code_cpt --seed 100 --recipe "$W" --out_dir $O --budget_steps 100 --scheduled_ops '{"0.6":[{"op":"set_beta2","beta2":0.99},{"op":"set_batch","batch_mult":2}],"1":[{"op":"set_final_weights","mode":"ema","beta":0.99}]}' --ema_extra_betas 0.99,0.995
$P src/harness.py --arm sm_llama --arm_type static --task llama_fineweb --seed 100 --recipe "$W" --out_dir $O --test_max_steps 60
$P src/harness.py --arm sm_agent --arm_type agent --task gpt2_code_cpt --seed 0 --out_dir $O --controller claude --cadence 0.1 --extra_decision_fracs 1.0 --step0_decision --final_review --final_at_end --ema_extra_betas 0.99,0.995 --lr_prior --lr_ramp_steps 300 --probe_min_frac 0.08 --uw_fix --model claude-opus-5-5 --lr_prior_v3 results/tuning/prior_table.json --cooldown_opt_prior results/tuning/prior_table_v5.json --recipe "$R" --test_max_steps 40
$P src/gen_smoke_check.py check
