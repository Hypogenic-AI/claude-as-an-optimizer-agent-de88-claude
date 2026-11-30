#!/bin/bash
# Iteration 16 gate (c), the ONE allowed fix attempt. Try 1 (job 2345713, A100 PCIe) had identical applied LR but train loss
# -0.011/-0.023/-0.040 vs the reference tune_wsd_lr2.0e-3_s100, which ran on an H200. There is no harness defect to fix (LR == static
# at every logged step), so this attempt reruns the same smoke on the reference's GPU type.
# Not pinned: the H200-pinned version (job 2345735) was cancelled while pending (estimated start ~16 h later). Any GPU (A40/L40S allowed for a 1200-step smoke; exclusion widened by scontrol while pending because all A100/H200 were full).
# Also runs (diagnostic only, not part of the pass/fail criterion) a no-controller static-2e-3 control for 1200 steps on the same GPU.
# Outputs only under results/tuning/smoke_step0 (never results/ckpt or the manifest); ckpts deleted after inspection.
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
D=results/tuning/smoke_step0/try2
REC='{"peak_lr":0.0006,"wd":0.1,"clip":1.0,"decay_start":0.9,"decay_shape":"linear","min_lr_ratio":0.1}'
OPS='{"0":[{"op":"set_lr","peak_lr":0.002}],"1":[{"op":"start_decay","at_fraction":0.6,"shape":"linear","min_lr_ratio":0.0}]}'
.venv/bin/python src/harness.py --arm smoke_step0 --arm_type smoke --seed 100 --out_dir $D \
  --controller scripted --scripted_ops "$OPS" --cadence 0.1 --extra_decision_fracs 1.0 --step0_decision --lr_ramp_steps 300 \
  --test_max_steps 1200 --recipe "$REC" || exit 1
STATIC='{"peak_lr":0.002,"wd":0.1,"clip":1.0,"decay_start":0.6,"decay_shape":"linear","min_lr_ratio":0.0}'
.venv/bin/python src/harness.py --arm smoke_static2e3ctl --arm_type smoke --seed 100 --out_dir $D --test_max_steps 1200 --recipe "$STATIC" || exit 1
.venv/bin/python src/smoke_step0_check.py $D || exit 1
