#!/bin/bash
# Protected-QOS worker (MaxJobsPU=1 but no GPU cap): one job with NGPU GPUs, each GPU runs one generalization run at a time (one GPU
# per run). Each GPU loop takes the most critical PENDING array task from artifacts/generalization/jobs.txt, scancels that queued
# copy (so it cannot run twice) and runs the identical command (src/gen_plan.py args TASK STAGE IDX -> harness). It stops taking
# work when less than the per-task time estimate remains. Lost items (job killed) are re-queued later by scripts/gen/resubmit_missing.sh.
#SBATCH --partition=general
#SBATCH --qos=protected
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --exclude=j004-ds,q001,r001,g003,g004,g005,g006,g007,g008,g009
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
nvidia-smi --query-gpu=index,name,memory.total --format=csv
export PATH=$HOME/.local/bin:$PATH
export CPATH=$PWD/.pyhdr/cpython-3.12.16-linux-x86_64-gnu/include/python3.12:$CPATH
L=artifacts/generalization/jobs.txt; D=dsi-slurm-artifacts/$SLURM_JOB_ID; LOCK=artifacts/generalization/pack.lock
ORDER="tune screen tuned sar sar_transfer static_wsd static_cos tune_ext static_ext fixed notable"
T0=$(date +%s); LIMIT=$((115*60))
pick() {  # prints "ARRAYTASK TASK STAGE IDX" of the next pending task whose run fits the remaining time, after scancel-ing it
  local left=$(( LIMIT - ($(date +%s) - T0) ))
  local PAIRS="gpt2_code_cpt:* llama_fineweb:tune gpt2_edu:tune llama_fineweb:screen gpt2_edu:screen llama_fineweb:tune_ext llama_fineweb:tuned gpt2_edu:tuned llama_fineweb:sar gpt2_edu:sar llama_fineweb:static_wsd gpt2_edu:static_wsd llama_fineweb:static_cos gpt2_edu:static_cos llama_fineweb:fixed gpt2_edu:fixed gpt2_fineweb:*"
  for pr in $PAIRS; do
    local task=${pr%%:*} sts=${pr#*:}
    [ "$sts" = "*" ] && sts=$ORDER
    local need=$([ $task = gpt2_code_cpt ] && echo 1500 || echo 4200)   # s needed on A100/H200 incl. decisions
    [ $left -lt $need ] && continue
    for st in $sts; do
      for J in $(awk -v t=$task -v s=$st '$2==t && $3==s {print $1}' $L); do
        local T=$(squeue -h -j $J -t PD -r -q general -o "%i %r" 2>/dev/null | awk '$2!="Dependency" && $2!="JobHeldUser" && $2!="DependencyNeverSatisfied" {print $1}' | head -1)
        # claim only items whose inputs exist (afterany is satisfied early once the pack has scancelled an upstream array's tasks)
        if [ -n "$T" ] && .venv/bin/python src/gen_plan.py args $task $st ${T#*_} >/dev/null 2>&1 && scancel $T 2>/dev/null; then echo "$T $task $st ${T#*_}"; return 0; fi
      done
    done
  done
  return 1
}
loop() {
  local g=$1
  while true; do
    local it; it=$(flock $LOCK bash -c "$(declare -f pick); L=$L; ORDER='$ORDER'; T0=$T0; LIMIT=$LIMIT; pick") || break
    read T task st idx <<< "$it"
    echo "$(date -u +%FT%TZ) gpu$g <- $T ($task $st $idx)" | tee -a artifacts/generalization/pack.log
    ( export CUDA_VISIBLE_DEVICES=$g TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_${SLURM_JOB_ID}_$g
      ARGS=$(.venv/bin/python src/gen_plan.py args $task $st $idx) || { echo "plan failed $ARGS"; exit 3; }
      echo "ARGS: $ARGS"; [ "$ARGS" = SKIP ] && exit 0
      eval .venv/bin/python src/harness.py $ARGS ) > $D/item_${T}.out 2> $D/item_${T}.err
    echo "$(date -u +%FT%TZ) gpu$g done $T rc=$?" | tee -a artifacts/generalization/pack.log
  done
}
NG=$(nvidia-smi -L | wc -l)
for g in $(seq 0 $((NG-1))); do loop $g & sleep 20; done
wait
