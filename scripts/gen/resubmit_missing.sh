#!/bin/bash
# Re-queue every (TASK, STAGE, IDX) whose run has not finished and that is neither pending nor running in any array of jobs.txt
# (items lost when a pack worker ended, failed or timed-out tasks). usage: scripts/gen/resubmit_missing.sh TASK STAGE [time]
TASK=$1; ST=$2; TL=${3:-02:30:00}
N=$(.venv/bin/python src/gen_plan.py count $TASK $ST); miss=()
for i in $(seq 0 $((N-1))); do
  a=$(.venv/bin/python src/gen_plan.py args $TASK $ST $i 2>/dev/null) || continue   # dependency not ready -> skip
  [ "$a" = SKIP ] && continue
  live=0
  for J in $(awk -v t=$TASK -v s=$ST '$2==t && $3==s {print $1}' artifacts/generalization/jobs.txt); do
    squeue -h -j $J -r -o "%i" 2>/dev/null | grep -qx "${J}_$i" && live=1
  done
  grep -q "($TASK $ST $i)" <(grep -F "<-" artifacts/generalization/pack.log 2>/dev/null | tail -4) && live=1  # possibly running in a pack job
  [ $live = 0 ] && miss+=($i)
done
[ ${#miss[@]} = 0 ] && { echo "$TASK $ST: nothing missing"; exit 0; }
IDS=$(IFS=,; echo "${miss[*]}")
J=$(scripts/submit.sh scripts/gen/run.sbatch "gen $TASK $ST resubmit $IDS" --array=$IDS --time=$TL --job-name=g_${TASK:0:6}_$ST --export=ALL,TASK=$TASK,STAGE=$ST)
echo "$J $TASK $ST" >> artifacts/generalization/jobs.txt; echo "$TASK $ST: resubmitted $IDS as $J"
