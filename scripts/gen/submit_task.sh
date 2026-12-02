#!/bin/bash
# Submit the full generalization DAG of one task (src/gen_plan.py stages) as Slurm arrays with afterany dependencies.
# usage: scripts/gen/submit_task.sh TASK [extra dependency for the first stages, e.g. afterok:<prep job>]
# Every array id is appended to artifacts/generalization/jobs.txt as "<id> <task> <stage>".
set -e
TASK=$1; DEP0=$2
L=artifacts/generalization/jobs.txt
n() { .venv/bin/python src/gen_plan.py count $TASK $1; }
sub() {  # stage dep
  local st=$1 dep=$2 N; N=$(n $st)
  local d=""; [ -n "$dep" ] && d="--dependency=$dep"
  local J; J=$(scripts/submit.sh scripts/gen/run.sbatch "gen $TASK $st" --array=0-$((N-1)) --job-name=g_${TASK:0:6}_$st \
           --export=ALL,TASK=$TASK,STAGE=$st $d)
  echo "$J $TASK $st" >> $L; echo $J
}
JT=$(sub tune "$DEP0")
JF=$(sub fixed "$DEP0")
JS=$(sub screen afterany:$JT)
JW=$(sub static_wsd afterany:$JT)
JC=$(sub static_cos afterany:$JS)
JA=$(sub tuned afterany:$JS)
JR=$(sub sar afterany:$JA)
echo "$TASK: tune $JT fixed $JF screen $JS static_wsd $JW static_cos $JC tuned $JA sar $JR"
