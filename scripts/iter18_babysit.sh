#!/bin/bash
# Iteration 18 login-node orchestration only (no compute): one poll. Gives the single protected-QOS slot (MaxJobsPU=1, MaxWall 2h,
# priority +100, not preempted by monsoon) to the next eligible pending task (stable phase first, then branches whose dependency is
# satisfied). Logs every change to results/tuning/slurm_settings_log.txt. Usage: scripts/iter18_babysit.sh JOB [JOB...]
LOG=results/tuning/slurm_settings_log.txt
if [ -z "$(squeue -h -u $USER -q protected)" ]; then
  for J in "$@"; do
    t=$(squeue -h -j $J -t PD -o "%i %r" | grep -v Dependency | awk '{print $1}' | grep -E '_[0-9]+$' | sort -t_ -k2 -n | head -1)
    if [ -n "$t" ]; then
      scontrol update jobid=$t qos=protected 2>>$LOG && echo "$(date -u +%FT%TZ) $t: qos=protected" >> $LOG
      break
    fi
  done
fi
squeue -h -u $USER -o "%i %T %q %N %M %r"
