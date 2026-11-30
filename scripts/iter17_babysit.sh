#!/bin/bash
# Iteration 17 login-node orchestration only (no compute): one poll of array 2346163.
# - archives partial logs of any task that was PREEMPTED and requeued (once per preemption, keyed by sacct end time)
# - keeps o001 excluded for pending general-QOS tasks (o001 belongs to the Monsoon partition whose QOS preempts general)
# - gives the single protected-QOS slot (MaxJobsPerUser=1, MaxWall 2h, not preemptible by monsoon) to the next pending task
J=2346163
EX="g003,g004,g005,g006,g007,g008,g009,g010,k001,k002,k003,j004-ds,o001"
LOG=results/archive_iter17_preempted/slurm_settings_log.txt
mkdir -p results/archive_iter17_preempted
sacct -j $J -X -D -P -n --format=JobID,State,NodeList,Elapsed,End | grep PREEMPTED | while IFS='|' read id st node el end; do
  t=${id#*_}; P=results/archive_iter17_preempted/s${t}_preempt_${end//:/}
  [ -d "$P" ] && continue
  mkdir -p "$P"; cp results/decisions/claude_agent_gpt2_small_s$t.jsonl "$P/decisions_partial.jsonl" 2>/dev/null
  cp results/agent_raw/claude_agent_gpt2_small_s$t.jsonl "$P/agent_raw_partial.jsonl" 2>/dev/null
  cp dsi-slurm-artifacts/$J/slurm_${J}_$t.out dsi-slurm-artifacts/$J/slurm_${J}_$t.err "$P/" 2>/dev/null
  echo "Task $id (s$t) PREEMPTED on $node at $end after $el; Slurm auto-requeued. Partial logs only; not used for any result." > "$P/README.txt"
  echo "$(date -u +%FT%TZ) archived preempted partial $id -> $P" >> $LOG
done
for t in $(squeue -h -j $J -t PD -o "%i %q" | awk '$2=="general"{sub(/.*_/,"",$1); print $1}'); do
  scontrol show job ${J}_$t | grep -q "ExcNodeList=.*o001" || { scontrol update jobid=${J}_$t ExcNodeList=$EX && echo "$(date -u +%FT%TZ) task $t: excluded o001" >> $LOG; }
done
if [ -z "$(squeue -h -u $USER -q protected)" ]; then
  t=$(squeue -h -j $J -t PD -o "%i" | sed 's/.*_//' | grep -E '^[0-9]+$' | sort -n | head -1)
  # protected QOS is not in monsoon/interactive Preempt lists (sacctmgr), so o001 is safe for it: drop o001 from its exclude list
  [ -n "$t" ] && scontrol update jobid=${J}_$t qos=protected ExcNodeList=${EX%,o001} 2>>$LOG && echo "$(date -u +%FT%TZ) task $t: qos=protected, o001 allowed" >> $LOG
fi
squeue -j $J -h -o "%i %T %q %N %M"
