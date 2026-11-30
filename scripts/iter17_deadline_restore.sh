#!/bin/bash
# Iteration 17 deadline branch (login-node file work only; no compute).
# Fires only if not all 6 step-0 seeds of array 2346163 completed before the deadline:
#  1. scancel unfinished tasks; 2. archive every COMPLETED step-0 seed (ckpt + run JSON + decisions + agent_raw) with md5
#     to results/archive_iter17_partial/; 3. restore the full parent (b60a221) scored state: ckpts from
#     results/archive_iter17_pre/ckpt (md5-verified vs md5_archive.md5 == opus_s012_new + opus_live_after), logs from git HEAD.
# Never mixes parent and step-0 checkpoints.
set -e
J=2346163; A=results/archive_iter17_partial; mkdir -p $A/{ckpt,runs,decisions,agent_raw}
for t in $(squeue -h -j $J -o "%i" | sed 's/.*_//'); do scancel ${J}_$t; echo "$(date -u +%FT%TZ) deadline: scancel ${J}_$t" >> results/archive_iter17_preempted/slurm_settings_log.txt; done
for t in $(sacct -j $J -X -P -n --format=JobID,State | awk -F'|' '$2=="COMPLETED"{sub(/.*_/,"",$1); print $1}'); do
  n=claude_agent_gpt2_small_s$t
  cp -p results/ckpt/$n.pt $A/ckpt/; cp -p results/runs/$n.json $A/runs/
  cp -p results/decisions/$n.jsonl $A/decisions/; cp -p results/agent_raw/$n.jsonl $A/agent_raw/
done
(cd $A && md5sum ckpt/*.pt runs/* decisions/* agent_raw/* > md5_partial.md5)
echo "Completed step-0 live Opus seeds of array $J (iteration 17), archived at $(date -u +%FT%TZ) because not all 6 seeds finished before the deadline. NOT scored." > $A/README.txt
cp -p results/archive_iter17_pre/ckpt/claude_agent_gpt2_small_s*.pt results/ckpt/
(cd results/archive_iter17_pre && md5sum -c md5_archive.md5)
for s in 0 1 2 3 4 5; do n=claude_agent_gpt2_small_s$s
  git show HEAD:results/runs/$n.json > results/runs/$n.json
  git show HEAD:results/decisions/$n.jsonl > results/decisions/$n.jsonl
  git show HEAD:results/agent_raw/$n.jsonl > results/agent_raw/$n.jsonl
done
for s in 0 1 2 3 4 5; do cmp results/ckpt/claude_agent_gpt2_small_s$s.pt results/archive_iter17_pre/ckpt/claude_agent_gpt2_small_s$s.pt; done
echo "parent state restored"
