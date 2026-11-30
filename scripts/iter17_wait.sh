#!/bin/bash
# Iteration 17 login-node wait loop (orchestration only): poll array 2346163 every 5 min with
# scripts/iter17_babysit.sh; exit as soon as the per-task state set changes, or at DEADLINE (UTC epoch), or after MAXITER polls.
J=2346163; DEADLINE=${DEADLINE:?}; MAXITER=${MAXITER:-22}
snap() { sacct -j $J -X -P -n --format=JobID,State | sort; }
S0=$(snap)
for i in $(seq 1 $MAXITER); do
  [ $(date +%s) -ge $DEADLINE ] && { echo "DEADLINE reached"; break; }
  sleep 300
  echo "== $(date -u +%FT%TZ)" >> results/archive_iter17_preempted/poll_log.txt
  bash scripts/iter17_babysit.sh >> results/archive_iter17_preempted/poll_log.txt 2>&1
  S=$(snap); [ "$S" != "$S0" ] && { echo "STATE CHANGE"; break; }
done
date -u; sacct -j $J -X -P -n --format=JobID,QOS,State,NodeList,Start,End,Elapsed
