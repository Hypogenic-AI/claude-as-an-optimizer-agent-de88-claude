#!/bin/bash
# Iteration 19 login-node orchestration only (no compute): every 2 min, hand the single protected-QOS slot (MaxJobsPU=1) to the next
# pending task of the given jobs (scripts/iter18_babysit.sh); exits when none of the given jobs remain in the queue.
while [ -n "$(squeue -h -j $(echo "$@" | tr ' ' ',') 2>/dev/null)" ]; do
  scripts/iter18_babysit.sh "$@" > /dev/null
  sleep 120
done
