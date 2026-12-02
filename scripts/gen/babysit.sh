#!/bin/bash
# Keep one protected-QOS pack job (scripts/gen/pack.sbatch, 2 GPUs) queued/running at all times. Login node: squeue/sbatch only.
while true; do
  if [ -z "$(squeue -u $USER -h -q protected -o %i)" ]; then
    J=$(scripts/submit.sh scripts/gen/pack.sbatch "gen protected pack worker (2 GPUs, one run per GPU)")
    echo "$J pack" >> artifacts/generalization/jobs.txt
    echo "$(date -u +%FT%TZ) pack job $J" >> artifacts/generalization/babysit.log
  fi
  sleep 120
done
