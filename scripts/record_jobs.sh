#!/bin/bash
# Writes dsi-slurm-artifacts/<JOB_ID>/job.json for every submitted job (after they end).
for J in 2343067 2343068 2343078 2343079 2343080 2343083; do
  mkdir -p dsi-slurm-artifacts/$J
  STATES=$(sacct -j $J -X --format=JobID,State,ExitCode -P -n | paste -sd';' -)
  FIRST=$(sacct -j $J -X --format=State,ExitCode -P -n | head -1)
  ST=$(echo "$FIRST" | cut -d'|' -f1); EC=$(echo "$FIRST" | cut -d'|' -f2)
  case "$ST" in COMPLETED) S=completed;; CANCELLED*) S=cancelled;; TIMEOUT*) S=timeout;; FAILED|NODE_FAIL|OUT_OF_MEMORY) S=failed;; *) S=unknown;; esac
  SCRIPT=scripts/worker.sbatch; [ $J = 2343067 ] && SCRIPT=scripts/run_group.sbatch
  cat > dsi-slurm-artifacts/$J/job.json <<EOT
{"job_id": "$J", "status": "$S", "slurm_state": "$ST", "exit_code": "$EC", "script": "$SCRIPT",
 "description": "queue worker(s) for LM-pretraining optimizer-agent runs; per-task states: $STATES",
 "submitted_at_utc": "2026-11-28T04:3x-04:4xZ (see sacct Submit)", "recorded_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"}
EOT
done
