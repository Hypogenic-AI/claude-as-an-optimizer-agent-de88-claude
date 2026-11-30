#!/bin/bash
# usage: scripts/write_job_json.sh JOB_ID SCRIPT "description" SUBMITTED_AT_UTC  -> dsi-slurm-artifacts/JOB_ID/job.json (per-task states for arrays)
J=$1; SCRIPT=$2; DESC=$3; SUB=$4
mkdir -p dsi-slurm-artifacts/$J
TASKS=$(sacct -j $J -X --format=JobID,State,ExitCode,NodeList,Elapsed -P -n | paste -sd';' -)
ALL=$(sacct -j $J -X --format=State -P -n | sort -u | paste -sd, -)
FIRST=$(sacct -j $J -X --format=State,ExitCode -P -n | head -1)
ST=$(echo "$FIRST" | cut -d'|' -f1); EC=$(echo "$FIRST" | cut -d'|' -f2)
[ "$ALL" != "$ST" ] && ST="$ALL"
case "$ST" in COMPLETED) S=completed;; CANCELLED*) S=cancelled;; TIMEOUT*) S=timeout;; PREEMPTED*) S=preempted;; FAILED|NODE_FAIL|OUT_OF_MEMORY) S=failed;; *) S=unknown;; esac
cat > dsi-slurm-artifacts/$J/job.json <<EOT
{
  "job_id": "$J",
  "status": "$S",
  "slurm_state": "$ST",
  "exit_code": "$EC",
  "script": "$SCRIPT",
  "description": "$DESC; tasks: $TASKS",
  "submitted_at_utc": "$SUB",
  "recorded_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOT
cat dsi-slurm-artifacts/$J/job.json
