#!/bin/bash
# usage: scripts/submit.sh SCRIPT "description" [extra sbatch args...] -> prints JOB_ID; creates dsi-slurm-artifacts/JOB_ID/ before release
S=$1; DESC=$2; shift 2
J=$(sbatch --parsable --hold --chdir="$PWD" "$@" "$S" | tail -n 1); J=${J%%;*}
mkdir -p dsi-slurm-artifacts/$J
echo "$S|$DESC|$(date -u +%Y-%m-%dT%H:%M:%SZ)" > dsi-slurm-artifacts/$J/submit_meta.txt
scontrol release $J
echo $J
