#!/bin/bash
# usage: release_when_ready.sh JOB TASK STAGE -> scontrol release JOB once src/gen_plan.py can resolve index 0 of TASK/STAGE
J=$1; T=$2; S=$3
until .venv/bin/python src/gen_plan.py args $T $S 0 >/dev/null 2>&1; do sleep 300; done
scontrol release $J; echo "$(date -u +%FT%TZ) released $J ($T $S)" >> artifacts/generalization/babysit.log
