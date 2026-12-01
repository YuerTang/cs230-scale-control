#!/bin/bash
# Wait until every named final_v1 run has written run.json (the trainer writes it when it stops, completed or not),
# then evaluate the group in simulation with cs230_final_v1_eval.sh (which verifies each run before using it).
# Usage: bash scripts/launchers/cs230_final_v1_eval_when_done.sh RUN_NAME name1 name2 ...
set -u
cd "$(dirname "$0")/../.."
RUN=$1; shift
for v in "$@"; do
  until [ -f outputs/cs230/cs230_v1/final_v1/$v/run.json ]; do sleep 60; done
done
echo "$(date '+%F %T') group $RUN ready"
bash scripts/launchers/cs230_final_v1_eval.sh $RUN "$@"
echo "$(date '+%F %T') group $RUN evaluated (exit $?)"
