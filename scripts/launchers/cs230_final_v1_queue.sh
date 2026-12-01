#!/bin/bash
# Run a list of final_v1 configs through cs230_final_v1.sh, at most N at a time (CPU, 4 threads each, nice 10).
# Each run still needs its own lock directory, so a name can never be trained twice.
# Usage: bash scripts/launchers/cs230_final_v1_queue.sh N name1 name2 ...
set -u
cd "$(dirname "$0")/../.."
N=$1; shift
printf '%s\n' "$@" | xargs -P "$N" -n 1 bash scripts/launchers/cs230_final_v1.sh
echo "$(date '+%F %T') QUEUE DONE"
