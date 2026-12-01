#!/bin/bash
# CS230 final comparison runs (2026-11-27): visual supervision (seed 42) + two extra seeds of exact / no-ranking.
# One run per output directory. A run starts only if it can CREATE its lock directory (atomic mkdir), so a second
# launcher can never train the same config into the same files (the 2026-11-27 label-study duplicate-launch issue).
# CPU, 4 threads each, low priority; all given runs in parallel.
# Usage: bash scripts/launchers/cs230_final_v1.sh visual_s42 exact_s43 exact_s44 norank_s43 norank_s44
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniconda3/envs/quantification/bin/python}
OUT=outputs/cs230/cs230_v1/final_v1
mkdir -p $OUT/locks
for v in "$@"; do
  if ! mkdir $OUT/locks/$v 2>/dev/null; then echo "$(date '+%F %T') skip $v (lock exists: already started)"; continue; fi
  echo "$(date '+%F %T') start $v (cpu)"
  ( CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 $PY scripts/robocasa/cs230/train_anchor_edit.py \
      --config configs/robocasa/cs230/final_v1/$v.yaml > $OUT/$v.log 2>&1; echo "$(date '+%F %T') end $v (exit $?)" ) &
done
wait
echo "$(date '+%F %T') ALL DONE"
