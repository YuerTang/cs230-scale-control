#!/bin/bash
# GPU variant of cs230_final_v1.sh (same lock directory, so a run can never be trained twice, on either device).
# Usage: bash scripts/launchers/cs230_final_v1_gpu.sh name1 [name2 ...]   (all given runs in parallel on GPU 0)
#        N at a time: printf '%s\n' names... | xargs -P N -n 1 bash scripts/launchers/cs230_final_v1_gpu.sh
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniconda3/envs/quantification/bin/python}
OUT=outputs/cs230/cs230_v1/final_v1
mkdir -p $OUT/locks
for v in "$@"; do
  if ! mkdir $OUT/locks/$v 2>/dev/null; then echo "$(date '+%F %T') skip $v (lock exists: already started)"; continue; fi
  echo "$(date '+%F %T') start $v (gpu 0)"
  ( CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 $PY scripts/robocasa/cs230/train_anchor_edit.py \
      --config configs/robocasa/cs230/final_v1/$v.yaml > $OUT/$v.log 2>&1; echo "$(date '+%F %T') end $v (exit $?)" ) &
done
wait
