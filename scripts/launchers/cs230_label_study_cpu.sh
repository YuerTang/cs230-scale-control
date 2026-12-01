#!/bin/bash
# CS230 label-precision study on CPU (the shared GPU was 7x slower than CPU under contention on 2026-11-27).
# Runs the given variants in waves of $PAR, 4 threads each, at low priority (nice) so other users keep priority.
# Usage: bash scripts/launchers/cs230_label_study_cpu.sh exact norank levels5 noise020 levels11 levels3
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniconda3/envs/quantification/bin/python}
PAR=${PAR:-3}
OUT=outputs/cs230/cs230_v1/label_study
mkdir -p $OUT
run() {
  v=$1
  if [ -d $OUT/label_study_${v} ]; then echo "$(date '+%F %T') skip $v (already started elsewhere)"; return; fi
  echo "$(date '+%F %T') start $v (cpu)"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 $PY scripts/robocasa/cs230/train_anchor_edit.py \
    --config configs/robocasa/cs230/label_study/label_study_${v}.yaml > $OUT/label_study_${v}.log 2>&1
  echo "$(date '+%F %T') end $v (exit $?)"
}
n=0
for v in "$@"; do
  run $v &
  n=$((n+1))
  if [ $((n % PAR)) -eq 0 ]; then wait; fi
done
wait
echo "$(date '+%F %T') ALL DONE"
