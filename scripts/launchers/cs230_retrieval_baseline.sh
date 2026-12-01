#!/bin/bash
# Nearest-neighbour retrieval baseline in simulation: full training library, then the nested reduced libraries.
# Usage: bash scripts/launchers/cs230_retrieval_baseline.sh [N ...]   (N = rollouts per door; no arguments = full library only)
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniconda3/envs/quantification/bin/python}
VIS=data/cs230/cs230_v1/visual_labels/direct_quantile_qwen3.8-max_train.npz
for n in full "$@"; do
  RUN=retrieval_$n; EXTRA=""
  [ "$n" != full ] && { RUN=retrieval_n$n; EXTRA="--rollouts_per_door $n"; }
  OD=outputs/cs230/cs230_v1/eval/$RUN; mkdir -p $OD
  for s in val_seen unseen_val; do
    nice -n 10 $PY scripts/robocasa/cs230/eval_retrieval_baseline.py --split $s --run $RUN $EXTRA \
      --lane retrieval_exact --lane retrieval_visual=$VIS --workers ${WORKERS:-6} > $OD/eval_$s.log 2>&1
    echo "$RUN $s:"; grep -E "^(val_seen|unseen_val) |REFUSING|Error" $OD/eval_$s.log
  done
done
