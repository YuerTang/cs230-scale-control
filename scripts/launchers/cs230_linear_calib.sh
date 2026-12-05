#!/bin/bash
# 2026-12-04: global linear calibration instead of the lookup (validation splits only; existing final checkpoints).
# Usage: bash scripts/launchers/cs230_linear_calib.sh    (skips a split whose summary exists)
set -eu
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniconda3/envs/quantification/bin/python}
VIS=data/cs230/cs230_v1/visual_labels/direct_quantile_qwen3.8-max_train.npz
ARGS=""
for s in 42 43 44; do
  for f in nopair_visual nopair_rank; do v=${f}_s$s; ARGS="$ARGS --model ${v}_lin=models/cs230/final_v1/$v/${v}_last.pt --calib_linear ${v}_lin"; done
  v=nopair_norank_s$s; ARGS="$ARGS --model ${v}_vislin=models/cs230/final_v1/$v/${v}_last.pt --calib_labels ${v}_vislin=$VIS --calib_linear ${v}_vislin"
done
RUN=linear_calib_v1; OD=outputs/cs230/cs230_v1/eval/$RUN; mkdir -p $OD
for sp in val_seen unseen_val; do
  [ -f $OD/anchor_edit_${sp}_summary.json ] && { echo "$sp already evaluated"; continue; }
  nice -n 10 $PY scripts/robocasa/cs230/eval_anchor_edit.py --split $sp --run $RUN $ARGS --workers ${WORKERS:-15} > $OD/eval_$sp.log 2>&1
  echo "$sp finished"; grep -E "^(val_seen|unseen_val) " $OD/eval_$sp.log | grep -v unedited
done
echo "CHAIN DONE"
