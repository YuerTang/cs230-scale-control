#!/bin/bash
# Training supervision x calibration labels (diagnostic): the cells that the standard lanes do not already cover.
#   exact-ranking checkpoints calibrated with VISUAL labels; visual-ranking checkpoints calibrated with SIMULATOR
#   openness (diagnostic oracle, not part of a visually supervised method). No training. R039 stays sealed.
# Usage: bash scripts/launchers/cs230_final_v1_calmatrix.sh RUN_NAME
set -eu
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniconda3/envs/quantification/bin/python}
RUN=$1
VIS=data/cs230/cs230_v1/visual_labels/direct_quantile_qwen3.8-max_train.npz
ARGS=""
for s in 42 43 44; do
  r=nopair_rank_s$s; v=nopair_visual_s$s
  ARGS="$ARGS --model ${r}_viscal=models/cs230/final_v1/$r/${r}_last.pt --calib_labels ${r}_viscal=$VIS"
  ARGS="$ARGS --model ${v}_simcal=models/cs230/final_v1/$v/${v}_last.pt --calib_labels ${v}_simcal=simulator"
done
OD=outputs/cs230/cs230_v1/eval/$RUN
mkdir -p $OD
for s in val_seen unseen_val; do
  nice -n 10 $PY scripts/robocasa/cs230/eval_anchor_edit.py --split $s --run $RUN $ARGS --workers ${WORKERS:-8} > $OD/eval_$s.log 2>&1
  echo "$s finished"; grep -E "^(val_seen|unseen_val) " $OD/eval_$s.log | grep -v unedited
done
