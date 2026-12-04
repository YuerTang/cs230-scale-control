#!/bin/bash
# 2026-12-03 labelling-budget study (validation splits only; the held-out test stays as run once on 2026-12-01).
# Trains sublab_visual_n{10,30,50}_s42 (labels calibrated from the subset's own VLM scores), then evaluates them and the
# existing nopair_norank_n{10,30,50}_s42 models with a lookup built from the same subset-only labels.
# Usage: bash scripts/launchers/cs230_sublab.sh     (locks prevent a second training; eval is skipped if its summary exists)
set -eu
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniconda3/envs/quantification/bin/python}
L=data/cs230/cs230_v1/visual_labels_subset
bash scripts/launchers/cs230_final_v1_gpu.sh sublab_visual_n10_s42 sublab_visual_n30_s42 sublab_visual_n50_s42
ARGS=""
for n in 10 30 50; do
  v=sublab_visual_n${n}_s42; CK=models/cs230/final_v1/$v/${v}_last.pt
  grep -q '"status": "completed"' outputs/cs230/cs230_v1/final_v1/$v/run.json || { echo "$v did not complete"; exit 1; }
  w=nopair_norank_n${n}_s42
  ARGS="$ARGS --model $v=$CK --model ${w}_sublab=models/cs230/final_v1/$w/${w}_last.pt --calib_labels ${w}_sublab=$L/subset_n${n}_qwen3.8-max_train.npz"
done
RUN=sublab_v1; OD=outputs/cs230/cs230_v1/eval/$RUN; mkdir -p $OD
for s in val_seen unseen_val; do
  [ -f $OD/anchor_edit_${s}_summary.json ] && { echo "$s already evaluated"; continue; }
  nice -n 10 $PY scripts/robocasa/cs230/eval_anchor_edit.py --split $s --run $RUN $ARGS --workers ${WORKERS:-12} > $OD/eval_$s.log 2>&1
  echo "$s finished"; grep -E "^(val_seen|unseen_val) " $OD/eval_$s.log | grep -v unedited
done
echo "CHAIN DONE"
