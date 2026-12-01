#!/bin/bash
# CS230 label-precision study: train the variants one at a time (shared GPU), then stop.
# Usage: bash scripts/launchers/cs230_label_study.sh [variant ...]   (default: all seven)
# Labels must exist first: python scripts/robocasa/cs230/make_degraded_labels.py
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniconda3/envs/quantification/bin/python}
VARIANTS=${@:-noise010 exact norank levels5 noise020 levels11 levels3}
mkdir -p outputs/cs230/cs230_v1/label_study
for v in $VARIANTS; do
  if [ -f models/cs230/label_study/label_study_${v}_best.pt ] && [ -f outputs/cs230/cs230_v1/label_study/label_study_${v}/run.json ]; then
    echo "$(date '+%F %T') skip $v (finished)"; continue
  fi
  echo "$(date '+%F %T') start $v"
  $PY scripts/robocasa/cs230/train_anchor_edit.py --config configs/robocasa/cs230/label_study/label_study_${v}.yaml \
    > outputs/cs230/cs230_v1/label_study/label_study_${v}.log 2>&1
  echo "$(date '+%F %T') end $v (exit $?)"
done
echo "$(date '+%F %T') ALL DONE"
