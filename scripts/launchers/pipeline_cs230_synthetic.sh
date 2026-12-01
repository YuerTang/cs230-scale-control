#!/usr/bin/env bash
# CS230 synthetic fridge-door dataset + unchanged V5 baseline: every command, in order.
# Usage: bash scripts/launchers/pipeline_cs230_synthetic.sh <stage>
#   split | pilot | data | heldout | build | check | train | eval | freeze | test | report
# Each stage is explicit; nothing large runs unless named. All outputs: data/cs230/, outputs/cs230/, models/cs230/.
set -euo pipefail
PY=${PY:-$HOME/miniconda3/envs/quantification/bin/python}
cd "$(dirname "$0")/../.." || exit 1
export MUJOCO_GL=${MUJOCO_GL:-egl}
S=scripts/robocasa/cs230
CKPT=${CKPT:-models/cs230/v5_synthetic_v1/cs230_v1_train_N*_v5_synthetic_v1_cs230_best.pt}
RUN=${RUN:-v5_synthetic_v1}

case "${1:-}" in
  split)   $PY $S/make_door_split.py ;;                                   # geometry-only door split manifest
  pilot)   $PY $S/run_rollouts.py --split pilot --dry-run
           $PY $S/run_rollouts.py --split pilot --video-per-door
           $PY $S/build_v5_dataset.py --splits pilot --tag pilot
           $PY $S/check_pipeline.py --splits pilot --npz-tag pilot
           $PY $S/eval_ladder.py --split pilot --npz-tag pilot --lanes oracle --run pilot_oracle
           $PY $S/smoke_v5.py --npz data/cs230/cs230_v1/pilot_pilot.npz
           $PY $S/make_report.py pilot ;;
  data)    $PY $S/run_rollouts.py --split train --dry-run                  # 14 doors x 100 = 1400
           $PY $S/run_rollouts.py --split train
           $PY $S/run_rollouts.py --split val_seen ;;                      # 14 doors x 15 = 210
  heldout) $PY $S/run_rollouts.py --split test_seen                        # 14 doors x 11 targets x 3 = 462
           $PY $S/run_rollouts.py --split unseen_val ;;                    # R066 x 11 x 3 = 33
  build)   $PY $S/build_v5_dataset.py --splits train,val_seen,test_seen,unseen_val --summary ;;
  check)   $PY $S/check_pipeline.py --splits train,val_seen,test_seen,unseen_val ;;
  train)   $PY $S/train_v5.py --config configs/robocasa/cs230/v5_synthetic_v1.yaml ;;
  eval)    $PY $S/eval_ladder.py --split test_seen  --ckpt $CKPT --run $RUN
           $PY $S/eval_ladder.py --split unseen_val --ckpt $CKPT --run $RUN
           $PY $S/make_report.py final --run $RUN --train-run cs230_v5_synthetic_v1 ;;
  freeze)  $PY $S/make_report.py freeze --ckpt $CKPT --run $RUN ;;           # writes FROZEN.json (once)
  test)    $PY $S/run_rollouts.py --split unseen_test --i-confirm-frozen   # R039, only after freeze
           $PY $S/build_v5_dataset.py --splits unseen_test
           $PY $S/eval_ladder.py --split unseen_test --ckpt $CKPT --run $RUN --i-confirm-frozen
           $PY $S/make_report.py final --run $RUN --train-run cs230_v5_synthetic_v1 ;;
  *) echo "stage? split|pilot|data|heldout|build|check|train|eval|freeze|test" ; exit 2 ;;
esac
