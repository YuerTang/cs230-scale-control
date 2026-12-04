#!/bin/bash
# CS230 final held-out evaluation, run ONCE after the protocol freeze (outputs/cs230/cs230_v1/FROZEN.json).
# Stages: data = generate + build the unseen-test door reference rollouts; eval = physical evaluation on both held-out splits.
# Usage: bash scripts/launchers/cs230_final_test.sh data|eval        (WORKERS=12 by default)
set -eu
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniconda3/envs/quantification/bin/python}
export MUJOCO_GL=${MUJOCO_GL:-egl}
S=scripts/robocasa/cs230
VIS=data/cs230/cs230_v1/visual_labels/direct_quantile_qwen3.8-max_train.npz
W=${WORKERS:-12}
case "${1:-}" in
  data)
    nice -n 10 $PY $S/run_rollouts.py --split unseen_test --i-confirm-frozen --workers $W
    $PY $S/build_v5_dataset.py --splits unseen_test ;;
  eval)
    RUN=final_test; OD=outputs/cs230/cs230_v1/eval/$RUN; mkdir -p $OD
    [ -e data/cs230/cs230_v1/cs230_v1_unseen_test.npz ] || { echo "run the data stage first"; exit 1; }
    # every frozen checkpoint and file must still have the frozen contents
    $PY - <<'PYE'
import hashlib, json
F = json.load(open("outputs/cs230/cs230_v1/FROZEN.json"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
bad = [n for n, c in F["checkpoints"].items() if sha(c["path"]) != c["sha256"]] + [f for f, h in F["files"].items() if sha(f) != h]
assert len(F["checkpoints"]) == 15 and not bad, f"changed since the freeze: {bad}"
print("freeze verified:", len(F["checkpoints"]), "checkpoints,", len(F["files"]), "files")
PYE
    ARGS=""
    for s in 42 43 44; do
      for v in direct_visual direct_exact nopair_visual nopair_rank; do
        ARGS="$ARGS --model ${v}_s$s=models/cs230/final_v1/${v}_s$s/${v}_s${s}_last.pt"
      done
      v=nopair_norank_s$s       # trained without labels in the loss: lookup calibrated with visual labels only
      ARGS="$ARGS --model ${v}_vis=models/cs230/final_v1/$v/${v}_last.pt --calib_labels ${v}_vis=$VIS"
    done
    for sp in test_seen unseen_test; do            # each step runs once: a finished step is never re-run
      if [ -e $OD/anchor_edit_${sp}_summary.json ]; then echo "$sp models: already done, skipped"; else
        nice -n 10 $PY $S/eval_anchor_edit.py --split $sp --i-confirm-frozen --run $RUN $ARGS --workers $W > $OD/eval_$sp.log 2>&1
        echo "$sp models finished"; grep -E "^(test_seen|unseen_test) " $OD/eval_$sp.log
      fi
      RD=outputs/cs230/cs230_v1/eval/${RUN}_retrieval
      if [ -e $RD/anchor_edit_${sp}_summary.json ]; then echo "$sp retrieval: already done, skipped"; else
        nice -n 10 $PY $S/eval_retrieval_baseline.py --split $sp --i-confirm-frozen --run ${RUN}_retrieval \
          --lane retrieval_exact --lane retrieval_visual=$VIS --workers $W > $OD/eval_retrieval_$sp.log 2>&1
        echo "$sp retrieval finished"; grep -E "^(test_seen|unseen_test) |REFUSING|Error" $OD/eval_retrieval_$sp.log
      fi
    done ;;
  *) echo "stage? data|eval"; exit 2 ;;
esac
