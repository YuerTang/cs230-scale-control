#!/bin/bash
# CS230 final comparison: verify every final_v1 checkpoint, then evaluate in simulation (seen validation + R066).
# Protocol: FINAL-epoch checkpoint (<name>_last.pt). R039 stays sealed (the eval script cannot load it).
# Usage: bash scripts/launchers/cs230_final_v1_eval.sh RUN_NAME name1 name2 ...
#   each name is a run under models/cs230/final_v1/<name>/ ; lanes are built per name by the rules below.
set -eu
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniconda3/envs/quantification/bin/python}
RUN=$1; shift
VIS=data/cs230/cs230_v1/visual_labels/direct_quantile_qwen3.8-max_train.npz
ARGS=""
for v in "$@"; do
  # integrity: one completed run per directory, final checkpoint at the configured epoch, weights load
  $PY - "$v" <<'E'
import json, sys, yaml, torch
v = sys.argv[1]
cfg = yaml.safe_load(open(f"configs/robocasa/cs230/final_v1/{v}.yaml"))
run = json.load(open(f"outputs/cs230/cs230_v1/final_v1/{v}/run.json"))
meta = json.load(open(f"models/cs230/final_v1/{v}/{v}_last.meta.json"))
assert run["status"] == "completed" and run["last_epoch"] == cfg["train"]["epochs"] == meta["epoch"], (v, run, meta["epoch"])
assert meta["config"].endswith(f"final_v1/{v}.yaml") and meta["hp"]["seed"] == cfg["train"]["seed"], v
assert cfg["data"].get("train_labels") == meta.get("train_labels") and cfg["data"].get("rollouts_per_door") == meta.get("rollouts_per_door"), v
assert meta["hp"]["lambda_rank"] == cfg["train"]["lambda_rank"] and meta["hp"]["lambda_pair"] == cfg["train"]["lambda_pair"], v
sd = torch.load(f"models/cs230/final_v1/{v}/{v}_last.pt", map_location="cpu", weights_only=False)
assert all(torch.isfinite(t).all() for t in sd.values() if t.dtype.is_floating_point), f"{v}: non-finite weights"
n_curve = sum(1 for _ in open(f"outputs/cs230/cs230_v1/final_v1/{v}/curves.jsonl"))
print(f"verified {v}: epoch {meta['epoch']}, seed {meta['hp']['seed']}, lambda_rank {meta['hp']['lambda_rank']}, "
      f"lambda_pair {meta['hp']['lambda_pair']}, labels {meta.get('train_labels')}, {n_curve} curve rows, wall {run['wall_s']:.0f}s")
E
  CK=models/cs230/final_v1/$v/${v}_last.pt
  case $v in direct_*) ARGS="$ARGS --model $v=$CK"; continue ;; esac   # no lookup to calibrate
  ARGS="$ARGS --model $v=$CK --model ${v}_q=$CK --calib_quantile ${v}_q"
  case $v in
    norank_s*|norank_n*|nopair_norank_*)   # trained without labels in the loss: also calibrate with visual labels only
      ARGS="$ARGS --calib_labels ${v}_q=$VIS --model ${v}_vis=$CK --calib_labels ${v}_vis=$VIS" ;;
    visual_*|nopair_visual_*) ARGS="$ARGS --model ${v}_selected=models/cs230/final_v1/$v/${v}_best.pt" ;;
  esac
done
OD=outputs/cs230/cs230_v1/eval/$RUN
mkdir -p $OD
for s in val_seen unseen_val; do
  nice -n 10 $PY scripts/robocasa/cs230/eval_anchor_edit.py --split $s --run $RUN $ARGS --workers ${WORKERS:-12} > $OD/eval_$s.log 2>&1
  echo "$s finished"; grep -E "^(val_seen|unseen_val) " $OD/eval_$s.log | grep -v unedited
done
