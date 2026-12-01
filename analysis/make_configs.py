"""Generate the 2026-11-29 overnight configs (config-only variants of the final recipe: cross-pair edit loss OFF).
Each config = text copy of a base final_v1 config with named substitutions; refuses to overwrite an existing file.
Usage (repo root): python analysis/make_configs.py   -> prints the new run names
"""
import os, re
D = "configs/robocasa/cs230/final_v1"
BASE = {"rank": "nopair_rank_s42", "visual": "nopair_visual_s42", "norank": "nopair_norank_s42", "direct_visual": "direct_visual_s42"}
VIS = "data/cs230/cs230_v1/visual_labels/direct_quantile_qwen3.8-max"
made = []

def sub(t, pat, rep):
    t2, n = re.subn(pat, rep, t, flags=re.M)
    assert n == 1, (pat, n)
    return t2

def make(name, base, note, seed=42, n=None, lam=None, fixed_margin=None, labels=None, tv=False):
    t = open(f"{D}/{BASE[base]}.yaml").read().replace(BASE[base], name)
    t = f"# 2026-11-29 overnight: {name}. {note} Base: {BASE[base]}.yaml (edit loss OFF).\n" + t
    t = sub(t, r"^  seed: 42$", f"  seed: {seed}").replace(", seed 42.", f", seed {seed}.")
    if n:      # matched optimiser steps: 110,000 = epochs x ceil(14 n / 64)
        steps = -(-14 * n // 64); ep = 110000 // steps
        t = sub(t, r"^(  val: .*)$", rf"\1\n  rollouts_per_door: {n}   # nested preregistered subset (train_anchor_edit.subset_rollouts)")
        t = sub(t, r"^  epochs: 5000$", f"  epochs: {ep}")
        t = sub(t, r"^  val_every: 200$", f"  val_every: {ep // 25}")
        t = sub(t, r"^  print_every: 1000$", f"  print_every: {ep // 5}")
    if lam is not None:
        t = sub(t, r"^  lambda_rank: 1.0$", f"  lambda_rank: {lam}")
    if fixed_margin:   # gaps <= 1, so clamp(gap, min=1) == 1 for every ordered pair: margin = alpha for all pairs (ties excluded by the loss)
        t = sub(t, r"^  alpha: 1.0$", f"  alpha: {fixed_margin}")
        t = sub(t, r"^  min_gap: 0.0$", "  min_gap: 1.0")
    if labels:  # simulated degraded labels (label-precision study)
        t = sub(t, r"^(  val: .*)$", rf"\1\n  train_labels: data/cs230/cs230_v1/label_study/{labels}_train.npz\n"
                rf'  val_labels: data/cs230/cs230_v1/label_study/{labels}_val_seen.npz\n  label_source: "simulated degradation: {labels}"')
    if tv:
        t = sub(t, r"^(  val: .*)$", r"\1\n  train_features: data/cs230/cs230_v1/frames/cs230_v1_train_resnet18.npz\n"
                r"  val_features: data/cs230/cs230_v1/frames/cs230_v1_val_seen_resnet18.npz")
        t = sub(t, r"^  arm: T$", "  arm: TV")
    p = f"{D}/{name}.yaml"
    if os.path.exists(p) and open(p).read() == t:      # already generated, unchanged: leave it alone
        return
    # never overwrite a config this script did not generate itself
    assert not os.path.exists(p) or open(p).readline().startswith("# 2026-11-29 overnight:"), p
    open(p, "w").write(t)
    made.append(name)

# P1 sample efficiency (70 and 252 demonstrations)
for s in (42, 43, 44):
    for b in ("rank", "visual", "norank"):
        make(f"nopair_{b}_n5_s{s}", b, "Data efficiency: 5 rollouts per door (70 demonstrations), 110,000 steps.", seed=s, n=5)
for b in ("rank", "visual", "norank"):
    make(f"nopair_{b}_n18_s42", b, "Data efficiency: 18 rollouts per door (252 demonstrations), 110,000 steps.", n=18)
# P1 ordering-only (fixed margin 0.4 = mean label gap over ordered pairs) vs magnitude-aware (existing runs)
make("nopair_visual_fixm_s42", "visual", "Ordering-only ranking: fixed margin 0.4 for every ordered pair.", fixed_margin=0.4)
make("nopair_rank_fixm_s42", "rank", "Ordering-only ranking: fixed margin 0.4 for every ordered pair.", fixed_margin=0.4)
# P1 image features as model input, final protocol
make("nopair_rank_tv_s42", "rank", "Trajectory + ResNet-18 features as input (arm TV), exact ranking labels.", tv=True)
make("nopair_visual_tv_s42", "visual", "Trajectory + ResNet-18 features as input (arm TV), visual ranking labels.", tv=True)
# P2 ranking weight with visual labels
for lam, tag in ((0.1, "lr01"), (0.5, "lr05"), (2.0, "lr20")):
    make(f"nopair_visual_{tag}_s42", "visual", f"Ranking weight {lam} with visual labels.", lam=lam)
# label-precision study under the final recipe
for lab in ("levels11", "levels5", "levels3", "noise010", "noise020"):
    make(f"nopair_{lab}_s42", "rank", f"Label precision under the final recipe: {lab}.", labels=lab)
# reduced-trajectory sweep (added later the same day): 2, 3, 10, 30, 50 rollouts per door; 5 and 18 exist above.
# 1 rollout per door is not trainable: the trainer needs two rows per door to form an anchor/query pair.
for n in (2, 3, 10, 30, 50):
    for b in ("rank", "visual", "norank", "direct_visual"):
        nm = f"direct_visual_n{n}_s42" if b == "direct_visual" else f"nopair_{b}_n{n}_s42"
        make(nm, b, f"Reduced-trajectory sweep: {n} rollouts per door ({14 * n} demonstrations), 110,000 steps.", n=n)
for n in (5, 18):
    make(f"direct_visual_n{n}_s42", "direct_visual", f"Reduced-trajectory sweep: {n} rollouts per door, 110,000 steps.", n=n)
print(" ".join(made))
