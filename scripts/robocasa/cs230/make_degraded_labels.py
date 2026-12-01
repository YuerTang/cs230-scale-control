"""Label-precision study for the CS230 report: how accurate must the ranking labels be?

Writes degraded copies of the simulator openness label for the train and seen-validation splits, in the
format train_anchor_edit.load_labels reads (npz: rollout_id, label). These are SIMULATED degradations of
the measured label (a controlled study), not visual labels: they tell us what label precision a labelling
method has to reach. Noise is seeded per rollout id, so the files are reproducible.

  python scripts/robocasa/cs230/make_degraded_labels.py            # writes data/cs230/cs230_v1/label_study/
"""
import argparse
import hashlib
import json
import os

import numpy as np
from scipy.stats import spearmanr

SALT = "cs230-label-study-v1"
VARIANTS = {                                  # name: (number of levels or None, gaussian noise sd)
    "levels11": (11, 0.0),                    # rounded to the nearest 0.1
    "levels5": (5, 0.0),                      # rounded to the nearest 0.25
    "levels3": (3, 0.0),                      # closed / half / open
    "noise010": (None, 0.10),                 # sd equal to the success tolerance
    "noise020": (None, 0.20),
}


def unit_normal(rid):                      # one draw per rollout, shared by every noise variant (noise020 = 2 x noise010 before clipping)
    h = hashlib.sha256(f"{SALT}|{rid}".encode()).digest()
    seed = int.from_bytes(h[:8], "little")
    return np.random.default_rng(seed).standard_normal()


def degrade(y, rid, name):
    levels, sd = VARIANTS[name]
    out = y.astype(np.float64).copy()
    if sd:
        out = np.clip(out + sd * np.array([unit_normal(r) for r in rid]), 0.0, 1.0)
    if levels:
        out = np.round(out * (levels - 1)) / (levels - 1)
    return out.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/cs230/cs230_v1")
    p.add_argument("--out_dir", default="data/cs230/cs230_v1/label_study")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    summary = {}
    for split in ["train", "val_seen"]:
        z = np.load(os.path.join(a.data_dir, f"cs230_v1_{split}.npz"), allow_pickle=True)
        y, rid = z["openness"].astype(np.float32), np.array(list(map(str, z["meta_rollout_id"])))
        assert len(set(rid)) == len(rid), f"{split}: duplicate rollout ids"
        for name in VARIANTS:
            lab = degrade(y, rid, name)
            np.savez(os.path.join(a.out_dir, f"{name}_{split}.npz"), rollout_id=rid, label=lab)
            summary[f"{name}_{split}"] = dict(
                n=int(len(y)), distinct_values=int(len(np.unique(lab))),
                mean_abs_error=float(np.abs(lab - y).mean()),
                error_sd=float((lab - y).std()), share_within_0_10=float((np.abs(lab - y) <= 0.10).mean()),
                pearson=float(np.corrcoef(lab, y)[0, 1]), spearman=float(spearmanr(lab, y)[0]))
    json.dump(summary, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=1)
    for k, v in summary.items():
        print(f"{k:22s} distinct {v['distinct_values']:5d}  MAE {v['mean_abs_error']:.3f}  "
              f"error sd {v['error_sd']:.3f}  Pearson {v['pearson']:.3f}  Spearman {v['spearman']:.3f}")


if __name__ == "__main__":
    main()
