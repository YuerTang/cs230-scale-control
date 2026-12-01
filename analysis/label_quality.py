"""Properties of each training-label set, measured against simulator openness (diagnostic only).
Writes label_quality_EVAL_ONLY.json. Pair statistics use all pairs of the 1,393 training rows."""
import json
import numpy as np
from scipy.stats import spearmanr

tr = np.load("data/cs230/cs230_v1/cs230_v1_train.npz", allow_pickle=True)
y = tr["openness"].astype(float)
rid = list(map(str, tr["meta_rollout_id"]))
door = np.array(list(map(str, tr["meta_door"])))
sets = {"exact": None, "levels11": "label_study/levels11", "levels5": "label_study/levels5", "levels3": "label_study/levels3",
        "noise010": "label_study/noise010", "noise020": "label_study/noise020",
        "visual": "visual_labels/direct_quantile_qwen3.8-max"}
iu = np.triu_indices(len(y), 1)
gap = (y[:, None] - y[None, :])[iu]
same = (door[:, None] == door[None, :])[iu]
out = {}
for name, p in sets.items():
    if p is None:
        lab = y.copy()
    else:
        f = np.load(f"data/cs230/cs230_v1/{p}_train.npz", allow_pickle=True)
        m = dict(zip(map(str, f["rollout_id"]), f["label"].astype(float)))
        lab = np.array([m[r] for r in rid])
    d = (lab[:, None] - lab[None, :])[iu]
    def acc(sel):      # share of pairs ordered correctly; a tied label counts as not ordered
        return float((np.sign(d[sel]) == np.sign(gap[sel])).mean())
    big, small = np.abs(gap) >= 0.2, (np.abs(gap) >= 0.05) & (np.abs(gap) < 0.2)
    out[name] = dict(mae=float(np.abs(lab - y).mean()), spearman=float(spearmanr(lab, y)[0]),
                     n_distinct=int(len(np.unique(lab))), tie_fraction_all_pairs=float((d == 0).mean()),
                     order_acc_gap_ge_0p2=acc(big), order_acc_gap_0p05_to_0p2=acc(small),
                     order_acc_same_door=acc(same & (np.abs(gap) >= 0.05)), order_acc_cross_door=acc(~same & (np.abs(gap) >= 0.05)),
                     largest_group_share=float(np.unique(lab, return_counts=True)[1].max() / len(lab)))
    print(name, json.dumps({k: round(v, 3) for k, v in out[name].items()}))
json.dump(out, open("analysis/label_quality_EVAL_ONLY.json", "w"), indent=1)
