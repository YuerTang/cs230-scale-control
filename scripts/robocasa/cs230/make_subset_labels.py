"""Subset-only visual labels (CS230 report, labelling-budget study). No VLM calls: cached scores only.

For a nested door-balanced training subset (train_anchor_edit.subset_rollouts, n rollouts per door) the VLM scores of
ONLY those rollouts are ranked and mapped onto the requested-openness prior, exactly as vlm_label_full.cmd_labels does
for the full set. Simulator openness is never read here.

The trainer requires a label for every row of the split file before it subsets, so rows outside the subset (and the
validation rows) get the subset's score -> label table by interpolation. Those rows are never used for the ranking
loss or the lookup of a subset model (both are restricted to the subset); validation labels only feed the monitor.

    python scripts/robocasa/cs230/make_subset_labels.py --n 10 30 50
"""
import argparse, json, os, sys
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vlm_openness_pilot as P  # noqa: E402
import vlm_label_full as F  # noqa: E402
from train_anchor_edit import subset_rollouts  # noqa: E402

MODEL = "qwen3.8-max"
OUT = P.DATA / "visual_labels_subset"


def calibrate(s_sub, prior_q):
    lab = np.interp((rankdata(s_sub) - 0.5) / len(s_sub), np.linspace(0, 1, 101), prior_q)
    table = {float(v): float(lab[s_sub == v][0]) for v in np.unique(s_sub)}
    vs = np.array(sorted(table)); ls = np.array([table[v] for v in vs])
    return lab, vs, ls


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, nargs="+", required=True); a = ap.parse_args()
    prior_q = np.array(json.load(open(P.PRIOR_FILE))["quantiles"])
    rid_tr, s_tr = F.scores(MODEL, "train"); rid_va, s_va = F.scores(MODEL, "val_seen")
    door = np.array(list(map(str, np.load(P.DATA / "cs230_v1_train.npz", allow_pickle=True)["meta_door"])))
    # self-check: the full set through this code reproduces the labels every full-data model was trained with
    full, _, _ = calibrate(s_tr, prior_q)
    ref = np.load(F.LABEL_DIR / f"direct_quantile_{MODEL}_train.npz", allow_pickle=True)
    assert list(map(str, ref["rollout_id"])) == rid_tr and np.allclose(np.clip(full, 0, 1), ref["label"], atol=1e-6)
    OUT.mkdir(exist_ok=True)
    for n in a.n:
        sel = subset_rollouts(np.array(rid_tr), door, n)
        lab_sub, vs, ls = calibrate(s_tr[sel], prior_q)
        lab_tr = np.interp(s_tr, vs, ls); lab_tr[sel] = lab_sub
        for split, rid, lab in [("train", rid_tr, lab_tr), ("val_seen", rid_va, np.interp(s_va, vs, ls))]:
            f = OUT / f"subset_n{n}_{MODEL}_{split}.npz"
            assert not f.exists(), f"{f} exists; refusing to overwrite"
            np.savez(f, rollout_id=np.array(rid), label=np.clip(lab, 0, 1).astype(np.float32))
        json.dump(dict(model=MODEL, rollouts_per_door=n, demonstrations=int(len(sel)), vlm_scores_used=int(len(sel)),
                       calibration="midrank of the subset's own scores mapped to the requested-openness prior",
                       subset_rollout_ids=[rid_tr[i] for i in sel], score_to_label=dict(zip(map(str, vs), ls.tolist())),
                       max_abs_change_vs_full_calibration_on_subset=float(np.abs(lab_sub - full[sel]).max())),
                  open(OUT / f"subset_n{n}_{MODEL}_table.json", "w"), indent=1)
        print(f"n={n}: {len(sel)} demonstrations, {len(vs)} distinct scores, "
              f"labels differ from the full-set calibration by at most {np.abs(lab_sub - full[sel]).max():.3f} "
              f"(mean {np.abs(lab_sub - full[sel]).mean():.3f})")


if __name__ == "__main__":
    main()
