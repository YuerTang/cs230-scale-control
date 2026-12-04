"""Latent intervention study (decode only, no simulation, no training). Diagnostic: reads simulator openness.

For each final model and each of the 14 seen-door validation anchors (measured openness nearest 0.5), keep z1..31 and
the anchor context fixed and move ONLY z0 from the 10th to the 90th percentile of that model's training z0, in 9 steps.
Reported per model (mean over doors):
  pull_end_cm      how far the last decoded sample moves between the two extremes (the intended effect)
  grasp_cm         how far the decoded grasp sample (last pre-pull sample) moves (unintended)
  prepull_pos_cm   mean position change over all pre-pull samples (unintended)
  prepull_rot_deg  mean orientation change over all pre-pull samples (unintended)
  reversal_cm      largest single grid step (of 8) in which the decoded pull length moves against its overall direction; rho = |Spearman| of pull length vs z0
  monotone         fraction of doors where the decoded end displacement from the anchor's start is monotone in z0
  z0_r2_openness / z0_r2_extra   variance of per-door-centred training z0 explained by openness alone, and the extra
                   variance explained by adding grasp position and native length
  rest_end_cm      end-point change when z1..31 are swapped with another row of the same door, z0 kept (scale leaking
                   into the other coordinates)
    python analysis/intervene.py
"""
import json, sys
import numpy as np
sys.path.insert(0, "scripts/robocasa/cs230"); sys.path.insert(0, "analysis")
from eval_anchor_edit import AnchorModel
from train_anchor_edit import pre_pull_mask
from analysis_latent import r2, centre
OUT = "analysis"
tr = np.load("data/cs230/cs230_v1/cs230_v1_train.npz", allow_pickle=True); va = np.load("data/cs230/cs230_v1/cs230_v1_val_seen.npz", allow_pickle=True)
Xt, Xv = tr["trajectories"].astype(np.float64), va["trajectories"].astype(np.float64)
yt, yv = tr["openness"].astype(float), va["openness"].astype(float)
dt, dv = np.array(list(map(str, tr["meta_door"]))), np.array(list(map(str, va["meta_door"])))
Lt, Lv = tr["meta_prefix_len"], va["meta_prefix_len"]
FAM = {"ranking, VLM labels (ours)": "nopair_visual", "no ranking loss": "nopair_norank", "ranking, measured labels": "nopair_rank"}
res = {}
for fam, stem in FAM.items():
    for seed in (42, 43, 44):
        name = f"{stem}_s{seed}"; M = AnchorModel(f"models/cs230/final_v1/{name}/{name}_last.pt", None)
        enc = lambda X: np.concatenate([M.encode(X[s:s + 256]) for s in range(0, len(X), 256)])
        mt, mv = enc(Xt), enc(Xv)
        pre_v = pre_pull_mask(Lv, M.pull_start, Xv.shape[1], M.mask_rule); pre_t = pre_pull_mask(Lt, M.pull_start, Xt.shape[1], M.mask_rule)
        g_v, g_t = pre_v.sum(1) - 1, pre_t.sum(1) - 1
        dec = lambda z, i: M.decode(z, None, Xv[i:i + 1], int(Lv[i]))[0]
        grid = np.linspace(*np.quantile(mt[:, 0], [0.1, 0.9]), 9)
        rng = np.random.default_rng(0); r = {k: [] for k in ("pull_end_cm", "grasp_cm", "prepull_pos_cm", "prepull_rot_deg", "monotone", "rest_end_cm", "reversal_cm", "rho")}
        for d in np.unique(dv):
            rows = np.where(dv == d)[0]; a = sorted(rows, key=lambda i: (abs(yv[i] - 0.5), int(va["meta_seed"][i])))[0]
            P = []
            for z0 in grid:
                z = mv[a:a + 1].copy(); z[0, 0] = z0; P.append(dec(z, a))
            P = np.stack(P); lo, hi = P[0], P[-1]; m = pre_v[a]
            r["pull_end_cm"].append(np.linalg.norm(hi[-1, :3] - lo[-1, :3]) * 100)
            r["grasp_cm"].append(np.linalg.norm(hi[g_v[a], :3] - lo[g_v[a], :3]) * 100)
            r["prepull_pos_cm"].append(np.linalg.norm(hi[m, :3] - lo[m, :3], axis=1).mean() * 100)
            r["prepull_rot_deg"].append(np.degrees(np.linalg.norm(hi[m, 3:6] - lo[m, 3:6], axis=1).mean()))
            e = np.diff(np.linalg.norm(P[:, -1, :3] - P[:, g_v[a], :3], axis=1))
            r["monotone"].append(float((e > 0).all() or (e < 0).all()))
            sgn = np.sign(e.sum()); r["reversal_cm"].append(float(np.clip(-sgn * e, 0, None).max() * 100))   # largest step against the overall direction
            r["rho"].append(abs(float(__import__("scipy.stats").stats.spearmanr(grid, np.linalg.norm(P[:, -1, :3] - P[:, g_v[a], :3], axis=1))[0])))
            base = dec(mv[a:a + 1], a)
            for j in rng.choice(rows[rows != a], size=5, replace=False):
                z = mv[a:a + 1].copy(); z[0, 1:] = mv[j, 1:]; r["rest_end_cm"].append(np.linalg.norm(dec(z, a)[-1, :3] - base[-1, :3]) * 100)
        out = {k: float(np.mean(v)) for k, v in r.items()}
        grasp = np.stack([Xt[i, g_t[i], :3] for i in range(len(Xt))]); z0c, yc = centre(mt[:, 0], dt), centre(yt, dt)
        out["z0_r2_openness"] = r2(yc[:, None], z0c); out["z0_r2_extra"] = r2(np.c_[yc, centre(grasp, dt), centre(Lt, dt)], z0c) - out["z0_r2_openness"]
        out["z0_pearson_val"] = float(np.corrcoef(mv[:, 0], yv)[0, 1])
        res[name] = dict(family=fam, **out); print(name, {k: round(v, 3) for k, v in out.items()}, flush=True)
json.dump(res, open(f"{OUT}/intervention_EVAL_ONLY.json", "w"), indent=1)
