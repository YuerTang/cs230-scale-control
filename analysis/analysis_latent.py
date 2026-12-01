"""Offline latent / decoder analysis of trajectory-only checkpoints (no simulation). Diagnostic: uses simulator openness.

    python analysis/analysis_latent.py OUT.json name=ckpt [name=ckpt ...]

Per checkpoint, on the held-out seen-validation rows (training doors, rollouts not trained on) unless stated:
  z0            Pearson with openness: pooled (train, val), per door (val), and how much of z0's variance a single
                pooled line explains vs one line per door (do doors share one scale mapping?)
  recon         self-reconstruction error by phase (pre-pull / pull): position cm, rotation rad, gripper sign errors
  cross         cross-reconstruction: decode [z0(query), z1..31(anchor)] with the anchor's context, compare with the
                query (preferred anchor of the same door), same phases; grasp-point error = position at the last
                pre-pull sample
  intervene     decoder sensitivity, on the door's preferred validation anchor: move z0 from the 10th to the 90th
                percentile of training z0 vs replace z1..31 by another row's (same door / other door); reported as
                position change (cm) at the last sample and at the grasp sample
  z0_extra      does z0 carry anything besides openness? R^2 gain when predicting per-door-centred z0 from openness
                alone vs openness + grasp position (3) + native length (training rows, per-door centred)
Channel layout of a row: [x, y, z, rx, ry, rz, gripper] in the robot base frame; positions in metres.
"""
import json
import sys

import numpy as np

sys.path.insert(0, "scripts/robocasa/cs230")
from eval_anchor_edit import AnchorModel  # noqa: E402
from train_anchor_edit import pre_pull_mask  # noqa: E402


def r2(A, y):
    A = np.c_[A, np.ones(len(A))]
    w = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(1 - ((A @ w - y) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))


def centre(v, door):
    v = np.array(v, dtype=float)
    for d in np.unique(door):
        v[door == d] -= v[door == d].mean(0)
    return v


def phase_err(P, X, pre):
    """P, X raw (N, T, 7); pre (N, T) bool. Mean over rows of the per-phase mean error."""
    pos = np.linalg.norm(P[..., :3] - X[..., :3], axis=-1) * 100
    rot = np.linalg.norm(P[..., 3:6] - X[..., 3:6], axis=-1)
    grip = (np.sign(P[..., 6]) != np.sign(X[..., 6])).astype(float)
    out = {}
    for nm, m in (("pre_pull", pre), ("pull", ~pre)):
        w = m / m.sum(1, keepdims=True)
        out[nm] = dict(pos_cm=float((pos * w).sum(1).mean()), rot_rad=float((rot * w).sum(1).mean()),
                       gripper_sign_err=float((grip * w).sum(1).mean()))
    return out


def main():
    out_path, specs = sys.argv[1], sys.argv[2:]
    tr = np.load("data/cs230/cs230_v1/cs230_v1_train.npz", allow_pickle=True)
    va = np.load("data/cs230/cs230_v1/cs230_v1_val_seen.npz", allow_pickle=True)
    Xt, Xv = tr["trajectories"].astype(np.float64), va["trajectories"].astype(np.float64)
    yt, yv = tr["openness"].astype(float), va["openness"].astype(float)
    dt, dv = np.array(list(map(str, tr["meta_door"]))), np.array(list(map(str, va["meta_door"])))
    Lt, Lv = tr["meta_prefix_len"], va["meta_prefix_len"]
    out = {}
    for spec in specs:
        name, ck = spec.split("=", 1)
        M = AnchorModel(ck, None)
        assert not M.vision
        enc = lambda X: np.concatenate([M.encode(X[s:s + 256]) for s in range(0, len(X), 256)])  # noqa: E731
        mt, mv = enc(Xt), enc(Xv)
        pre_v = pre_pull_mask(Lv, M.pull_start, Xv.shape[1], M.mask_rule)
        pre_t = pre_pull_mask(Lt, M.pull_start, Xt.shape[1], M.mask_rule)
        g_v = pre_v.sum(1) - 1                           # index of the last pre-pull sample = grasp sample
        g_t = pre_t.sum(1) - 1
        dec = lambda z, i: M.decode(z, None, Xv[i:i + 1], int(Lv[i]))[0]  # noqa: E731
        res = {}
        # ---- z0 vs openness
        per_door = [float(np.corrcoef(mv[dv == d, 0], yv[dv == d])[0, 1]) for d in np.unique(dv)]
        pooled = r2(yt[:, None], mt[:, 0])
        doorwise = 1 - sum(((mt[dt == d, 0] - np.polyval(np.polyfit(yt[dt == d], mt[dt == d, 0], 1), yt[dt == d])) ** 2).sum()
                           for d in np.unique(dt)) / ((mt[:, 0] - mt[:, 0].mean()) ** 2).sum()
        res["z0"] = dict(pearson_train=float(np.corrcoef(mt[:, 0], yt)[0, 1]), pearson_val=float(np.corrcoef(mv[:, 0], yv)[0, 1]),
                         per_door_val_min=min(per_door, key=abs), per_door_val_median=float(np.median(per_door)),
                         n_doors_negative=int(sum(r < 0 for r in per_door)), n_doors=len(per_door),
                         r2_one_line_all_doors=pooled, r2_one_line_per_door=float(doorwise), z0_std_train=float(mt[:, 0].std()))
        # ---- self reconstruction by phase
        P = np.stack([dec(mv[i:i + 1], i) for i in range(len(Xv))])
        res["recon"] = phase_err(P, Xv, pre_v)
        # ---- cross reconstruction (preferred anchor of the same door: openness nearest 0.5, not the query)
        Pc, gerr = [], []
        anchors = {}
        for d in np.unique(dv):
            rows = np.where(dv == d)[0]
            anchors[d] = sorted(rows, key=lambda i: (abs(yv[i] - 0.5), int(va["meta_seed"][i])))[:2]
        for q in range(len(Xv)):
            a = anchors[dv[q]][1] if anchors[dv[q]][0] == q else anchors[dv[q]][0]
            z = mv[a:a + 1].copy()
            z[0, 0] = mv[q, 0]
            p = dec(z, a)
            Pc.append(p)
            gerr.append(np.linalg.norm(p[g_v[q], :3] - Xv[q, g_v[q], :3]) * 100)
        res["cross"] = phase_err(np.stack(Pc), Xv, pre_v)
        res["cross"]["grasp_point_err_cm_median"] = float(np.median(gerr))
        res["cross"]["grasp_point_err_cm_p90"] = float(np.quantile(gerr, 0.9))
        # ---- intervention on each door's preferred anchor
        lo, hi = np.quantile(mt[:, 0], [0.1, 0.9])
        rng = np.random.default_rng(0)
        iv = dict(z0_end=[], z0_grasp=[], same_end=[], same_grasp=[], other_end=[], other_grasp=[])
        for d in np.unique(dv):
            a = anchors[d][0]
            za, zb = mv[a:a + 1].copy(), mv[a:a + 1].copy()
            za[0, 0], zb[0, 0] = lo, hi
            pa, pb = dec(za, a), dec(zb, a)
            iv["z0_end"].append(np.linalg.norm(pa[-1, :3] - pb[-1, :3]) * 100)
            iv["z0_grasp"].append(np.linalg.norm(pa[g_v[a], :3] - pb[g_v[a], :3]) * 100)
            base = dec(mv[a:a + 1], a)
            for key, pool in (("same", np.where((dv == d) & (np.arange(len(dv)) != a))[0]), ("other", np.where(dv != d)[0])):
                for j in rng.choice(pool, size=5, replace=False):
                    z = mv[a:a + 1].copy()
                    z[0, 1:] = mv[j, 1:]
                    p = dec(z, a)
                    iv[key + "_end"].append(np.linalg.norm(p[-1, :3] - base[-1, :3]) * 100)
                    iv[key + "_grasp"].append(np.linalg.norm(p[g_v[a], :3] - base[g_v[a], :3]) * 100)
        res["intervene_cm"] = {k: float(np.mean(v)) for k, v in iv.items()}
        # ---- what else is in z0 (training rows, per-door centred)
        grasp = np.stack([Xt[i, g_t[i], :3] for i in range(len(Xt))])
        z0c, yc = centre(mt[:, 0], dt), centre(yt, dt)
        extra = np.c_[yc, centre(grasp, dt), centre(Lt, dt)]
        res["z0_extra"] = dict(r2_openness=r2(yc[:, None], z0c), r2_openness_grasp_length=r2(extra, z0c),
                               grasp_spread_within_door_cm=float(np.linalg.norm(centre(grasp, dt), axis=1).mean() * 100))
        res["meta"] = dict(ckpt=ck, lambda_rank=M.meta["hp"]["lambda_rank"], lambda_pair=M.meta["hp"]["lambda_pair"],
                           seed=M.meta["hp"]["seed"], labels=M.meta.get("label_source"))
        out[name] = res
        print(name, json.dumps(res["z0"]), json.dumps(res["intervene_cm"]), flush=True)
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
