"""Latent diagnostics for AnchorEditVAE checkpoints (T / TV): does the anchor's own openness leak into z1..z31?

    python scripts/robocasa/cs230/probe_latents.py --run anchor_edit_v1 \
        --model T=models/cs230/anchor_edit_v1/anchor_edit_T_v1_best.pt --model TV=...

Per model, encoder means mu on train rows (fit) and val_seen rows (score), seen doors only:
  * ridge regression achieved_openness ~ mu[:, 1:32] (alpha chosen by 5-fold CV on train rows); R^2 on val rows.
    High R^2 => z1..z31 carry the anchor's scale, which the z0 edit leaves in place.
  * same for mu[:, 0] alone (Pearson, R^2 of a linear fit) as the reference.
  * raw (unclamped) KL per dim, mean posterior sigma of z0.
Output: eval/<run>/latent_probe.json
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(__file__))
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def main():
    import torch
    from sklearn.linear_model import RidgeCV

    from eval_anchor_edit import AnchorModel
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", action="append", required=True)
    a = ap.parse_args()
    os.chdir(REPO)
    cfg = C.load(a.config)
    vd = cfg["v5"]["data_dir"]
    out = {}
    for spec in a.model:
        name, ckpt = spec.split("=", 1)
        M = AnchorModel(ckpt, cfg)
        res = {}
        for split in ("train", "val_seen"):
            z = np.load(os.path.join(vd, f"{cfg['version']}_{split}.npz"), allow_pickle=True)
            V = None
            if M.vision:
                f = np.load(os.path.join(vd, "frames", f"{cfg['version']}_{split}_resnet18.npz"), allow_pickle=True)
                assert list(map(str, f["rollout_id"])) == list(map(str, z["meta_rollout_id"]))
                V = f["V"].astype(np.float32)
            X = z["trajectories"].astype(np.float64)
            mus, lvs = [], []
            with torch.no_grad():
                for s in range(0, len(X), 256):
                    xs = torch.from_numpy(((X[s:s + 256] - M.fm) / M.fs).astype(np.float32))
                    mu, lv = M.m.encode(xs, None if V is None else torch.from_numpy(V[s:s + 256]))
                    mus.append(mu.numpy())
                    lvs.append(lv.numpy())
            res[split] = (np.concatenate(mus), np.concatenate(lvs), z["openness"].astype(float))
        (mu_tr, lv_tr, y_tr), (mu_va, lv_va, y_va) = res["train"], res["val_seen"]
        rest = RidgeCV(alphas=np.logspace(-3, 3, 13), cv=5).fit(mu_tr[:, 1:], y_tr)
        z0f = np.polyfit(mu_tr[:, 0], y_tr, 1)
        kl = 0.5 * (mu_tr ** 2 + np.exp(lv_tr) - 1 - lv_tr)
        out[name] = dict(
            ckpt=ckpt, arm=M.meta["arm"],
            z_rest_ridge_r2_val=r2(y_va, rest.predict(mu_va[:, 1:])), z_rest_ridge_alpha=float(rest.alpha_),
            z0_linear_r2_val=r2(y_va, np.polyval(z0f, mu_va[:, 0])),
            z0_pearson_val=float(np.corrcoef(mu_va[:, 0], y_va)[0, 1]),
            z0_pearson_train=float(np.corrcoef(mu_tr[:, 0], y_tr)[0, 1]),
            sigma0_mean_train=float(np.exp(0.5 * lv_tr[:, 0]).mean()),
            z0_range_train=[float(mu_tr[:, 0].min()), float(mu_tr[:, 0].max())],
            kl_raw_per_dim_train=kl.mean(0).round(4).tolist(), kl_raw_z0=float(kl[:, 0].mean()),
            kl_raw_rest_total=float(kl[:, 1:].sum(1).mean()), n_active_rest_dims=int((kl[:, 1:].mean(0) > 0.05).sum()))
        # swap test (no simulation): per training door, anchors a_lo (achieved ~0.1) and a_hi (~0.9). Distance between
        # the two decoded END grip-site positions (base frame), same context c(a_lo), for
        #   (i) z0 fixed at g(0.5), z1..31 from a_lo vs a_hi      -> effect of the anchor's z1..31 ("leak")
        #   (ii) z1..31 from a_lo, z0 = g(0.1) vs g(0.9)          -> effect of the scale edit
        ztr = np.load(os.path.join(vd, f"{cfg['version']}_train.npz"), allow_pickle=True)
        door = np.array(list(map(str, ztr["meta_door"])))
        Vtr = None
        if M.vision:
            ftr = np.load(os.path.join(vd, "frames", f"{cfg['version']}_train_resnet18.npz"), allow_pickle=True)
            Vtr, v0tr = ftr["V"].astype(np.float32), ftr["v0"].astype(np.float32)
        g = lambda t: float(np.median(mu_tr[np.abs(y_tr - t) <= 0.05, 0]))   # noqa: E731
        disp = lambda row: float(np.linalg.norm(row[-1, :3] - row[0, :3]))   # noqa: E731
        leak, edit = [], []
        for d in sorted(set(door)):
            rows = np.where(door == d)[0]
            lo = rows[np.argmin(np.abs(y_tr[rows] - 0.1))]
            hi = rows[np.argmin(np.abs(y_tr[rows] - 0.9))]
            dec = lambda zz: M.decode(zz, None if not M.vision else v0tr[lo:lo + 1],          # noqa: E731
                                      ztr["trajectories"][lo:lo + 1].astype(np.float64), int(ztr["meta_prefix_len"][lo]))[0]
            zl, zh = mu_tr[lo:lo + 1].copy(), mu_tr[hi:hi + 1].copy()
            a1, a2 = zl.copy(), zh.copy()
            a1[0, 0] = a2[0, 0] = g(0.5)
            leak.append(float(np.linalg.norm(dec(a2)[-1, :3] - dec(a1)[-1, :3])))
            e1, e2 = zl.copy(), zl.copy()
            e1[0, 0], e2[0, 0] = g(0.1), g(0.9)
            edit.append(float(np.linalg.norm(dec(e2)[-1, :3] - dec(e1)[-1, :3])))
        out[name].update(swap_leak_disp_m=float(np.mean(leak)), swap_edit_disp_m=float(np.mean(edit)),
                         swap_leak_over_edit=float(np.mean(leak) / np.mean(edit)))
        o = out[name]
        print(f"{name:3s} swap test: z1..31(a_hi) vs (a_lo) at fixed z0 moves the decoded end point {100 * o['swap_leak_disp_m']:.2f} cm; "
              f"z0 0.1->0.9 moves it {100 * o['swap_edit_disp_m']:.1f} cm (ratio {o['swap_leak_over_edit']:+.2f})")
        print(f"{name:3s} z1..31 -> openness ridge R2(val) {o['z_rest_ridge_r2_val']:+.3f} | z0 R2(val) {o['z0_linear_r2_val']:.3f} "
              f"r {o['z0_pearson_val']:.4f} | raw KL z0 {o['kl_raw_z0']:.2f}, rest {o['kl_raw_rest_total']:.2f} "
              f"({o['n_active_rest_dims']} dims > 0.05) | sigma0 {o['sigma0_mean_train']:.3f}")
    od = os.path.join(cfg["paths"]["out_dir"], "eval", a.run)
    os.makedirs(od, exist_ok=True)
    json.dump(C.jsonable(out), open(os.path.join(od, "latent_probe.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
