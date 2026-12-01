"""Raw (unclamped, unmasked) KL per latent dimension + z0 diagnostics for a cs230 V5 checkpoint.

    python scripts/robocasa/cs230/latent_kl.py --ckpt <best.pt> --run v5_synthetic_v1

Why: the logged train/val `kl_masked` clamps every per-sample, per-dim KL at free_bits (0.05) and
masks out z0 (the ranked dim), so its value 1.55 = 31 x 0.05 only says z1..z31 are at/below the
floor and says nothing about z0. Here, per split (train, val_seen, test_seen, unseen_val = R066):
  KL_d = mean over rows of 0.5 (mu_d^2 + sigma_d^2 - 1 - log sigma_d^2)   (encoder posterior vs N(0,1))
  frac_above_free_bits_d, std of mu_d across rows (active-unit statistic), the clamped+masked value
  the trainer would log (reproduces 1.55), z0 quantiles / per-door spread, and Pearson / Spearman of
  z0 = mu_0 with achieved openness (pooled and within each door).
Encoder only (no simulation). Never reads the unseen-test door. Output: eval/<run>/latent_kl.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../src"))
sys.path.insert(0, os.path.dirname(__file__))
from quantification_mit.envs.robocasa.cs230 import config as C  # noqa: E402


def spearman(a, b):
    from scipy.stats import rankdata   # average ranks for ties
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def main():
    import torch

    from eval_ladder import load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=C.DEFAULT_CONFIG)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--free-bits", type=float, default=0.05)
    a = ap.parse_args()
    cfg = C.load(a.config)
    m, meta = load_model(a.ckpt, cfg)
    fm, fs, cm, cs = (getattr(m, k).numpy() for k in ("feat_mean", "feat_std", "cond_mean", "cond_std"))
    out = dict(ckpt=a.ckpt, free_bits=a.free_bits, rank_dim=0, splits={})
    for split in ("train", "val_seen", "test_seen", "unseen_val"):
        z = np.load(os.path.join(cfg["v5"]["data_dir"], f"{cfg['version']}_{split}.npz"), allow_pickle=True)
        doors = np.array(list(map(str, z["meta_door"])))
        assert not (set(doors) & set(cfg["_split"]["unseen_test"]))
        X = (z["trajectories"].astype(np.float64) - fm) / fs
        Cc = (z["right_handle_pos_base"].astype(np.float64) - cm) / cs
        with torch.no_grad():
            mu, lv = m.encode(torch.from_numpy(X.astype(np.float32)), torch.from_numpy(Cc.astype(np.float32)))
        mu, lv = mu.numpy().astype(np.float64), lv.numpy().astype(np.float64)
        kl = 0.5 * (mu ** 2 + np.exp(lv) - 1 - lv)                         # (N, D) raw
        clamped = np.maximum(kl, a.free_bits)
        clamped[:, 0] = 0
        y = z["openness"].astype(float)
        z0 = mu[:, 0]
        within = {}
        for d in sorted(set(doors)):
            s = doors == d
            within[d] = dict(n=int(s.sum()), pearson=float(np.corrcoef(z0[s], y[s])[0, 1]) if s.sum() > 2 else None,
                             spearman=spearman(z0[s], y[s]) if s.sum() > 2 else None,
                             z0_min=float(z0[s].min()), z0_max=float(z0[s].max()),
                             y_min=float(y[s].min()), y_max=float(y[s].max()))
        wp = [v["pearson"] for v in within.values() if v["pearson"] is not None]
        # linear fit of openness on z0 (train-defined slope reported per split for reference)
        A = np.vstack([z0, np.ones_like(z0)]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ coef
        out["splits"][split] = dict(
            n=int(len(y)), doors=len(within),
            kl_raw_per_dim=kl.mean(0).tolist(), kl_raw_total=float(kl.sum(1).mean()),
            kl_raw_z0=float(kl[:, 0].mean()), kl_raw_rest_total=float(kl[:, 1:].sum(1).mean()),
            frac_above_free_bits_per_dim=(kl > a.free_bits).mean(0).tolist(),
            mu_std_per_dim=mu.std(0).tolist(), sigma_mean_per_dim=np.exp(0.5 * lv).mean(0).tolist(),
            trainer_kl_masked_reproduced=float(clamped.sum(1).mean()),   # eval-mode BN, i.e. the val-style logged value
            z0=dict(mean=float(z0.mean()), std=float(z0.std()), min=float(z0.min()), max=float(z0.max()),
                    q=dict(zip(("p05", "p25", "p50", "p75", "p95"), np.percentile(z0, [5, 25, 50, 75, 95]).round(4).tolist())),
                    sigma0_mean=float(np.exp(0.5 * lv[:, 0]).mean()),
                    pearson_vs_achieved=float(np.corrcoef(z0, y)[0, 1]), spearman_vs_achieved=spearman(z0, y),
                    within_door_pearson_mean=float(np.mean(wp)) if wp else None,
                    within_door_pearson_min=float(np.min(wp)) if wp else None,
                    linfit_openness_on_z0=dict(slope=float(coef[0]), intercept=float(coef[1]),
                                               resid_rmse=float(np.sqrt((res ** 2).mean()))),
                    per_door=within,
                    scatter=dict(z0=np.round(z0, 4).tolist(), achieved=np.round(y, 4).tolist(), door=doors.tolist())))
        s = out["splits"][split]
        top = np.argsort(-kl.mean(0))[:4]
        print(f"{split:10s} n={s['n']:4d} rawKL z0 {s['kl_raw_z0']:.3f}, z1..31 total {s['kl_raw_rest_total']:.4f} "
              f"(max dim {kl[:, 1:].mean(0).max():.4f}); trainer-style clamped {s['trainer_kl_masked_reproduced']:.3f}; "
              f"top dims {top.tolist()}; mu std z0 {mu[:, 0].std():.3f} others max {mu[:, 1:].std(0).max():.4f}; "
              f"z0~open r {s['z0']['pearson_vs_achieved']:.4f} rho {s['z0']['spearman_vs_achieved']:.4f} "
              f"within-door r mean {s['z0']['within_door_pearson_mean']:.4f} min {s['z0']['within_door_pearson_min']:.4f}")
    p = os.path.join(cfg["paths"]["out_dir"], "eval", a.run, "latent_kl.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(C.jsonable(out), open(p, "w"))
    print("wrote", p)


if __name__ == "__main__":
    main()
