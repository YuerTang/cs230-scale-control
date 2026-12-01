"""V5 smoke test on a small cs230 NPZ (default: the pilot rows). Not a training run; nothing is saved
except a short JSON report.

    python scripts/robocasa/cs230/smoke_v5.py --npz data/cs230/cs230_v1/pilot_pilot.npz [--steps 300]

Checks: one batch loads; model in/out shapes; loss finite; gradients nonzero; a short overfit on a
tiny subset (8 rows) with the V5 hyper-parameters reduces reconstruction loss.
Uses the real dataset class, model class and training loop (trainer.train_vae) with the V5 config.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "src"))
from quantification_mit.data import split_batch  # noqa: E402
from quantification_mit.data_state import Traj3DStateRankDataset  # noqa: E402
from quantification_mit.model import Conv1DBetaVAE  # noqa: E402
from quantification_mit.trainer import train_vae  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/cs230/cs230_v1/pilot_pilot.npz")
    ap.add_argument("--config", default="configs/robocasa/cs230/v5_synthetic_v1.yaml")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default="outputs/cs230/cs230_v1/smoke_v5.json")
    a = ap.parse_args()
    os.chdir(REPO)
    torch.manual_seed(0)
    cfg = yaml.safe_load(open(a.config))
    keys = cfg["data"]["condition_keys"]
    ds = Traj3DStateRankDataset(a.npz, condition_keys=keys)
    rep = {}
    x, c, y = split_batch(next(iter(DataLoader(ds, batch_size=8, shuffle=False))), None)
    c = next(iter(DataLoader(ds, batch_size=8)))[1]
    rep["batch"] = dict(x=list(x.shape), cond=list(c.shape), label=list(y.shape),
                        label_range=[float(y.min()), float(y.max())])
    m = Conv1DBetaVAE(seq_len=x.shape[1], feature_dim=x.shape[2], latent_dim=cfg["model"]["latent_dim"],
                      beta=cfg["model"]["beta"], condition_dim=c.shape[1])
    st = ds.get_stats()
    m.set_stats(st["mean"], st["std"], st.get("cond_mean"), st.get("cond_std"))
    x_rec, mu, logvar = m(x, c)
    rep["shapes"] = dict(x_rec=list(x_rec.shape), mu=list(mu.shape), ok=list(x_rec.shape) == list(x.shape))
    recon = ((x_rec - x) ** 2).mean()
    kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp())).sum(1).mean()
    loss = recon + cfg["model"]["beta"] * kl
    loss.backward()
    gn = [p.grad.norm().item() for p in m.parameters() if p.grad is not None]
    rep["loss"] = dict(value=float(loss), finite=bool(torch.isfinite(loss)))
    rep["grads"] = dict(n_tensors=len(gn), n_nonzero=int(sum(g > 0 for g in gn)), total_norm=float(np.sqrt(sum(g * g for g in gn))))

    m2 = Conv1DBetaVAE(seq_len=x.shape[1], feature_dim=x.shape[2], latent_dim=cfg["model"]["latent_dim"],
                       beta=cfg["model"]["beta"], condition_dim=c.shape[1])
    m2.set_stats(st["mean"], st["std"], st.get("cond_mean"), st.get("cond_std"))
    tiny = DataLoader(Subset(ds, list(range(min(8, len(ds))))), batch_size=8, shuffle=True)
    hist = []
    t = cfg["train"]
    train_vae(m2, tiny, beta=cfg["model"]["beta"], rank_dim=t["rank_dim"], lambda_rank=t["lambda_rank"],
              lr=t["lr"], epochs=a.steps, alpha=t["alpha"], min_gap=t["min_gap"], grad_clip=t["grad_clip"],
              kl_warmup_frac=t["kl_warmup_frac"], free_bits=t["free_bits"], rank_loss_type=t["rank_loss_type"],
              print_every=10**9, device=torch.device("cpu"), log_fn=hist.append, log_every=10)
    r = [h["train/recon_loss"] for h in hist if "train/recon_loss" in h]
    rep["overfit"] = dict(rows=min(8, len(ds)), epochs=a.steps, recon_first=r[0], recon_last=r[-1],
                          reduced=bool(r[-1] < 0.5 * r[0]), curve=r[:: max(1, len(r) // 10)])
    rep["pass"] = bool(rep["shapes"]["ok"] and rep["loss"]["finite"] and rep["grads"]["n_nonzero"] > 0
                       and rep["overfit"]["reduced"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
