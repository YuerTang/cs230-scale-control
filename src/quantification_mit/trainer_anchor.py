"""Training loop for AnchorEditVAE (one-anchor scale editing). Opt-in; trainer.py (V5) is untouched.

Per optimiser step (batch of B queries q, each paired with an anchor a from the SAME door and the SAME split):
  one encoder pass over the UNIQUE rows of [q ; a] (one BatchNorm batch), z ~ q(z | x) by reparameterisation
  L_recon = MSE(D(z, c(.)), x)                        over the unique rows       (V5 self-reconstruction)
  L_KL    = mean_rows sum_{d>=1} max(KL_d, free_bits)  over the unique rows, z0 masked (V5)
  L_rank  = pairwise hinge(mu_0, achieved openness; margin alpha*|dy|) over the unique rows (V5 "pairwise")
  (one decoder pass over [self latents ; edited latents] so BatchNorm sees one mixed batch)
  L_pair  = MSE(D([z_0(q), z_{1:31}(a)], c(a)), x_q)                            (cross-pair edit)
  L = L_recon + beta * L_KL + lambda_rank * L_rank + lambda_pair * L_pair
Baseline hp["direct_condition"] (default off): z[:, 0] is replaced by the row's label y before decoding, so the
decoder is D([y, z_{1:31}], c) and nothing ties the encoder's dim 0 to scale (requires lambda_rank = lambda_pair = 0).
z_0(q) during training = the query's posterior SAMPLE z_q[:, 0] = mu_0(q) + sigma_0(q) * eps (same sampling V5's
reconstruction uses). At evaluation z_0 = g(o*) (calibration on training rows, see eval script). c(.) = the row's
context: pre-pull trajectory context (if traj_ctx_dim > 0) and/or pre-motion image context (TV); for the pair term
it is the ANCHOR's context c(a).
Anchor choice for query q: with prob p_pref the door's preferred anchor (achieved openness closest to 0.5 in that
split, lowest seed on ties; the second-closest if it is q itself), otherwise uniform over the door's other rows.
Validation (deterministic, mu instead of samples; preferred anchor for every query) gives the same four terms;
the best checkpoint is the lowest validation total, checked every `val_every` epochs (V5's rule).
"""
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .loss import hinge_pairwise_loss_continuous, pairwise_ranking_accuracy


class PairData:
    """Device-resident rows of one split. X raw (N,T,D); standardised with the given stats."""

    def __init__(self, X, y, door, seed, V=None, v0=None, mean=None, std=None, device="cpu", pre_mask=None):
        X = torch.as_tensor(X, dtype=torch.float32)
        if mean is None:
            mean = X.mean(dim=(0, 1))
            std = torch.clamp(X.std(dim=(0, 1)), min=1e-8)
        self.mean, self.std = torch.as_tensor(mean).float(), torch.as_tensor(std).float()
        self.X = ((X - self.mean) / self.std).to(device)
        self.y = torch.as_tensor(y, dtype=torch.float32).to(device)
        self.V = None if V is None else torch.as_tensor(V).to(device)          # float16 kept on device
        self.v0 = None if v0 is None else torch.as_tensor(v0).to(device)
        self.n = len(self.y)
        self.pre_mask = None if pre_mask is None else torch.as_tensor(pre_mask, dtype=torch.bool).to(device)
        door = np.asarray(door)
        seed = np.asarray(seed)
        y_np = np.asarray(y, dtype=float)
        self.door_rows = {d: np.where(door == d)[0] for d in np.unique(door)}
        self.door_of = door
        self.pref = {}
        for d, rows in self.door_rows.items():
            assert len(rows) >= 2, f"door {d} has < 2 rows: cannot form pairs"
            order = sorted(rows, key=lambda i: (abs(y_np[i] - 0.5), seed[i]))
            self.pref[d] = order[:2]

    def anchors_for(self, q_idx, rng, p_pref):
        a = np.empty_like(q_idx)
        for t, q in enumerate(q_idx):
            d = self.door_of[q]
            if rng.random() < p_pref:
                a[t] = self.pref[d][1] if self.pref[d][0] == q else self.pref[d][0]
            else:
                rows = self.door_rows[d]
                j = q
                while j == q:
                    j = rows[rng.integers(len(rows))]
                a[t] = j
        assert np.all(a != q_idx) and np.all(self.door_of[a] == self.door_of[q_idx])
        return a

    def batch(self, idx):
        idx_t = torch.as_tensor(idx, device=self.X.device)
        V = None if self.V is None else self.V[idx_t].float()
        v0 = None if self.v0 is None else self.v0[idx_t].float()
        return self.X[idx_t], self.y[idx_t], V, v0

    def mask(self, idx):
        return None if self.pre_mask is None else self.pre_mask[torch.as_tensor(idx, device=self.X.device)]


def kl_terms(mu, logvar, free_bits, rank_dim=0):
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    if free_bits > 0:
        kl = torch.clamp(kl, min=free_bits)
    mask = torch.ones(kl.size(1), device=kl.device)
    mask[rank_dim] = 0.0
    return (kl * mask).sum(1).mean()


def step_losses(model, data, q_idx, a_idx, hp, sample=True):
    """Self terms (recon / KL / rank) on the UNIQUE rows of the batch (no duplicate weighting, one encoder
    BatchNorm batch); pair term on every (q, a). One decoder pass over [self latents; edited latents]."""
    B = len(q_idx)
    uniq, inv = np.unique(np.concatenate([q_idx, a_idx]), return_inverse=True)
    x, y, V, v0 = data.batch(uniq)
    mu, logvar = model.encode(x, V)
    z = model.reparameterize(mu, logvar) if sample else mu
    if hp.get("direct_condition"):
        # direct conditional prediction baseline: the decoder's scale slot is the LABEL itself (no learned z0, no
        # lookup); at evaluation the requested openness is written into the same slot. Encoder dim 0 is unused.
        assert hp["lambda_rank"] == 0 and hp["lambda_pair"] == 0, "direct_condition needs lambda_rank = lambda_pair = 0"
        z = model.edit(z, y)
    c = model.context(v0, x if model.traj_ctx_dim > 0 else None, data.mask(uniq) if model.traj_ctx_dim > 0 else None)
    iq = torch.as_tensor(inv[:B], device=z.device)
    ia = torch.as_tensor(inv[B:], device=z.device)
    z_edit = model.edit(z[ia], z[iq][:, 0])
    c_all = None if c is None else torch.cat([c, c[ia]])
    out = model.decode(torch.cat([z, z_edit]), c_all)
    n = len(uniq)
    recon = F.mse_loss(out[:n], x)
    pair = F.mse_loss(out[n:], x[iq])
    kl = kl_terms(mu, logvar, hp["free_bits"])
    rank = hinge_pairwise_loss_continuous(mu[:, 0], y, alpha=hp["alpha"], min_gap=hp.get("min_gap", 0.0))
    total = recon + hp["beta"] * kl + hp["lambda_rank"] * rank + hp["lambda_pair"] * pair
    with torch.no_grad():
        acc = pairwise_ranking_accuracy(mu[:, 0], y)
    return total, dict(total=total.item(), recon=recon.item(), kl_masked=kl.item(), rank=rank.item(),
                       pair=pair.item(), rank_acc=float(acc), unique_frac=n / (2 * B))


@torch.no_grad()
def validate(model, val, hp, rng_seed=0):
    model.eval()
    q = np.arange(val.n)
    a = val.anchors_for(q, np.random.default_rng(rng_seed), p_pref=1.0)
    out, n = {}, 0
    for s in range(0, val.n, 256):
        _, m = step_losses(model, val, q[s:s + 256], a[s:s + 256], hp, sample=False)
        w = len(q[s:s + 256])
        for k, v in m.items():
            out[k] = out.get(k, 0.0) + v * w
        n += w
    model.train()
    return {k: v / n for k, v in out.items()}


def train(model, train_data, val_data, hp, save_prefix, meta, log_path, device):
    """Returns dict(best_epoch, best_val_total, last_epoch, status, ...). Writes <save_prefix>_{best,last}.pt."""
    torch.manual_seed(hp["seed"])
    rng = np.random.default_rng(hp["seed"])
    # written by the code that actually trains, so evaluation can tell a direct-condition checkpoint from a config
    # key that an older trainer would have ignored
    meta = dict(meta, direct_condition_applied=bool(hp.get("direct_condition")))
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    best, best_epoch, t0 = math.inf, None, time.time()
    logf = open(log_path, "w")                 # one run per log file (no mixing across re-runs)

    def save(tag, epoch, vm):
        torch.save(model.state_dict(), f"{save_prefix}_{tag}.pt")
        json.dump(dict(meta, epoch=epoch, val=vm, saved_as=tag), open(f"{save_prefix}_{tag}.meta.json", "w"), indent=1)

    status = "completed"
    acc = {}
    for epoch in range(1, hp["epochs"] + 1):
        perm = rng.permutation(train_data.n)
        acc = {}
        gmax = 0.0
        nb = 0
        for s in range(0, train_data.n, hp["batch_size"]):
            q = perm[s:s + hp["batch_size"]]
            a = train_data.anchors_for(q, rng, hp["p_pref_anchor"])
            opt.zero_grad(set_to_none=True)
            loss, m = step_losses(model, train_data, q, a, hp)
            if not torch.isfinite(loss):
                status = f"non-finite loss at epoch {epoch}"
                break
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), hp["grad_clip"]))
            if not math.isfinite(gn):
                status = f"non-finite grad norm at epoch {epoch}"
                break
            opt.step()
            gmax = max(gmax, gn)
            nb += 1
            for k, v in m.items():
                acc[k] = acc.get(k, 0.0) + v
        if status != "completed":
            break
        if epoch % hp["val_every"] == 0 or epoch == hp["epochs"] or epoch == 1:
            tm = {k: v / nb for k, v in acc.items()}
            vm = validate(model, val_data, hp)
            rec = dict(epoch=epoch, wall_s=time.time() - t0, grad_norm_max=gmax,
                       **{f"train/{k}": v for k, v in tm.items()}, **{f"val/{k}": v for k, v in vm.items()})
            if vm["total"] < best:
                best, best_epoch = vm["total"], epoch
                save("best", epoch, vm)
                rec["new_best"] = True
            save("last", epoch, vm)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            if epoch % hp["print_every"] == 0 or epoch == 1:
                print(f"ep {epoch:6d} {rec['wall_s']:6.0f}s | train total {tm['total']:.4f} recon {tm['recon']:.4f} "
                      f"pair {tm['pair']:.4f} rank {tm['rank']:.4f} kl {tm['kl_masked']:.3f} | val total {vm['total']:.4f} "
                      f"pair {vm['pair']:.4f} recon {vm['recon']:.4f} acc {vm['rank_acc']:.3f} | best {best:.4f}@{best_epoch}",
                      flush=True)
    logf.close()
    return dict(status=status, best_epoch=best_epoch, best_val_total=best, last_epoch=epoch,
                wall_s=time.time() - t0)
