"""Unified training loop for all VAE architectures (BetaVAE, Conv1DBetaVAE).

Supports optional pairwise ranking loss for interpretable latent dimensions.

Three rank_loss_type modes:
  "pairwise"  — Pure pairwise hinge loss on GT scalar labels (y).
                Margin = alpha * |y_i - y_j|. Requires ground-truth openness.
                (Legacy alias: "proportional")
  "winrate"   — Pairwise hinge loss on VLM-derived win-rate scores used as
                scalar labels. Same loss math as "pairwise" but labels come
                from VLM win rates instead of GT. (Placeholder — not yet wired)
  "bt"        — Bradley-Terry preference loss on pre-computed VLM pair indices.
                L = -mean log sigmoid(z_i - z_j). Pairs loaded from pair_path.
                Optional phase-2 transition to hinge loss with snapshotted z0.
                (Legacy alias: "bt_direct")
"""

from pathlib import Path

import torch
import torch.nn.functional as F
import torch.optim as optim
from typing import Optional, Callable, Dict

from .checkpoint import save_checkpoint
from .data import split_batch
from .loss import (
    hinge_pairwise_loss_continuous,
    hinge_pairwise_loss_constant_margin,
    bradley_terry_pairwise_loss,
    pairwise_ranking_accuracy,
)

import numpy as np

# Canonical names and legacy aliases
_LOSS_TYPE_ALIASES = {
    "pairwise": "pairwise",
    "proportional": "pairwise",    # legacy
    "constant": "pairwise",        # legacy (constant-margin variant)
    "winrate": "winrate",
    "bt": "bt",
    "bt_direct": "bt",             # legacy
}


def _normalize_loss_type(raw: str) -> str:
    """Map raw rank_loss_type string to canonical name."""
    canonical = _LOSS_TYPE_ALIASES.get(raw)
    if canonical is None:
        raise ValueError(
            f"Unknown rank_loss_type '{raw}'. "
            f"Valid: {list(_LOSS_TYPE_ALIASES.keys())}")
    return canonical


def _unpack_batch(batch, model, device):
    """Training-loop view of a batch: (x, condition, y_openness), on `device`.

    Thin wrapper over data.split_batch -- see that function for which dataset
    shape means what. This adds the two things only the training loop wants:
    the device move, and `.clamp(0, 1)` on the label.

    The clamp stays HERE and not in split_batch on purpose. On the 3-tuple path
    it is a no-op (openness is already raw and in range). On the legacy 2-tuple
    state path it is destructive -- the value is standardized, so clamping pins
    71% of labels to 0.0/1.0 and kills ~30% of usable ranking pairs -- but it is
    kept so existing training results stay reproducible BIT-FOR-BIT. The metric
    paths call split_batch directly and so are not affected by it.
    """
    x, cond, y_open = split_batch(batch, model)
    return (x.to(device).float(),
            cond.to(device).float() if cond is not None else None,
            y_open.to(device).float().clamp(0.0, 1.0))


def _eval_val_loss(model, val_dataloader, beta_current, rank_dim, lambda_rank,
                   alpha, min_gap, use_mu, device, free_bits=0.0,
                   rank_loss_type="proportional"):
    """Compute validation loss without gradient tracking."""
    model.eval()
    total_loss = 0.0
    total_recon = 0.0
    total_kl = 0.0
    total_rank = 0.0
    total_rank_acc = 0.0
    total_samples = 0
    with torch.no_grad():
        for batch in val_dataloader:
            x, condition, y_openness = _unpack_batch(batch, model, device)
            batch_size = x.size(0)

            x_rec, mu, logvar = model(x, condition)
            recon_loss = F.mse_loss(x_rec, x, reduction="mean")

            kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
            if free_bits > 0:
                kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
            kl_mask = torch.ones(kl_per_dim.size(1), device=device)
            if rank_dim < kl_per_dim.size(1):
                kl_mask[rank_dim] = 0.0
            kl_masked = (kl_per_dim * kl_mask).sum(dim=1).mean()

            if lambda_rank > 0 and rank_dim < mu.size(1):
                z_rank = mu[:, rank_dim] if use_mu else (
                    mu[:, rank_dim] + torch.randn_like(mu[:, rank_dim])
                    * torch.exp(0.5 * logvar[:, rank_dim]))
                _norm = _normalize_loss_type(rank_loss_type)
                if _norm == "bt":
                    rank_loss = hinge_pairwise_loss_constant_margin(
                        z_rank, y_openness, margin=alpha)
                else:
                    rank_loss = hinge_pairwise_loss_continuous(
                        z_rank, y_openness, alpha=alpha, min_gap=min_gap)
                rank_acc = pairwise_ranking_accuracy(z_rank, y_openness)
            else:
                rank_loss = torch.tensor(0.0, device=device)
                rank_acc = 0.0

            loss = recon_loss + beta_current * kl_masked + lambda_rank * rank_loss
            total_loss += loss.item() * batch_size
            total_recon += recon_loss.item() * batch_size
            total_kl += kl_masked.item() * batch_size
            total_rank += rank_loss.item() * batch_size
            total_rank_acc += rank_acc * batch_size
            total_samples += batch_size

    if total_samples == 0:
        return {"loss": 0.0, "recon": 0.0, "kl": 0.0, "rank": 0.0, "rank_acc": 0.0}
    return {
        "loss": total_loss / total_samples,
        "recon": total_recon / total_samples,
        "kl": total_kl / total_samples,
        "rank": total_rank / total_samples,
        "rank_acc": total_rank_acc / total_samples,
    }


def compute_eval_metrics(model, dataloader, device):
    """Compute evaluation metrics on a data split for wandb.summary.

    Returns dict with recon_mse, kl_total, z0_pearson, z0_spearman,
    rank_accuracy, n_samples.

    This is a thin wrapper around evaluation.metrics.compute_split_metrics
    kept for backward compatibility with existing callers.
    """
    from .evaluation.metrics import compute_split_metrics
    return compute_split_metrics(model, dataloader, device, conditional=False)


def train_vae(
    model,
    dataloader,
    beta: float = 4.0,
    rank_dim: int = 0,
    lambda_rank: float = 1.0,
    lr: float = 1e-3,
    epochs: int = 1000,
    alpha: float = 1.0,
    min_gap: float = 0.0,
    use_mu: bool = True,
    grad_clip: float = 0.0,
    kl_warmup_frac: float = 0.1,
    free_bits: float = 0.0,
    rank_loss_type: str = "proportional",
    print_every: int = 500,
    device: Optional[torch.device] = None,
    log_fn: Optional[Callable[[Dict], None]] = None,
    log_every: int = 1,
    val_dataloader=None,
    save_dir: Optional[str] = None,
    save_name: Optional[str] = None,
    val_every: int = 500,
    periodic_eval_fn: Optional[Callable[[object, int], None]] = None,
    eval_plot_every: int = 5000,
    eval_video_every: int = 20000,
    # --- bt_direct mode: direct VLM pair training ---
    pair_indices: Optional[np.ndarray] = None,
    all_trajectories: Optional[torch.Tensor] = None,
    all_conditions: Optional[torch.Tensor] = None,
    bt_pairs_per_step: int = 64,
    bt_phase2_epoch: int = 0,
    # True: recon batch + BT winners + losers share ONE forward pass, so BatchNorm
    # sees one mixed batch (train/eval stats agree). False = legacy separate passes.
    bt_joint_forward: bool = False,
    # --- checkpoint metadata (see checkpoint.py) ---
    meta=None,
):
    """Training loop for VAE models with optional ranking loss.

    Works with both BetaVAE (flattened input) and Conv1DBetaVAE (sequential
    input). The model just needs to implement forward(x) -> (x_rec, mu, logvar).

    Args:
        model: VAE model instance (BetaVAE or Conv1DBetaVAE).
        dataloader: DataLoader yielding (x, y) pairs where x is input data
            and y is the target label (e.g., openness) of shape (batch,).
        beta: Weight for KL divergence term in VAE loss.
        rank_dim: Latent dimension to use for ranking loss.
        lambda_rank: Weight for ranking loss term.
        lr: Learning rate for Adam optimizer.
        epochs: Number of training epochs.
        alpha: Margin parameter for hinge ranking loss.
        min_gap: Minimum label gap for ranking pairs.
        use_mu: If True, use latent mean for ranking; else sample.
        grad_clip: Max gradient norm for clipping (0 to disable).
        kl_warmup_frac: Fraction of epochs for KL warmup.
        free_bits: Minimum KL per dimension (nats). Dimensions with KL below
            this threshold receive zero gradient, preventing KL collapse.
            Set 0.0 to disable (default).
        print_every: Print metrics every N epochs.
        device: Device to train on (auto-detected if None).
        log_fn: Optional callback for logging metrics (e.g., wandb.log).
        log_every: Log metrics to wandb every N epochs. Also always logs on
            new best checkpoint and the final epoch. Set 0 to only log on
            best checkpoint + final epoch. Default 1 (every epoch).
        val_dataloader: Optional validation DataLoader. When provided, tracks
            validation loss and saves best checkpoint.
        save_dir: Directory for saving checkpoints (required if val_dataloader
            is provided).
        save_name: Base name for checkpoint files (without .pt extension).
        val_every: Evaluate on validation set every N epochs.
        periodic_eval_fn: Optional callback(model, epoch, include_video=bool)
            for periodic visual evaluation (reconstruction/generation plots,
            simulation videos). Called every eval_plot_every epochs for plots
            and every eval_video_every epochs for videos.
        eval_plot_every: Generate reconstruction/generation plots every N epochs.
        eval_video_every: Record simulation videos every N epochs.
        meta: Optional CheckpointMeta. When given, a `<name>.meta.json` sidecar
            is written beside EVERY checkpoint this loop saves. It has to be
            passed down here rather than attached by the caller, because
            `scripts/train.py` only saves the FINAL checkpoint -- `_best`,
            `_best_recon` and `_last`, which are the ones actually evaluated,
            are written in this function. With meta=None nothing changes.

    Returns:
        Tuple of (trained_model, best_checkpoint_path or None).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    warmup_epochs = max(1, int(kl_warmup_frac * epochs))

    def beta_t(e: int) -> float:
        return beta * (e / warmup_epochs) if e <= warmup_epochs else beta

    # Best checkpoint tracking
    best_val_loss = float("inf")
    best_val_recon = float("inf")
    best_ckpt_path = None
    best_recon_ckpt_path = None
    if val_dataloader is not None and save_dir is not None and save_name is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        best_ckpt_path = str(Path(save_dir) / f"{save_name}_best.pt")
        best_recon_ckpt_path = str(Path(save_dir) / f"{save_name}_best_recon.pt")
        last_ckpt_path = str(Path(save_dir) / f"{save_name}_last.pt")

    global_step = 0

    # Normalize rank_loss_type to canonical name
    _canonical_loss_type = _normalize_loss_type(rank_loss_type)

    # Two-phase BT training state
    _bt_active_loss_type = _canonical_loss_type  # may switch to "pairwise" at phase2
    _bt_z0_labels = None  # snapshot of z0 values for phase 2

    for epoch in range(1, epochs + 1):
        model.train()

        # --- Phase transition: BT → hinge with snapshotted z0 ---
        if (_canonical_loss_type == "bt" and bt_phase2_epoch > 0
                and epoch == bt_phase2_epoch + 1 and _bt_active_loss_type != "pairwise"):
            print(f"\n{'='*60}")
            print(f"  [PHASE 2] Epoch {epoch}: Snapshotting z0 from encoder...")
            print(f"{'='*60}")
            model.eval()
            all_z0 = []
            # Use dataset.X directly (in order) — NOT the shuffled dataloader
            dataset_X = dataloader.dataset.X
            snap_bs = 256
            with torch.no_grad():
                for i in range(0, len(dataset_X), snap_bs):
                    batch = dataset_X[i:i+snap_bs].to(device).float()
                    _, mu_snap, _ = model(batch)
                    all_z0.append(mu_snap[:, rank_dim].cpu())
            all_z0 = torch.cat(all_z0)  # (N,) in dataset order
            # Normalize to [0, 1] for compatibility with y.clamp(0, 1) in training
            z0_min, z0_max = all_z0.min(), all_z0.max()
            if z0_max > z0_min:
                _bt_z0_labels = (all_z0 - z0_min) / (z0_max - z0_min)
            else:
                _bt_z0_labels = torch.full_like(all_z0, 0.5)
            # Replace dataset labels
            dataloader.dataset.y = _bt_z0_labels
            _bt_active_loss_type = "pairwise"
            print(f"  z0 range: [{z0_min:.3f}, {z0_max:.3f}] → normalized to [0, 1]")
            print(f"  Switching to constant-margin hinge loss for Phase 2")
            print(f"{'='*60}\n")
            model.train()

        beta_current = beta_t(epoch)

        epoch_metrics = {
            "loss": 0.0,
            "recon": 0.0,
            "kld_masked": 0.0,
            "rank": 0.0,
            "rank_acc": 0.0,
        }

        total_samples = 0

        for batch in dataloader:
            x, condition, y_openness = _unpack_batch(batch, model, device)
            batch_size = x.size(0)

            optimizer.zero_grad()

            bt_step = lambda_rank > 0 and _bt_active_loss_type == "bt"
            if bt_step and bt_joint_forward:
                # One forward over [recon batch; winners; losers] so every BatchNorm
                # layer normalizes all rows with the same statistics.
                sel = np.random.randint(0, len(pair_indices), size=bt_pairs_per_step)
                pi = pair_indices[sel]  # (K, 2) — col 0 = winner, col 1 = loser
                idx_i = torch.tensor(pi[:, 0], dtype=torch.long)
                idx_j = torch.tensor(pi[:, 1], dtype=torch.long)
                x_all = torch.cat([x, all_trajectories[idx_i].to(device).float(),
                                   all_trajectories[idx_j].to(device).float()])
                cond_all = None
                if all_conditions is not None and condition is not None:
                    cond_all = torch.cat([condition, all_conditions[idx_i].to(device).float(),
                                          all_conditions[idx_j].to(device).float()])
                x_rec_all, mu_all, logvar_all = model(x_all, cond_all)
                K = bt_pairs_per_step
                x_rec, mu, logvar = (x_rec_all[:batch_size], mu_all[:batch_size],
                                     logvar_all[:batch_size])
                mu_i, mu_j = mu_all[batch_size:batch_size + K], mu_all[batch_size + K:]
                logvar_i = logvar_all[batch_size:batch_size + K]
                logvar_j = logvar_all[batch_size + K:]
            else:
                x_rec, mu, logvar = model(x, condition)

            recon_loss = F.mse_loss(x_rec, x, reduction="mean")

            kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
            if free_bits > 0:
                kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
            kl_mask = torch.ones(kl_per_dim.size(1), device=device)
            if rank_dim < kl_per_dim.size(1):
                kl_mask[rank_dim] = 0.0
            kl_masked = (kl_per_dim * kl_mask).sum(dim=1).mean()

            if lambda_rank > 0 and rank_dim < mu.size(1):
                if _bt_active_loss_type == "bt":
                    # --- BT mode: VLM pair preferences ---
                    # Sample pairs from pre-computed pair list, encode them,
                    # compute BT loss. With bt_joint_forward, mu_i/mu_j/logvar_i/
                    # logvar_j were already computed in the joint forward above.
                    if not bt_joint_forward:
                        n_pairs = len(pair_indices)
                        sel = np.random.randint(0, n_pairs, size=bt_pairs_per_step)
                        pi = pair_indices[sel]  # (K, 2) — col 0 = winner, col 1 = loser
                        idx_i = torch.tensor(pi[:, 0], dtype=torch.long)
                        idx_j = torch.tensor(pi[:, 1], dtype=torch.long)
                        x_i = all_trajectories[idx_i].to(device).float()
                        x_j = all_trajectories[idx_j].to(device).float()
                        if all_conditions is not None:
                            cond_i = all_conditions[idx_i].to(device).float()
                            cond_j = all_conditions[idx_j].to(device).float()
                            _, mu_i, logvar_i = model(x_i, cond_i)
                            _, mu_j, logvar_j = model(x_j, cond_j)
                        else:
                            _, mu_i, logvar_i = model(x_i)
                            _, mu_j, logvar_j = model(x_j)
                    if use_mu:
                        z_i = mu_i[:, rank_dim]
                        z_j = mu_j[:, rank_dim]
                    else:
                        z_i = mu_i[:, rank_dim] + torch.randn_like(
                            mu_i[:, rank_dim]) * torch.exp(0.5 * logvar_i[:, rank_dim])
                        z_j = mu_j[:, rank_dim] + torch.randn_like(
                            mu_j[:, rank_dim]) * torch.exp(0.5 * logvar_j[:, rank_dim])
                    rank_loss = bradley_terry_pairwise_loss(z_i, z_j)
                    with torch.no_grad():
                        rank_acc = (z_i > z_j).float().mean().item()
                else:
                    # --- Pairwise / Winrate mode: scalar label hinge loss ---
                    # "pairwise" uses GT labels, "winrate" uses VLM win-rate
                    # scores — both flow through the same hinge loss.
                    if use_mu:
                        z_rank = mu[:, rank_dim]
                    else:
                        z_rank = mu[:, rank_dim] + torch.randn_like(
                            mu[:, rank_dim]
                        ) * torch.exp(0.5 * logvar[:, rank_dim])

                    rank_loss = hinge_pairwise_loss_continuous(
                        z_rank, y_openness, alpha=alpha, min_gap=min_gap
                    )

                    with torch.no_grad():
                        rank_acc = pairwise_ranking_accuracy(z_rank, y_openness)
            else:
                rank_loss = torch.tensor(0.0, device=device)
                rank_acc = 0.0

            total_loss = recon_loss + beta_current * kl_masked + lambda_rank * rank_loss

            total_loss.backward()

            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

            optimizer.step()

            epoch_metrics["loss"] += total_loss.item() * batch_size
            epoch_metrics["recon"] += recon_loss.item() * batch_size
            epoch_metrics["kld_masked"] += kl_masked.item() * batch_size
            epoch_metrics["rank"] += rank_loss.item() * batch_size
            epoch_metrics["rank_acc"] += rank_acc * batch_size

            total_samples += batch_size
            global_step += 1

        for k in epoch_metrics:
            epoch_metrics[k] /= total_samples

        if epoch % print_every == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}/{epochs} | "
                f"Loss: {epoch_metrics['loss']:.4f} | "
                f"Recon: {epoch_metrics['recon']:.4f} | "
                f"KL_mask: {epoch_metrics['kld_masked']:.4f} | "
                f"Rank: {epoch_metrics['rank']:.4f} | "
                f"Rank_Acc: {epoch_metrics['rank_acc']:.3f} | "
                f"beta: {beta_current:.3f}"
            )

        # --- Validation & checkpoint saving ---
        val_log = {}
        is_new_best = False
        if val_dataloader is not None and (epoch % val_every == 0 or epoch == epochs):
            val_metrics = _eval_val_loss(
                model, val_dataloader, beta_current, rank_dim, lambda_rank,
                alpha, min_gap, use_mu, device, free_bits=free_bits,
                rank_loss_type=rank_loss_type)
            val_log = {
                "val/total_loss": val_metrics["loss"],
                "val/recon_loss": val_metrics["recon"],
                "val/kl_masked": val_metrics["kl"],
                "val/rank_loss": val_metrics["rank"],
                "val/rank_acc": val_metrics["rank_acc"],
            }
            if epoch % print_every == 0 or epoch == epochs:
                print(
                    f"  [VAL] Loss: {val_metrics['loss']:.4f} | "
                    f"Recon: {val_metrics['recon']:.4f} | "
                    f"KL: {val_metrics['kl']:.4f} | "
                    f"Rank: {val_metrics['rank']:.4f} | "
                    f"RankAcc: {val_metrics['rank_acc']:.3f}"
                )
            # Save best checkpoint (total loss)
            if best_ckpt_path is not None and val_metrics["loss"] < best_val_loss:
                is_new_best = True
                best_val_loss = val_metrics["loss"]
                save_checkpoint(model, best_ckpt_path, meta)
                val_log["val/best_loss"] = best_val_loss
                val_log["val/best_epoch"] = epoch
                print(f"  [BEST] New best val loss: {best_val_loss:.4f} (epoch {epoch})")

            # Save best reconstruction checkpoint (recon MSE only)
            if best_recon_ckpt_path is not None and val_metrics["recon"] < best_val_recon:
                best_val_recon = val_metrics["recon"]
                save_checkpoint(model, best_recon_ckpt_path, meta)
                val_log["val/best_recon"] = best_val_recon
                val_log["val/best_recon_epoch"] = epoch
                print(f"  [BEST_RECON] New best val recon: {best_val_recon:.4f} (epoch {epoch})")

            # Save last checkpoint periodically
            if best_ckpt_path is not None:
                save_checkpoint(model, last_ckpt_path, meta)

        # Only log to wandb on: new best checkpoint, final epoch, or every log_every
        should_log = is_new_best or (epoch == epochs) or (log_every > 0 and epoch % log_every == 0)
        if log_fn is not None and should_log:
            log_fn(
                {
                    "train/step": global_step,
                    "train/epoch": epoch,
                    "train/total_loss": epoch_metrics["loss"],
                    "train/recon_loss": epoch_metrics["recon"],
                    "train/kl_masked": epoch_metrics["kld_masked"],
                    "train/rank_loss": epoch_metrics["rank"],
                    "train/rank_acc": epoch_metrics["rank_acc"],
                    "train/beta": beta_current,
                    "train/lr": optimizer.param_groups[0]["lr"],
                    "train/rank_loss_type": _bt_active_loss_type,
                    **val_log,
                }
            )

        # --- Periodic visual evaluation (plots + optional videos) ---
        if periodic_eval_fn is not None:
            do_plots = (epoch % eval_plot_every == 0)
            do_video = (epoch % eval_video_every == 0)
            if do_plots or do_video:
                try:
                    periodic_eval_fn(model, epoch, include_video=do_video)
                except Exception as e:
                    print(f"  [WARN] Periodic eval failed at epoch {epoch}: {e}")

    print("Training complete!")
    if best_ckpt_path is not None:
        print(f"Best val loss: {best_val_loss:.4f}")
        print(f"Best checkpoint: {best_ckpt_path}")
        print(f"Best val recon: {best_val_recon:.4f}")
        print(f"Best recon checkpoint: {best_recon_ckpt_path}")
        print(f"Last checkpoint: {last_ckpt_path}")
    return model, best_ckpt_path
