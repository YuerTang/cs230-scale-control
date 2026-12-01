"""Unified metric computation for all model types."""

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr


def compute_split_metrics(model, loader, device, conditional=False) -> Dict[str, float]:
    """Compute evaluation metrics for a single data split.

    Args:
        model: The model to evaluate.
        loader: DataLoader yielding either (x, y) [legacy] or
            (x, condition, y_openness) [Traj3DStateRankDataset] batches.
            Split via data.split_batch so both shapes work and the ranking
            label is never confused with condition slot 0.
        device: torch device.
        conditional: Reported for the caller's benefit; whether the model is
            actually called with a condition is decided by its condition_dim,
            since that is what determines whether forward() accepts one.

    Returns:
        Dict with recon_mse, kl_total, n_samples, and optionally
        z0_pearson, z0_spearman, rank_accuracy (if not conditional).
    """
    from ..data import split_batch

    model.eval()
    X_list, cond_list, open_list = [], [], []
    for batch in loader:
        # split_batch, NOT trainer._unpack_batch: the latter clamps the label to
        # [0, 1], which on a legacy state loader pins 71% of the values and would
        # change every correlation this function reports. Metrics use raw labels.
        xb, cb, ob = split_batch(batch, model)
        X_list.append(xb)
        open_list.append(ob)
        if cb is not None:
            cond_list.append(cb)

    X = torch.cat(X_list).to(device).float()
    openness = torch.cat(open_list).cpu().numpy()
    COND = torch.cat(cond_list).to(device).float() if cond_list else None

    with torch.no_grad():
        if COND is not None:
            x_rec, mu, logvar = model(X, COND)
        else:
            x_rec, mu, logvar = model(X)

    recon_mse = F.mse_loss(x_rec, X).item()
    kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    kl_total = kl_per_dim.sum(dim=1).mean().item()

    metrics = {
        "recon_mse": recon_mse,
        "kl_total": kl_total,
        "n_samples": len(openness),
    }

    if not conditional:
        z0 = mu[:, 0].cpu().numpy()
        # openness comes from _unpack_batch's dedicated label channel -- NOT from
        # condition slot 0, which is only openness by coincidence of key ordering
        # and silently becomes e.g. right_handle_x when condition_keys changes.

        p_corr, _ = pearsonr(z0, openness)
        s_corr, _ = spearmanr(z0, openness)
        metrics["z0_pearson"] = float(p_corr)
        metrics["z0_spearman"] = float(s_corr)

        # Pairwise ranking accuracy (sampled for large N)
        n = len(z0)
        if n <= 1000:
            correct = total = 0
            for i in range(n):
                for j in range(i + 1, n):
                    if openness[i] != openness[j]:
                        total += 1
                        if (z0[i] < z0[j]) == (openness[i] < openness[j]):
                            correct += 1
            rank_acc = correct / total if total > 0 else 0.0
        else:
            rng = np.random.RandomState(42)
            idx_i = rng.randint(0, n, size=500_000)
            idx_j = rng.randint(0, n, size=500_000)
            mask = (idx_i != idx_j) & (openness[idx_i] != openness[idx_j])
            idx_i, idx_j = idx_i[mask], idx_j[mask]
            correct = np.sum((z0[idx_i] < z0[idx_j]) == (openness[idx_i] < openness[idx_j]))
            rank_acc = float(correct / len(idx_i)) if len(idx_i) > 0 else 0.0

        metrics["rank_accuracy"] = float(rank_acc)

    return metrics
