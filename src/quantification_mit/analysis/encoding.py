import numpy as np
import torch
from torch.utils.data import DataLoader
from typing import Tuple


@torch.no_grad()
def encode_to_Z(model, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Return (Z, openness) where Z are encoder means μ.

    `openness` is the ranking label, never the condition vector -- callers plot
    it as an openness axis, so handing back a (N, C) condition (as the old
    2-tuple unpack did for state datasets) would silently mislabel that axis.

    The condition is forwarded to model.encode when the model has one. Omitting
    it is not an option: Conv1DEncoder concatenates the condition onto the input
    channels, so a condition_dim>0 model raises RuntimeError on a bare encode().
    """
    from quantification_mit.data import split_batch

    model.eval()
    Mus, Ys = [], []
    for batch in loader:
        xb, cb, ob = split_batch(batch, model)
        xb = xb.to(device).float()
        cb = cb.to(device).float() if cb is not None else None
        mu, logvar = model.encode(xb, cb) if cb is not None else model.encode(xb)
        Mus.append(mu.detach().cpu().numpy())
        Ys.append(np.asarray(ob))
    return np.vstack(Mus), np.concatenate(Ys)


@torch.no_grad()
def encode_mu_batch(loader: DataLoader, model, N: int, device: torch.device, D: int = 6):
    """Grab first N samples' μ and inputs reshaped to (N, T, D)."""
    from quantification_mit.data import split_batch

    model.eval()
    mu_list, X_list, seen = [], [], 0
    for batch in loader:
        xb, cb, _ = split_batch(batch, model)
        xb = xb.to(device).float()
        cb = cb.to(device).float() if cb is not None else None
        mu, _ = model.encode(xb, cb) if cb is not None else model.encode(xb)

        # Handle both MLP (B, T*D) and Conv1D (B, T, D) inputs
        if xb.ndim == 2:
            B, F = xb.shape
            assert F % D == 0, f"input features {F} not divisible by D={D}"
            T = F // D
            X_reshaped = xb.view(B, T, D)
        else:
            B, T, _ = xb.shape
            X_reshaped = xb

        mu_list.append(mu.detach().cpu())
        X_list.append(X_reshaped.detach().cpu())
        seen += B
        if seen >= N:
            break
    MU = torch.cat(mu_list, 0)[:N]
    X = torch.cat(X_list, 0)[:N]
    return MU.numpy(), X.numpy()

def normalize_latent(z: np.ndarray) -> np.ndarray:
    """Min-max normalize latent values to [0, 1]."""
    z_min, z_max = z.min(), z.max()
    if z_max - z_min < 1e-8:
        return np.zeros_like(z)
    return (z - z_min) / (z_max - z_min)


