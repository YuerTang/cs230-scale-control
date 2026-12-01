from __future__ import annotations
from typing import Dict, Any, Sequence, Optional

import numpy as np
import torch

def z0_quantile_targets(
    Z_mu: np.ndarray,
    *,
    dim: int = 0,
    qs: Sequence[float] = (0.1, 0.3, 0.5, 0.7, 0.9),
    names: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """
    Compute quantile target values along a latent dimension.

    Args:
        Z_mu: (N, latent_dim) encoder means μ for dataset
        dim: which latent coordinate to compute quantiles on
        qs: quantiles (0..1)
        names: optional custom names (same length as qs)

    Returns:
        dict: {name: target_value}
    """
    z = np.asarray(Z_mu)[:, dim].astype(np.float32)
    vals = np.quantile(z, qs).astype(float)
    if names is None:
        names = [f"q{int(q*100)}" for q in qs]
    assert len(names) == len(vals), "names and qs length mismatch"
    return {name: float(v) for name, v in zip(names, vals)}

def closest_index_to_value_continuous(
    Z_mu: np.ndarray, *, dim: int, target_value: float
) -> int:
    """
    Return index of row in Z_mu whose value at 'dim' is closest to target_value.
    """
    z = np.asarray(Z_mu)[:, dim].astype(np.float32)
    return int(np.argmin(np.abs(z - float(target_value))))

@torch.no_grad()
def build_Z_batch_from_prior(
    latent_dim: int,
    fixed_dim: int,
    n: int,
    z0_value: float,
    rng: Optional[np.random.Generator] = None,
) -> torch.Tensor:
    """
    Sample Z from the standard normal prior N(0,1) and fix Z[:, fixed_dim]=z0_value.

    Unlike build_Z_batch_with_z0_global which samples z1-z31 from the empirical
    encoder distribution, this draws z1-z31 from the prior. This tests whether
    the decoder can produce meaningful trajectories from prior samples, which
    requires the model to actually use the latent dimensions (non-collapsed KL).

    Args:
        latent_dim: number of latent dimensions
        fixed_dim: latent coordinate to fix (e.g. 0 for z0)
        n: number of samples to draw
        z0_value: value to set at 'fixed_dim'
        rng: optional numpy Generator

    Returns:
        torch.Tensor on CPU (float32), shape (n, latent_dim)
    """
    rng = rng or np.random.default_rng(1234)
    Z = rng.standard_normal((n, latent_dim)).astype(np.float32)
    Z[:, fixed_dim] = float(z0_value)
    return torch.from_numpy(Z)


@torch.no_grad()
def build_Z_batch_with_z0_global(
    mu_tr: np.ndarray,
    fixed_dim: int,
    n: int,
    z0_value: float,
    rng: Optional[np.random.Generator] = None,
) -> torch.Tensor:
    """
    Sample Z by picking actual training latents and overwriting Z[:, fixed_dim]=z0_value.

    This samples from the empirical distribution of training latents rather than
    a Gaussian fit, which preserves diversity even when the VAE has posterior
    collapse in some dimensions.

    Args:
        mu_tr: (N, latent_dim) training μ to sample from
        fixed_dim: latent coordinate to fix
        n: number of samples to draw
        z0_value: value to set at 'fixed_dim'
        rng: optional numpy Generator

    Returns:
        torch.Tensor on CPU (float32), shape (n, latent_dim)
    """
    rng = rng or np.random.default_rng(1234)
    mu_tr = np.asarray(mu_tr)
    # Sample n random training latents (with replacement if n > N)
    indices = rng.choice(len(mu_tr), size=n, replace=True)
    Z = mu_tr[indices].copy().astype(np.float32)
    Z[:, fixed_dim] = float(z0_value)
    return torch.from_numpy(Z)

@torch.no_grad()
def decode_to_trajs(
    model,
    Z: torch.Tensor,
    *,
    D: int = 6,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    """
    Decode latent samples to trajectories (B, T, D).

    Handles both model output formats:
    - BetaVAE: returns (B, T*D) flattened
    - Conv1DBetaVAE: returns (B, T, D) already shaped
    """
    Z = Z.to(device)
    model.eval()
    xr = model.decode(Z)

    if xr.ndim == 2:
        # Flattened output from BetaVAE: (B, T*D)
        B, FD = xr.shape
        assert FD % D == 0, f"Decoder output features={FD} not divisible by D={D}"
        T = FD // D
        X = xr.view(B, T, D).detach().cpu().numpy()
    elif xr.ndim == 3:
        # Already shaped output from Conv1DBetaVAE: (B, T, D)
        X = xr.detach().cpu().numpy()
    else:
        raise ValueError(f"Unexpected decoder output shape: {xr.shape}")

    return X

@torch.no_grad()
def prepare_gen_and_anchor_continuous(
    *,
    model,
    Z_tr: np.ndarray,
    Xtr: np.ndarray,
    fixed_dim: int,
    z0_targets: Dict[str, float],
    n_gen_per_target: int = 5,
    D: int = 6,
    device: torch.device = torch.device("cpu"),
    rng_seed: int = 1234,
    sampling_mode: str = "empirical",
) -> Dict[str, Any]:
    """
    For each target z0 value:
      - Generate 'n_gen_per_target' decodes with z0 fixed
      - Pick a 'highlight' ground-truth anchor closest to that z0 (by μ)
      - Also decode reconstruction of that anchor's μ

    Args:
        sampling_mode: How to sample z1..z31 (all dims except fixed_dim).
            "empirical" — sample from training encoder means (default, original).
            "prior" — sample from N(0,1) standard normal prior.

    Returns:
        pack dict with:
          {
            "mode": "continuous",
            "D": D,
            "sampling_mode": sampling_mode,
            "z0_targets": {name: value, ...},
            "Xg": {name: (M,T,D) generated array},
            "idx_hl": {name: int index in dataset},
            "X_hl": {name: (T,D) ground-truth anchor trajectory},
            "Xrec_hl": {name: (T,D) reconstruction of anchor μ},
          }
    """
    if sampling_mode not in ("empirical", "prior"):
        raise ValueError(f"sampling_mode must be 'empirical' or 'prior', got '{sampling_mode}'")

    Z_tr = np.asarray(Z_tr)
    Xtr  = np.asarray(Xtr)
    assert Xtr.ndim == 3 and Xtr.shape[2] == D, f"Xtr must be (N,T,D={D})"

    rng = np.random.default_rng(rng_seed)
    latent_dim = Z_tr.shape[1]

    Xg: Dict[str, np.ndarray] = {}
    idx_hl: Dict[str, int] = {}
    X_hl: Dict[str, np.ndarray] = {}
    Xrec_hl: Dict[str, np.ndarray] = {}

    for name, z0_val in z0_targets.items():
        if sampling_mode == "prior":
            Zb = build_Z_batch_from_prior(latent_dim, fixed_dim, n_gen_per_target, z0_val, rng)
        else:
            Zb = build_Z_batch_with_z0_global(Z_tr, fixed_dim, n_gen_per_target, z0_val, rng)
        Xg[name] = decode_to_trajs(model, Zb, D=D, device=device)  # (M,T,D)

        idx = closest_index_to_value_continuous(Z_tr, dim=fixed_dim, target_value=z0_val)
        idx_hl[name] = idx
        X_hl[name]   = Xtr[idx].copy()  # (T,D)

        Z_idx = torch.as_tensor(Z_tr[idx][None, :], dtype=torch.float32)
        Xrec_hl[name] = decode_to_trajs(model, Z_idx, D=D, device=device)[0]  # (T,D)

    pack = {
        "mode": "continuous",
        "D": D,
        "sampling_mode": sampling_mode,
        "z0_targets": {str(k): float(v) for k, v in z0_targets.items()},
        "Xg": Xg,
        "idx_hl": idx_hl,
        "X_hl": X_hl,
        "Xrec_hl": Xrec_hl,
    }
    return pack

@torch.no_grad()
def prepare_gen_with_ground_truth_z0(
    *,
    model,
    Z_tr: np.ndarray,
    Xtr: np.ndarray,
    fixed_dim: int,
    z0_targets: Dict[str, float],
    n_gen_per_target: int = 8,
    D: int = 6,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """
    Upper bound baseline: use ground truth encoded μ for generation.

    For each quantile target:
      1. Find n_gen_per_target training samples whose μ₀ is closest to target
      2. Use their FULL μ vectors (not just z0) for decoding
      3. This gives the best possible generation since we use actual encoder outputs

    This is essentially reconstruction of real trajectories whose z0 happens to
    match the target quantile, providing an upper bound on generation quality.

    Args:
        model: trained VAE model
        Z_tr: (N, latent_dim) training encoder means μ
        Xtr: (N, T, D) training trajectories
        fixed_dim: which latent dimension is z0 (typically 0)
        z0_targets: {"q10": -1.2, "q50": 0.0, ...} target z0 values
        n_gen_per_target: number of samples per quantile
        D: feature dimension
        device: torch device

    Returns:
        pack dict with same structure as prepare_gen_and_anchor_continuous
    """
    Z_tr = np.asarray(Z_tr)
    Xtr = np.asarray(Xtr)
    N, latent_dim = Z_tr.shape
    assert Xtr.ndim == 3 and Xtr.shape[2] == D, f"Xtr must be (N,T,D={D})"

    Xg: Dict[str, np.ndarray] = {}
    Zg: Dict[str, np.ndarray] = {}
    idx_hl: Dict[str, int] = {}
    X_hl: Dict[str, np.ndarray] = {}
    Xrec_hl: Dict[str, np.ndarray] = {}

    for name, z0_val in z0_targets.items():
        # Find samples with μ₀ closest to target z0 value
        z0_distances = np.abs(Z_tr[:, fixed_dim] - z0_val)
        closest_indices = np.argsort(z0_distances)[:n_gen_per_target]

        # Use their full μ vectors (ground truth)
        Z_batch = Z_tr[closest_indices].astype(np.float32)  # (n_gen, latent_dim)

        # Decode to trajectories
        Z_tensor = torch.from_numpy(Z_batch).to(device)
        Xg[name] = decode_to_trajs(model, Z_tensor, D=D, device=device)  # (n_gen, T, D)
        Zg[name] = Z_batch

        # Primary anchor is the closest one
        idx = closest_indices[0]
        idx_hl[name] = int(idx)
        X_hl[name] = Xtr[idx].copy()  # (T, D)

        # Reconstruction of anchor (same as generated[0] in this case)
        Xrec_hl[name] = Xg[name][0].copy()  # (T, D)

    return {
        "mode": "continuous",
        "D": D,
        "sampling_mode": "ground_truth",
        "z0_targets": {str(k): float(v) for k, v in z0_targets.items()},
        "Xg": Xg,
        "Zg": Zg,
        "idx_hl": idx_hl,
        "X_hl": X_hl,
        "Xrec_hl": Xrec_hl,
    }


