import torch
import numpy as np
from typing import Dict
from quantification_mit.data import split_batch

@torch.no_grad()
def reconstruct_dataset(model, loader, device, n_plot: int = 8) -> Dict[str, np.ndarray]:
    """
    Encode then decode the whole dataset.
    Returns:
        dict with keys: 'X', 'X_recon', 'MSE_mean', 'MSE_all'

    Walks the loader ONCE and keeps the conditions, rather than calling
    encode_to_Z and then decoding without them: a condition_dim>0 model injects
    the condition on both sides, so decoding a conditioned z without it raises
    RuntimeError on the decoder's channel count. Reconstruction of a conditional
    model is only meaningful against the same condition it was encoded with.
    """
    model.eval()

    X_list, cond_list = [], []
    for batch in loader:
        xb, cb, _ = split_batch(batch, model)
        X_list.append(xb)
        if cb is not None:
            cond_list.append(cb)
    X = torch.cat(X_list)
    COND = torch.cat(cond_list).to(device).float() if cond_list else None

    X_tensor = X.to(device).float()
    if COND is not None:
        mu, _ = model.encode(X_tensor, COND)
        X_recon = model.decode(mu, COND)
    else:
        mu, _ = model.encode(X_tensor)
        X_recon = model.decode(mu)

    mse = torch.mean((X_tensor - X_recon) ** 2, dim=tuple(range(1, X_tensor.ndim)))
    
    X_np = X.cpu().numpy()
    X_recon_np = X_recon.cpu().numpy()
    MSE_np = mse.cpu().numpy()

    return {
        "X": X_np,
        "X_recon": X_recon_np,
        "MSE_mean": float(MSE_np.mean()),
        "MSE_all": MSE_np,
    }

