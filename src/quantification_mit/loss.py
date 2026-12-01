import torch
import torch.nn.functional as F

def hinge_pairwise_loss_continuous(
    z0: torch.Tensor,         
    y:  torch.Tensor,    
    alpha: float = 1.0,    
    min_gap: float = 0.0        
) -> torch.Tensor:
    """
    L = mean_{(i,j): y_i > y_j} max(0, alpha*|y_i - y_j| - (z_i - z_j))
    Returns 0 if no comparable pairs exist.
    """
    assert z0.dim() == 1 and y.dim() == 1 and z0.size(0) == y.size(0)
    B = z0.size(0)
    if B < 2:
        return z0.new_tensor(0.0)

    diff_z = z0[:, None] - z0[None, :]   
    diff_y = y[:,  None] - y[None,  :]   

    mask = diff_y > 0                
    if not mask.any():
        return z0.new_tensor(0.0)

    gaps = diff_y[mask].abs()           
    if min_gap > 0.0:
        gaps = torch.clamp(gaps, min=min_gap)

    margins = alpha * gaps
    viol = (margins - diff_z[mask]).clamp_min(0.0)
    return viol.mean()

def hinge_pairwise_loss_constant_margin(
    z0: torch.Tensor,
    y:  torch.Tensor,
    margin: float = 1.0,
) -> torch.Tensor:
    """
    L = mean_{(i,j): y_i > y_j} max(0, margin - (z_i - z_j))
    Same pair selection as hinge_pairwise_loss_continuous but with a fixed
    margin instead of alpha * |y_i - y_j|.  Only the ordering of y matters.
    """
    assert z0.dim() == 1 and y.dim() == 1 and z0.size(0) == y.size(0)
    B = z0.size(0)
    if B < 2:
        return z0.new_tensor(0.0)

    diff_z = z0[:, None] - z0[None, :]
    diff_y = y[:,  None] - y[None,  :]

    mask = diff_y > 0
    if not mask.any():
        return z0.new_tensor(0.0)

    viol = (margin - diff_z[mask]).clamp_min(0.0)
    return viol.mean()


def bradley_terry_pairwise_loss(z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
    """
    L = -mean log sigmoid(z_i - z_j)

    Each element (z_i[k], z_j[k]) is a pair where item i is preferred over j.
    From Christiano et al. 2017 (RLHF preference loss).
    """
    assert z_i.dim() == 1 and z_j.dim() == 1 and z_i.size(0) == z_j.size(0)
    if z_i.size(0) == 0:
        return z_i.new_tensor(0.0)
    return -F.logsigmoid(z_i - z_j).mean()


def pairwise_ranking_accuracy(z0: torch.Tensor, y: torch.Tensor) -> float:
    """
    Fraction of correctly ordered pairs (i,j) where y_i > y_j implies z0_i > z0_j.
    Returns 1.0 if no valid pairs exist (degenerate batch).
    """
    B = z0.size(0)
    if B < 2:
        return 1.0
    diff_z = z0[:, None] - z0[None, :]
    diff_y = y[:,  None] - y[None,  :]
    mask = diff_y > 0
    total = int(mask.sum().item())
    if total == 0:
        return 1.0
    correct = int((diff_z[mask] > 0).sum().item())
    return correct / total
