"""Quantification-MIT: Policy parameterization through interpretable latent spaces.

This package provides tools for learning compact, smooth, and interpretable
parameterizations of robot policies using variational autoencoders.
"""

from .model import Conv1DBetaVAE, Conv1DEncoder, Conv1DDecoder
from .data import Traj3DDataset, choose_timesteps
from .trainer import train_vae
from .loss import hinge_pairwise_loss_continuous, pairwise_ranking_accuracy

__version__ = "0.1.0"

__all__ = [
    "Conv1DBetaVAE",
    "Conv1DEncoder",
    "Conv1DDecoder",
    "Traj3DDataset",
    "choose_timesteps",
    "train_vae",
    "hinge_pairwise_loss_continuous",
    "pairwise_ranking_accuracy",
]
