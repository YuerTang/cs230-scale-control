"""Conditional VAE (CVAE) for trajectory generation.

This model conditions on openness explicitly, providing an upper bound baseline
for what generation quality is achievable when the true condition is known.

Architecture matches Conv1DBetaVAE (double conv + batch norm per block,
learned ConvTranspose1d upsampling) with condition injection:
    Encoder: (trajectory ++ condition, expanded per timestep) → (μ, logvar)
    Decoder: (z, condition concatenated before final conv) → trajectory

Unlike the implicit conditioning in Conv1DBetaVAE (where z0 learns to encode
openness via ranking loss), this model receives openness as direct input.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv1DEncoderWithCondition(nn.Module):
    """1D Convolutional encoder matching Conv1DEncoder architecture,
    with condition concatenated to input.

    Architecture per block: Conv1d → BN → ReLU → Conv1d → BN → ReLU → MaxPool1d
    """

    def __init__(self, input_dim: int = 6, condition_dim: int = 1):
        super().__init__()
        self.input_dim = input_dim
        self.condition_dim = condition_dim

        total_input = input_dim + condition_dim

        self.enc1 = nn.Sequential(
            nn.Conv1d(total_input, 32, 3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 32, 3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )
        self.pool1 = nn.MaxPool1d(2)  # 50 -> 25

        self.enc2 = nn.Sequential(
            nn.Conv1d(32, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.pool2 = nn.MaxPool1d(2)  # 25 -> 12

        self.enc3 = nn.Sequential(
            nn.Conv1d(64, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        self.pool3 = nn.MaxPool1d(2)  # 12 -> 6

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_dim) trajectory
            condition: (batch, 1) or (batch,) openness value

        Returns:
            features: (batch, 128, bottleneck_len)
        """
        batch_size, seq_len, _ = x.shape

        if condition.dim() == 1:
            condition = condition.unsqueeze(1)

        # Expand condition to (batch, seq_len, condition_dim)
        condition_expanded = condition.unsqueeze(1).expand(-1, seq_len, -1)

        # Concatenate: (batch, seq_len, input_dim + condition_dim)
        x_cond = torch.cat([x, condition_expanded], dim=2)

        # Conv expects (batch, channels, seq_len)
        x_cond = x_cond.transpose(1, 2)

        x_cond = self.enc1(x_cond)
        x_cond = self.pool1(x_cond)

        x_cond = self.enc2(x_cond)
        x_cond = self.pool2(x_cond)

        x_cond = self.enc3(x_cond)
        x_cond = self.pool3(x_cond)

        return x_cond


class Conv1DDecoderWithCondition(nn.Module):
    """1D Convolutional decoder with condition injected at every upsample stage.

    Condition is concatenated as extra channels before each conv block,
    so the decoder can use kitchen layout and openness info at every resolution.

    Uses learned ConvTranspose1d upsampling + double conv + batch norm per block.
    """

    def __init__(self, output_dim: int = 6, seq_len: int = 50, condition_dim: int = 1):
        super().__init__()
        self.output_dim = output_dim
        self.seq_len = seq_len
        self.condition_dim = condition_dim
        C = condition_dim

        # Upsample: 6 -> 12, condition injected before conv block
        self.up3 = nn.ConvTranspose1d(128, 128, 2, stride=2)
        self.dec3 = nn.Sequential(
            nn.Conv1d(128 + C, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )

        # Upsample: 12 -> 24, condition injected before conv block
        self.up2 = nn.ConvTranspose1d(64, 64, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv1d(64 + C, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 32, 3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )

        # Upsample: 24 -> 48, condition injected before conv block
        self.up1 = nn.ConvTranspose1d(32, 32, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv1d(32 + C, 32, 3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 32, 3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )

        # Final conv: 32 + condition_dim → output_dim
        self.final = nn.Conv1d(32 + C, output_dim, 1)

    def _concat_cond(self, x, condition):
        """Expand condition to match x's temporal length and concatenate."""
        cond_exp = condition.unsqueeze(2).expand(-1, -1, x.shape[2])
        return torch.cat([x, cond_exp], dim=1)

    def forward(self, h: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (batch, 128, bottleneck_len) from fc_decode
            condition: (batch, condition_dim)

        Returns:
            x_rec: (batch, seq_len, output_dim)
        """
        if condition.dim() == 1:
            condition = condition.unsqueeze(1)

        # Stage 3: upsample 6→12, inject condition, conv
        x = self.up3(h)                    # (batch, 128, 12)
        x = self.dec3(self._concat_cond(x, condition))  # (batch, 64, 12)

        # Stage 2: upsample 12→24, inject condition, conv
        x = self.up2(x)                    # (batch, 64, 24)
        x = self.dec2(self._concat_cond(x, condition))  # (batch, 32, 24)

        # Stage 1: upsample 24→48, inject condition, conv
        x = self.up1(x)                    # (batch, 32, 48)
        x = self.dec1(self._concat_cond(x, condition))  # (batch, 32, 48)

        # Interpolate to exact target length if needed
        if x.shape[2] != self.seq_len:
            x = F.interpolate(x, size=self.seq_len, mode="linear", align_corners=False)

        # Final: inject condition, 1x1 conv to output
        x = self.final(self._concat_cond(x, condition))  # (batch, output_dim, seq_len)
        x = x.transpose(1, 2)              # -> (batch, seq_len, output_dim)

        return x


class Conv1DConditionalVAE(nn.Module):
    """Conditional VAE for trajectory generation.

    This model explicitly conditions on openness, serving as an upper bound
    baseline for generation quality. Architecture matches Conv1DBetaVAE
    (double conv + batch norm + learned upsampling) with condition injection.

    Attributes:
        seq_len: Length of trajectories (default: 50)
        feature_dim: Features per timestep (default: 6)
        latent_dim: Latent space dimension (default: 32)
        condition_dim: Condition dimension (default: 1 for scalar openness)
    """

    def __init__(
        self,
        seq_len: int = 50,
        feature_dim: int = 6,
        latent_dim: int = 32,
        condition_dim: int = 1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim

        self.encoder = Conv1DEncoderWithCondition(
            input_dim=feature_dim, condition_dim=condition_dim
        )
        self.decoder = Conv1DDecoderWithCondition(
            output_dim=feature_dim, seq_len=seq_len, condition_dim=condition_dim
        )

        # Bottleneck size: 128 channels * (seq_len // 8)
        self.bottleneck_len = seq_len // 2 // 2 // 2
        self.bottleneck_size = 128 * self.bottleneck_len

        # Latent space projections
        self.fc_mu = nn.Linear(self.bottleneck_size, latent_dim)
        self.fc_logvar = nn.Linear(self.bottleneck_size, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, self.bottleneck_size)

        # Standardization stats (matching Conv1DBetaVAE interface)
        self.register_buffer("feat_mean", torch.zeros(feature_dim))
        self.register_buffer("feat_std", torch.ones(feature_dim))
        # Condition standardization stats
        self.register_buffer("cond_mean", torch.zeros(condition_dim))
        self.register_buffer("cond_std", torch.ones(condition_dim))

    def set_stats(self, mean: torch.Tensor, std: torch.Tensor,
                  cond_mean: torch.Tensor = None, cond_std: torch.Tensor = None):
        """Copy training standardization stats into model buffers."""
        self.feat_mean.copy_(mean.detach())
        self.feat_std.copy_(std.detach())
        if cond_mean is not None:
            self.cond_mean.copy_(cond_mean.detach())
        if cond_std is not None:
            self.cond_std.copy_(cond_std.detach())

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """Convert standardized data back to original scale."""
        return x * self.feat_std.to(x.device) + self.feat_mean.to(x.device)

    def has_stats(self) -> bool:
        """Return True if non-default stats are stored."""
        return not (torch.all(self.feat_mean == 0) and torch.all(self.feat_std == 1))

    def encode(
        self, x: torch.Tensor, condition: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode trajectory + condition to latent distribution."""
        batch_size = x.size(0)

        features = self.encoder(x, condition)  # (batch, 128, bottleneck_len)
        features_flat = features.view(batch_size, -1)

        mu = self.fc_mu(features_flat)
        logvar = self.fc_logvar(features_flat)

        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample z using reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Decode latent + condition to trajectory."""
        batch_size = z.size(0)

        h = self.fc_decode(z)
        h = h.view(batch_size, 128, self.bottleneck_len)

        x_rec = self.decoder(h, condition)

        return x_rec

    def forward(
        self, x: torch.Tensor, condition: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass."""
        mu, logvar = self.encode(x, condition)
        z = self.reparameterize(mu, logvar)
        x_rec = self.decode(z, condition)
        return x_rec, mu, logvar

    def loss_function(
        self,
        x_rec: torch.Tensor,
        x: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute CVAE loss."""
        recon_loss = F.mse_loss(x_rec, x, reduction="mean")
        kld_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        total_loss = recon_loss + kld_loss
        return total_loss, recon_loss, kld_loss

    def generate(
        self, condition: torch.Tensor, n_samples: int = 1, device: torch.device = None
    ) -> torch.Tensor:
        """Generate trajectories for given openness values."""
        if device is None:
            device = next(self.parameters()).device

        if condition.dim() == 1:
            condition = condition.unsqueeze(1)

        batch_size = condition.size(0)

        # Expand condition for multiple samples
        condition_expanded = condition.repeat(n_samples, 1)

        # Sample from prior
        z = torch.randn(batch_size * n_samples, self.latent_dim, device=device)

        # Decode
        with torch.no_grad():
            trajectories = self.decode(z, condition_expanded)

        return trajectories
