# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv1DEncoder(nn.Module):
    """1D Convolutional encoder for sequential data.

    Progressively downsamples the input sequence through convolutional blocks
    with batch normalization. Optionally accepts a state condition vector
    that is expanded per timestep and concatenated to the input.

    Attributes:
        input_dim: Number of input features per timestep.
        condition_dim: Dimension of optional state condition (0 = no condition).
    """

    def __init__(self, input_dim: int = 6, condition_dim: int = 0):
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

    def forward(self, x: torch.Tensor, condition: torch.Tensor = None) -> torch.Tensor:
        """Encode input sequence to bottleneck features.

        Args:
            x: Input tensor of shape (batch, seq_len, features).
            condition: Optional state condition (batch, condition_dim).

        Returns:
            Bottleneck features of shape (batch, 128, seq_len // 8).
        """
        batch_size, seq_len, _ = x.shape

        # x shape: (batch, seq_len, features)
        x = x.transpose(1, 2)  # -> (batch, features, seq_len)

        # Concatenate condition if provided
        if condition is not None:
            if condition.dim() == 1:
                condition = condition.unsqueeze(1)
            # (batch, C) → (batch, C, seq_len)
            cond_exp = condition.unsqueeze(2).expand(-1, -1, seq_len)
            x = torch.cat([x, cond_exp], dim=1)

        x = self.enc1(x)  # (batch, 32, 50)
        x = self.pool1(x)  # (batch, 32, 25)

        x = self.enc2(x)  # (batch, 64, 25)
        x = self.pool2(x)  # (batch, 64, 12)

        x = self.enc3(x)  # (batch, 128, 12)
        x = self.pool3(x)  # (batch, 128, 6)

        return x


class Conv1DDecoder(nn.Module):
    """1D Convolutional decoder for sequential data.

    Progressively upsamples from bottleneck features to reconstruct the
    original sequence. Optionally injects a state condition at every
    upsample stage so the decoder can use spatial info throughout.

    Attributes:
        output_dim: Number of output features per timestep.
        seq_len: Target sequence length for output.
        condition_dim: Dimension of optional state condition (0 = no condition).
    """

    def __init__(self, output_dim: int = 6, seq_len: int = 50, condition_dim: int = 0):
        super().__init__()
        self.output_dim = output_dim
        self.seq_len = seq_len
        self.condition_dim = condition_dim
        C = condition_dim

        # Upsample: 6 -> 12
        self.up3 = nn.ConvTranspose1d(128, 128, 2, stride=2)
        self.dec3 = nn.Sequential(
            nn.Conv1d(128 + C, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )

        # Upsample: 12 -> 24
        self.up2 = nn.ConvTranspose1d(64, 64, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv1d(64 + C, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 32, 3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )

        # Upsample: 24 -> 48
        self.up1 = nn.ConvTranspose1d(32, 32, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv1d(32 + C, 32, 3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 32, 3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )

        self.final = nn.Conv1d(32 + C, output_dim, 1)

    def _concat_cond(self, x, condition):
        """Expand condition to match x's temporal length and concatenate."""
        if condition is None:
            return x
        cond_exp = condition.unsqueeze(2).expand(-1, -1, x.shape[2])
        return torch.cat([x, cond_exp], dim=1)

    def forward(self, x: torch.Tensor, condition: torch.Tensor = None) -> torch.Tensor:
        """Decode bottleneck features to output sequence.

        Args:
            x: Bottleneck tensor of shape (batch, 128, bottleneck_len).
            condition: Optional state condition (batch, condition_dim).

        Returns:
            Reconstructed sequence of shape (batch, seq_len, output_dim).
        """
        if condition is not None and condition.dim() == 1:
            condition = condition.unsqueeze(1)

        x = self.up3(x)                              # (batch, 128, 12)
        x = self.dec3(self._concat_cond(x, condition))  # (batch, 64, 12)

        x = self.up2(x)                              # (batch, 64, 24)
        x = self.dec2(self._concat_cond(x, condition))  # (batch, 32, 24)

        x = self.up1(x)                              # (batch, 32, 48)
        x = self.dec1(self._concat_cond(x, condition))  # (batch, 32, 48)

        # Interpolate to exact target length if needed
        if x.shape[2] != self.seq_len:
            x = F.interpolate(x, size=self.seq_len, mode="linear", align_corners=False)

        x = self.final(self._concat_cond(x, condition))  # (batch, output_dim, seq_len)
        x = x.transpose(1, 2)  # -> (batch, seq_len, output_dim)

        return x


class Conv1DBetaVAE(nn.Module):
    """1D Convolutional Beta-VAE for sequential trajectory data.

    A variational autoencoder using 1D convolutions to process sequential
    data while maintaining proper VAE properties. Optionally accepts state
    conditions (e.g. handle positions) to help the model focus z on
    trajectory variation rather than also encoding spatial layout.

    Attributes:
        seq_len: Length of input/output sequences.
        feature_dim: Number of features per timestep.
        latent_dim: Dimensionality of the latent space.
        beta: Weight for KL divergence term (beta-VAE).
        condition_dim: Dimension of optional state condition (0 = no condition).
    """

    def __init__(
        self,
        seq_len: int = 50,
        feature_dim: int = 6,
        latent_dim: int = 32,
        beta: float = 4.0,
        condition_dim: int = 0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.latent_dim = latent_dim
        self.beta = beta
        self.condition_dim = condition_dim

        self.encoder = Conv1DEncoder(input_dim=feature_dim, condition_dim=condition_dim)
        self.decoder = Conv1DDecoder(output_dim=feature_dim, seq_len=seq_len,
                                     condition_dim=condition_dim)

        self.bottleneck_len = seq_len // 2 // 2 // 2
        self.bottleneck_size = 128 * self.bottleneck_len
        self.fc_mu = nn.Linear(self.bottleneck_size, latent_dim)
        self.fc_logvar = nn.Linear(self.bottleneck_size, latent_dim)

        self.fc_decode = nn.Linear(latent_dim, self.bottleneck_size)

        # Standardization stats (saved in state_dict via register_buffer)
        self.register_buffer("feat_mean", torch.zeros(feature_dim))
        self.register_buffer("feat_std", torch.ones(feature_dim))
        if condition_dim > 0:
            self.register_buffer("cond_mean", torch.zeros(condition_dim))
            self.register_buffer("cond_std", torch.ones(condition_dim))

    def set_stats(self, mean: torch.Tensor, std: torch.Tensor,
                  cond_mean: torch.Tensor = None, cond_std: torch.Tensor = None):
        """Copy training standardization stats into model buffers."""
        self.feat_mean.copy_(mean.detach())
        self.feat_std.copy_(std.detach())
        if cond_mean is not None and self.condition_dim > 0:
            self.cond_mean.copy_(cond_mean.detach())
        if cond_std is not None and self.condition_dim > 0:
            self.cond_std.copy_(cond_std.detach())

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """Convert standardized data back to original scale.

        Handles device mismatches: buffers follow the input tensor's device.
        """
        return x * self.feat_std.to(x.device) + self.feat_mean.to(x.device)

    def has_stats(self) -> bool:
        """Return True if non-default stats are stored (i.e. not identity)."""
        return not (torch.all(self.feat_mean == 0) and torch.all(self.feat_std == 1))

    def encode(self, x: torch.Tensor, condition: torch.Tensor = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode input to latent distribution parameters.

        Args:
            x: Input tensor of shape (batch, seq_len, feature_dim).
            condition: Optional state condition (batch, condition_dim).

        Returns:
            Tuple of (mu, logvar) tensors, each of shape (batch, latent_dim).
        """
        batch_size = x.size(0)

        features = self.encoder(x, condition)  # (batch, 128, bottleneck_len)
        features_flat = features.view(batch_size, -1)

        mu = self.fc_mu(features_flat)
        logvar = self.fc_logvar(features_flat)

        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample from latent distribution using reparameterization trick.

        Args:
            mu: Mean of latent distribution, shape (batch, latent_dim).
            logvar: Log-variance of latent distribution, shape (batch, latent_dim).

        Returns:
            Sampled latent code z of shape (batch, latent_dim).
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, condition: torch.Tensor = None) -> torch.Tensor:
        """Decode latent code to reconstructed sequence.

        Args:
            z: Latent code of shape (batch, latent_dim).
            condition: Optional state condition (batch, condition_dim).

        Returns:
            Reconstructed sequence of shape (batch, seq_len, feature_dim).
        """
        batch_size = z.size(0)

        h = self.fc_decode(z)
        h = h.view(batch_size, 128, self.bottleneck_len)

        x_rec = self.decoder(h, condition)

        return x_rec

    def forward(
        self, x: torch.Tensor, condition: torch.Tensor = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through the VAE.

        Args:
            x: Input tensor of shape (batch, seq_len, feature_dim).
            condition: Optional state condition (batch, condition_dim).

        Returns:
            Tuple of (x_rec, mu, logvar):
                - x_rec: Reconstructed input, shape (batch, seq_len, feature_dim).
                - mu: Latent mean, shape (batch, latent_dim).
                - logvar: Latent log-variance, shape (batch, latent_dim).
        """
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
        """Compute VAE loss (reconstruction + KL divergence).

        Args:
            x_rec: Reconstructed input, shape (batch, seq_len, feature_dim).
            x: Original input, shape (batch, seq_len, feature_dim).
            mu: Latent mean, shape (batch, latent_dim).
            logvar: Latent log-variance, shape (batch, latent_dim).

        Returns:
            Tuple of (total_loss, recon_loss, kld_loss).
        """
        recon_loss = F.mse_loss(x_rec, x, reduction="mean")
        kld_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        total_loss = recon_loss + self.beta * kld_loss
        return total_loss, recon_loss, kld_loss

