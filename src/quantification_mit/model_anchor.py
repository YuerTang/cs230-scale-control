"""Anchor-edit VAE for one-anchor scale editing (CS230 fridge-door study). Opt-in; V5 (model.Conv1DBetaVAE) is
untouched.

Reuses the V5 Conv1DEncoder / Conv1DDecoder, fc_mu / fc_logvar / fc_decode layout and latent size, so arm T is
V5's network minus the privileged handle-position condition.

Arms
  T  (vis_dim = 0): encoder input = trajectory x (B, 50, 7); decoder unconditioned.
  TV (vis_dim > 0): encoder input = [x_k ; P(V_k)] per step, P: vis_dim -> vis_proj (Linear + LayerNorm), where V_k is
                    the frozen visual feature of the frame synchronised with sample k. Decoder context
                    c = MLP(v0) from the PRE-MOTION frame (closed door), fed through the decoder's existing
                    per-stage condition concatenation (the repo's convention; not FiLM).

Symmetric anchor context (traj_ctx_dim > 0, both arms): c_traj = masked-mean of a small 1-D conv over the anchor's
PRE-PULL samples only (approach + grasp; the door has not moved, openness <= 0.002), so it carries where the handle
is but none of the anchor's opening scale. Arm TV concatenates its pre-motion image context: c = [c_traj ; c_img].
Neither context passes through the KL bottleneck, so both arms have the same deterministic door channel and the
only difference is vision.

Scale isolation: `decode(z, c)` takes only the latent and the anchor context. There is no target-openness argument
anywhere in this module; the requested openness can reach the decoder only as z[:, 0] (set by the caller to g(o*)).
"""
import torch
import torch.nn as nn

from .model import Conv1DDecoder, Conv1DEncoder


class AnchorEditVAE(nn.Module):
    def __init__(self, seq_len=50, feature_dim=7, latent_dim=32, beta=4.0, vis_dim=0, vis_proj=32, ctx_dim=16,
                 traj_ctx_dim=0):
        super().__init__()
        self.seq_len, self.feature_dim, self.latent_dim, self.beta = seq_len, feature_dim, latent_dim, beta
        self.vis_dim, self.vis_proj_dim = vis_dim, (vis_proj if vis_dim > 0 else 0)
        self.ctx_dim = ctx_dim if vis_dim > 0 else 0
        self.traj_ctx_dim = traj_ctx_dim
        self.encoder = Conv1DEncoder(input_dim=feature_dim + self.vis_proj_dim, condition_dim=0)
        self.decoder = Conv1DDecoder(output_dim=feature_dim, seq_len=seq_len,
                                     condition_dim=self.ctx_dim + self.traj_ctx_dim)
        if traj_ctx_dim > 0:
            self.traj_ctx_conv = nn.Sequential(nn.Conv1d(feature_dim, 32, 3, padding=1), nn.GELU(),
                                               nn.Conv1d(32, 32, 3, padding=1), nn.GELU())
            self.traj_ctx_out = nn.Linear(32, traj_ctx_dim)
        self.bottleneck_len = seq_len // 2 // 2 // 2
        self.bottleneck_size = 128 * self.bottleneck_len
        self.fc_mu = nn.Linear(self.bottleneck_size, latent_dim)
        self.fc_logvar = nn.Linear(self.bottleneck_size, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, self.bottleneck_size)
        if vis_dim > 0:
            self.vis_proj = nn.Sequential(nn.Linear(vis_dim, vis_proj), nn.LayerNorm(vis_proj))
            self.ctx_net = nn.Sequential(nn.Linear(vis_dim, 64), nn.GELU(), nn.Linear(64, ctx_dim))
        self.register_buffer("feat_mean", torch.zeros(feature_dim))
        self.register_buffer("feat_std", torch.ones(feature_dim))

    @property
    def uses_vision(self):
        return self.vis_dim > 0

    def set_stats(self, mean, std):
        self.feat_mean.copy_(torch.as_tensor(mean, dtype=self.feat_mean.dtype))
        self.feat_std.copy_(torch.as_tensor(std, dtype=self.feat_std.dtype))

    def encode(self, x, V=None):
        """x: (B, T, feature_dim) standardised trajectory; V: (B, T, vis_dim) synchronised frame features (TV)."""
        if self.uses_vision:
            assert V is not None and V.shape[:2] == x.shape[:2], (None if V is None else V.shape, x.shape)
            x = torch.cat([x, self.vis_proj(V)], dim=-1)
        else:
            assert V is None, "arm T must not receive visual features"
        h = self.encoder(x, None).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def context(self, v0=None, x=None, pre_mask=None):
        """Anchor context for the decoder.
        v0: (B, vis_dim) pre-motion frame feature (TV only).
        x: (B, T, feature_dim) standardised anchor trajectory and pre_mask: (B, T) bool, True for pre-pull samples
        (used iff traj_ctx_dim > 0). Returns None when the model has no context."""
        parts = []
        if self.traj_ctx_dim > 0:
            assert x is not None and pre_mask is not None and bool(pre_mask.any(1).all()), "trajectory context needs pre-pull samples"
            h = self.traj_ctx_conv((x * pre_mask.unsqueeze(-1)).transpose(1, 2))      # zeros outside the pre-pull span
            m = pre_mask.unsqueeze(1).float()
            parts.append(self.traj_ctx_out((h * m).sum(2) / m.sum(2)))
        if self.uses_vision:
            assert v0 is not None
            parts.append(self.ctx_net(v0))
        else:
            assert v0 is None, "arm T must not receive a visual context"
        return torch.cat(parts, dim=1) if parts else None

    def decode(self, z, c=None):
        """z: (B, latent_dim); c: (B, ctx_dim) anchor context or None. No other inputs by design."""
        h = self.fc_decode(z).view(z.size(0), 128, self.bottleneck_len)
        return self.decoder(h, c)

    @staticmethod
    def reparameterize(mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    @staticmethod
    def edit(z_anchor, z0_new):
        """z_edit = [z0_new, z_anchor[:, 1:]] -- the ONLY place the scale code is swapped in."""
        return torch.cat([z0_new.reshape(-1, 1).to(z_anchor), z_anchor[:, 1:]], dim=1)
