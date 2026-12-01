"""Model-specific adapters that normalize differences between Beta-VAE and CVAE.

Each adapter handles: model loading, reconstruction, generation, and encoding.
All outputs are in a standardized format consumable by plots, simulation, and explorer.
"""

from collections import OrderedDict

import numpy as np
import torch

from ..data import split_batch


def _inverse_transform_np(X: np.ndarray, stats: dict) -> np.ndarray:
    """De-standardize numpy array using training stats (used by CVAEAdapter)."""
    mean = stats["mean"].numpy() if hasattr(stats["mean"], "numpy") else np.asarray(stats["mean"])
    std = stats["std"].numpy() if hasattr(stats["std"], "numpy") else np.asarray(stats["std"])
    return X * std + mean


def _load_checkpoint(model_path, data_path, device):
    """Shared loading logic: read NPZ shape, load state_dict, infer latent_dim."""
    d = np.load(data_path, allow_pickle=True)
    trajs = d["trajectories"]
    _, T, D = trajs.shape
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    latent_dim = state_dict["fc_mu.weight"].shape[0]
    return T, D, latent_dim, state_dict


def _to_device(model, state_dict, device):
    """Load weights and set eval mode (strict=False for backward compat with old checkpoints)."""
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model


def _denormalize_np(model, arr: np.ndarray) -> np.ndarray:
    """Denormalize numpy array using model buffers."""
    return model.denormalize(torch.from_numpy(arr)).numpy()


class BetaVAEAdapter:
    """Adapter for Conv1DBetaVAE evaluation."""

    model_type = "beta_vae"
    conditional = False

    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls, model_path, data_path, device, train_stats=None):
        from quantification_mit.model import Conv1DBetaVAE

        T, D, latent_dim, state_dict = _load_checkpoint(model_path, data_path, device)
        model = Conv1DBetaVAE(seq_len=T, feature_dim=D, latent_dim=latent_dim, beta=1.0)
        _to_device(model, state_dict, device)

        # Fallback: if old checkpoint lacks stat buffers, set from external stats
        if not model.has_stats() and train_stats is not None:
            model.set_stats(train_stats['mean'], train_stats['std'])

        return cls(model)

    def reconstruct(self, loader, device, n_samples=12):
        """Reconstruct samples and return de-standardized arrays.

        Returns:
            X_gt: (n, T, D) in original space
            X_rec: (n, T, D) in original space
            MSE_all: (n,) per-sample MSE in original space
        """
        from quantification_mit.analysis.reconstruction import reconstruct_dataset

        results = reconstruct_dataset(self.model, loader, device, n_plot=n_samples)
        X_gt = np.asarray(results["X"])
        X_rec = np.asarray(results["X_recon"])

        if X_gt.ndim == 2:
            D = self.model.feature_dim
            N, FD = X_gt.shape
            T = FD // D
            X_gt = X_gt.reshape(N, T, D)
            X_rec = X_rec.reshape(N, T, D)

        X_gt = _denormalize_np(self.model, X_gt)
        X_rec = _denormalize_np(self.model, X_rec)

        MSE_all = np.mean((X_gt - X_rec) ** 2, axis=(1, 2))
        n = min(n_samples, len(X_gt))
        return X_gt[:n], X_rec[:n], MSE_all[:n]

    def generate(self, loader, device, n_gen=8, gen_mode="empirical"):
        """Generate trajectories at 9 z0 quantiles.

        Args:
            gen_mode: "empirical" -- sample z1-z31 from training encodings.
                      "prior" -- sample z1-z31 from N(0,1).

        Returns standardized gen_data dict with de-standardized trajectories.
        """
        from quantification_mit.analysis.encoding import encode_mu_batch
        from quantification_mit.analysis.generation import (
            z0_quantile_targets,
            prepare_gen_and_anchor_continuous,
        )

        D = self.model.feature_dim
        MU_tr, X_tr = encode_mu_batch(loader, self.model, len(loader.dataset), device, D=D)

        from .common import EVAL_QUANTILES
        z0_targets = z0_quantile_targets(MU_tr, dim=0, qs=EVAL_QUANTILES)

        pack = prepare_gen_and_anchor_continuous(
            model=self.model, Z_tr=MU_tr, Xtr=X_tr, fixed_dim=0,
            z0_targets=z0_targets, n_gen_per_target=n_gen, D=D,
            device=device, rng_seed=1234,
            sampling_mode=gen_mode,
        )

        # Build standardized gen_data format
        targets = OrderedDict()
        Xg_out = {}
        X_anchor_out = {}
        idx_anchor_out = {}

        for name, z0_val in pack["z0_targets"].items():
            targets[name] = {
                "value": float(z0_val),
                "label": f"{name} (z0={z0_val:.3f})",
            }

            gen = _denormalize_np(self.model, np.asarray(pack["Xg"][name]))
            anchor = _denormalize_np(self.model, np.asarray(pack["X_hl"][name]))

            Xg_out[name] = gen
            X_anchor_out[name] = anchor
            idx_anchor_out[name] = pack["idx_hl"][name]

        return {
            "targets": targets,
            "Xg": Xg_out,
            "X_anchor": X_anchor_out,
            "idx_anchor": idx_anchor_out,
        }

    def encode_z0(self, loader, device):
        """Encode dataset and return (Z, y) for scatter plots."""
        from quantification_mit.analysis.encoding import encode_to_Z
        return encode_to_Z(self.model, loader, device)


class CVAEAdapter:
    """Adapter for Conv1DConditionalVAE evaluation."""

    model_type = "cvae"
    conditional = True

    def __init__(self, model, train_stats=None):
        self.model = model
        self.train_stats = train_stats

    @classmethod
    def load(cls, model_path, data_path, device, train_stats=None):
        """Load CVAE model.

        Args:
            data_path: Path to training NPZ (used for shape inference and
                       fallback stats if train_stats is None).
            train_stats: Pre-computed training stats. Always pass this when
                         data_path is a val/test split to avoid data leakage.
        """
        from quantification_mit.model_cvae import Conv1DConditionalVAE
        from quantification_mit.data import Traj3DDataset

        T, D, latent_dim, state_dict = _load_checkpoint(model_path, data_path, device)
        model = Conv1DConditionalVAE(seq_len=T, feature_dim=D, latent_dim=latent_dim)
        _to_device(model, state_dict, device)

        if train_stats is None:
            train_stats = Traj3DDataset(data_path).get_stats()
        return cls(model, train_stats)

    def reconstruct(self, loader, device, n_samples=12):
        """Reconstruct samples with conditioning, return de-standardized arrays."""
        self.model.eval()
        X_list, Y_list = [], []
        for batch in loader:
            xb, cb, _ = split_batch(batch, self.model)
            X_list.append(xb)
            Y_list.append(cb)
        X = torch.cat(X_list).to(device).float()
        Y = torch.cat(Y_list).to(device).float()

        with torch.no_grad():
            X_rec, _, _ = self.model(X, Y)

        X_np = X.cpu().numpy()
        X_rec_np = X_rec.cpu().numpy()

        if self.train_stats is not None:
            X_np = _inverse_transform_np(X_np, self.train_stats)
            X_rec_np = _inverse_transform_np(X_rec_np, self.train_stats)

        MSE_all = np.mean((X_np - X_rec_np) ** 2, axis=(1, 2))

        n = min(n_samples, len(X_np))
        return X_np[:n], X_rec_np[:n], MSE_all[:n]

    def generate(self, loader, device, n_gen=8, gen_mode="recode"):
        """Generate trajectories at 9 openness levels.

        Args:
            gen_mode: "recode" -- encode anchor, sample z, decode with target openness.
                      "prior" -- sample z from N(0,1), condition on openness.

        Returns standardized gen_data dict with de-standardized trajectories.
        """
        self.model.eval()

        X_list, Y_list = [], []
        for batch in loader:
            xb, cb, _ = split_batch(batch, self.model)
            X_list.append(xb)
            Y_list.append(cb)
        X_all = torch.cat(X_list).cpu().numpy()
        Y_all = torch.cat(Y_list).cpu().numpy()

        from .common import EVAL_QUANTILES
        openness_levels = OrderedDict(
            (f"o{int(q*100)}", q) for q in EVAL_QUANTILES
        )

        targets = OrderedDict()
        Xg_out = {}
        X_anchor_out = {}
        idx_anchor_out = {}

        for name, target_open in openness_levels.items():
            idx = int(np.argmin(np.abs(Y_all - target_open)))
            idx_anchor_out[name] = idx

            anchor_raw = X_all[idx:idx + 1]
            if self.train_stats is not None:
                anchor_raw = _inverse_transform_np(anchor_raw, self.train_stats)
            X_anchor_out[name] = anchor_raw[0]

            anchor_open = Y_all[idx]
            targets[name] = {
                "value": float(target_open),
                "label": f"{name} (target={target_open:.0%}, anchor={anchor_open:.0%})",
            }

            if gen_mode == "recode":
                anchor_x = torch.from_numpy(X_all[idx:idx + 1]).to(device).float()
                anchor_y = torch.tensor([Y_all[idx]], device=device).float()
                with torch.no_grad():
                    mu, logvar = self.model.encode(anchor_x, anchor_y)
                    std = torch.exp(0.5 * logvar)
                    eps = torch.randn(n_gen, mu.shape[1], device=device)
                    z_samples = mu + eps * std
                    target_cond = torch.full((n_gen,), target_open, device=device)
                    gen = self.model.decode(z_samples, target_cond)
            else:
                cond = torch.tensor([target_open], device=device).float()
                gen = self.model.generate(cond, n_samples=n_gen, device=device)

            gen_np = gen.cpu().numpy()
            if self.train_stats is not None:
                gen_np = _inverse_transform_np(gen_np, self.train_stats)
            Xg_out[name] = gen_np

        return {
            "targets": targets,
            "Xg": Xg_out,
            "X_anchor": X_anchor_out,
            "idx_anchor": idx_anchor_out,
        }


class CVAEStateAdapter:
    """Adapter for state-conditioned Conv1DConditionalVAE (multi-dim conditions)."""

    model_type = "cvae_state"
    conditional = True

    def __init__(self, model, train_stats=None, condition_keys=None):
        self.model = model
        self.train_stats = train_stats
        self.condition_keys = condition_keys or [
            "openness", "left_dessert_pos", "right_dessert_pos", "tray_pos"]

    @classmethod
    def load(cls, model_path, data_path, device, train_stats=None, condition_keys=None):
        from quantification_mit.model_cvae import Conv1DConditionalVAE
        from quantification_mit.data_state import Traj3DStateDataset

        if condition_keys is None:
            condition_keys = [
                "openness", "left_dessert_pos", "right_dessert_pos", "tray_pos"]

        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        latent_dim = state_dict["fc_mu.weight"].shape[0]

        ds = Traj3DStateDataset(data_path, condition_keys=condition_keys)
        T, D = ds.seq_len, ds.feature_dim
        condition_dim = ds.condition_dim

        if train_stats is None:
            train_stats = ds.get_stats()

        model = Conv1DConditionalVAE(
            seq_len=T, feature_dim=D, latent_dim=latent_dim,
            condition_dim=condition_dim,
        )
        _to_device(model, state_dict, device)

        return cls(model, train_stats, condition_keys)

    def reconstruct(self, loader, device, n_samples=12):
        """Reconstruct samples with full condition vectors."""
        self.model.eval()
        X_list, C_list = [], []
        for batch in loader:
            xb, cb, _ = split_batch(batch, self.model)
            X_list.append(xb)
            C_list.append(cb)
        X = torch.cat(X_list).to(device).float()
        C = torch.cat(C_list).to(device).float()

        with torch.no_grad():
            X_rec, _, _ = self.model(X, C)

        X_np = X.cpu().numpy()
        X_rec_np = X_rec.cpu().numpy()

        if self.train_stats is not None:
            X_np = _inverse_transform_np(X_np, self.train_stats)
            X_rec_np = _inverse_transform_np(X_rec_np, self.train_stats)

        MSE_all = np.mean((X_np - X_rec_np) ** 2, axis=(1, 2))
        n = min(n_samples, len(X_np))
        return X_np[:n], X_rec_np[:n], MSE_all[:n]

    def generate(self, loader, device, n_gen=8, gen_mode="recode"):
        """Generate at 9 openness levels using GT anchor's spatial conditions."""
        self.model.eval()

        X_list, C_list, O_list = [], [], []
        for batch in loader:
            xb, cb, ob = split_batch(batch, self.model)
            X_list.append(xb)
            C_list.append(cb)
            O_list.append(ob)
        X_all = torch.cat(X_list).cpu().numpy()
        C_all = torch.cat(C_list).cpu().numpy()  # standardized conditions

        # Raw openness for anchor lookup and display. It comes from the label
        # channel, never from condition[0]: split_batch always supplies a label,
        # so there is no fallback branch, and de-standardizing slot 0 would only
        # be openness when condition_keys[0] == "openness".
        Y_all_raw = torch.cat(O_list).cpu().numpy()

        # Still needed below to re-standardize each target openness into the
        # condition vector.
        cond_mean = self.train_stats.get("cond_mean", None)
        cond_std = self.train_stats.get("cond_std", None)
        cond_mean_np = cond_mean.numpy() if cond_mean is not None else None
        cond_std_np = cond_std.numpy() if cond_std is not None else None

        from .common import EVAL_QUANTILES
        openness_levels = OrderedDict(
            (f"o{int(q*100)}", q) for q in EVAL_QUANTILES
        )

        targets = OrderedDict()
        Xg_out = {}
        X_anchor_out = {}
        idx_anchor_out = {}

        for name, target_open in openness_levels.items():
            idx = int(np.argmin(np.abs(Y_all_raw - target_open)))
            idx_anchor_out[name] = idx

            anchor_raw = X_all[idx:idx + 1]
            if self.train_stats is not None:
                anchor_raw = _inverse_transform_np(anchor_raw, self.train_stats)
            X_anchor_out[name] = anchor_raw[0]

            anchor_open = Y_all_raw[idx]
            targets[name] = {
                "value": float(target_open),
                "label": f"{name} (target={target_open:.0%}, anchor={anchor_open:.0%})",
            }

            # Use GT anchor's standardized conditions, override openness (standardized)
            cond_vec = C_all[idx].copy()
            if cond_mean_np is not None:
                cond_vec[0] = (target_open - cond_mean_np[0]) / cond_std_np[0]
            else:
                cond_vec[0] = target_open
            cond = torch.tensor(cond_vec[None], device=device).float()

            if gen_mode == "recode":
                anchor_x = torch.from_numpy(X_all[idx:idx + 1]).to(device).float()
                anchor_c = torch.from_numpy(C_all[idx:idx + 1]).to(device).float()
                with torch.no_grad():
                    mu, logvar = self.model.encode(anchor_x, anchor_c)
                    std_z = torch.exp(0.5 * logvar)
                    eps = torch.randn(n_gen, mu.shape[1], device=device)
                    z_samples = mu + eps * std_z
                    cond_expanded = cond.expand(n_gen, -1)
                    gen = self.model.decode(z_samples, cond_expanded)
            else:
                gen = self.model.generate(cond, n_samples=n_gen, device=device)

            gen_np = gen.cpu().numpy()
            if self.train_stats is not None:
                gen_np = _inverse_transform_np(gen_np, self.train_stats)
            Xg_out[name] = gen_np

        return {
            "targets": targets,
            "Xg": Xg_out,
            "X_anchor": X_anchor_out,
            "idx_anchor": idx_anchor_out,
        }


class BetaVAEStateAdapter:
    """Adapter for state-conditioned Conv1DBetaVAE (conditions + z0 ranking)."""

    model_type = "beta_vae_state"
    conditional = False  # z0 is supervised by ranking, not conditional generation

    def __init__(self, model, train_stats=None, condition_keys=None, data_path=None):
        self.model = model
        self.train_stats = train_stats
        self.condition_keys = condition_keys or [
            "openness", "left_handle_pos", "right_handle_pos"]
        #: Kept so `generate(donor_policy="same_episode")` can read meta_ep_index.
        self.data_path = data_path

    @classmethod
    def load(cls, model_path, data_path, device, train_stats=None, condition_keys=None):
        from quantification_mit.model import Conv1DBetaVAE
        from quantification_mit.data_state import Traj3DStateDataset

        if condition_keys is None:
            condition_keys = ["openness", "left_handle_pos", "right_handle_pos"]

        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        latent_dim = state_dict["fc_mu.weight"].shape[0]

        ds = Traj3DStateDataset(data_path, condition_keys=condition_keys)
        T, D = ds.seq_len, ds.feature_dim
        condition_dim = ds.condition_dim

        if train_stats is None:
            train_stats = ds.get_stats()

        model = Conv1DBetaVAE(
            seq_len=T, feature_dim=D, latent_dim=latent_dim,
            condition_dim=condition_dim,
        )
        _to_device(model, state_dict, device)

        if not model.has_stats() and train_stats is not None:
            model.set_stats(train_stats['mean'], train_stats['std'],
                            train_stats.get('cond_mean'), train_stats.get('cond_std'))

        return cls(model, train_stats, condition_keys, data_path=data_path)

    def reconstruct(self, loader, device, n_samples=12):
        self.model.eval()
        X_list, C_list = [], []
        for batch in loader:
            xb, cb, _ = split_batch(batch, self.model)
            X_list.append(xb)
            C_list.append(cb)
        X = torch.cat(X_list).to(device).float()
        C = torch.cat(C_list).to(device).float()

        with torch.no_grad():
            X_rec, _, _ = self.model(X, C)

        X_np = _denormalize_np(self.model, X.cpu().numpy())
        X_rec_np = _denormalize_np(self.model, X_rec.cpu().numpy())

        MSE_all = np.mean((X_np - X_rec_np) ** 2, axis=(1, 2))
        n = min(n_samples, len(X_np))
        return X_np[:n], X_rec_np[:n], MSE_all[:n]

    def encode_z0(self, loader, device):
        """Encode with conditions, return (Z_mu, raw_openness) for scatter."""
        self.model.eval()
        mu_list, open_list = [], []

        for batch in loader:
            xb, cb, ob = split_batch(batch, self.model)
            xb = xb.to(device).float()
            cb_d = cb.to(device).float()
            with torch.no_grad():
                mu, _ = self.model.encode(xb, cb_d)
            mu_list.append(mu.cpu().numpy())

            # Openness comes from the LABEL channel, never from condition[0].
            # split_batch always supplies a label, so there is no fallback:
            # de-standardizing slot 0 is only openness when
            # condition_keys[0] == "openness", and otherwise this would plot z0
            # against e.g. the handle's x coordinate.
            open_list.append(ob.cpu().numpy())

        Z = np.vstack(mu_list)
        y = np.concatenate(open_list)
        return Z, y

    def generate(self, loader, device, n_gen=8, gen_mode="empirical",
                 donor_policy="any"):
        """Generate at each z0 quantile, using the anchor row's condition.

        DONOR POLICY -- what supplies z1..z31.
        In "empirical" mode only z0 is set to the target; the other 31 latent
        dims are copied from some OTHER training row (the "donor"), which is what
        keeps the generated motion realistic instead of a prior sample.

        Which donor, though, is not a detail. Positions in this dataset are
        ABSOLUTE WORLD coordinates, and the 21 fridge episodes sit in different
        kitchens -- a median 2.85 m apart, up to 4.79 m. Meanwhile replay resets
        to the ANCHOR's episode. So with a donor from a different episode, the
        decoder is blending one room's geometry into another room's replay.

          "any"           -- uniform over all training rows. What this code has
                             always done, and the default, so nothing changes
                             unless asked.
          "same_episode"  -- donors restricted to the anchor's own episode. This
                             is "option B" from the cross-kitchen investigation:
                             the cheap test of whether the donor is the dominant
                             failure term, before paying for handle-relative
                             coordinates. Needs meta_ep_index in the NPZ.

        Returns the same dict either way, plus `donor_policy` for the record.
        """
        self.model.eval()

        X_list, C_list, mu_list = [], [], []
        for batch in loader:
            xb, cb, _ = split_batch(batch, self.model)
            xb_d = xb.to(device).float()
            cb_d = cb.to(device).float()
            X_list.append(xb)
            C_list.append(cb)
            with torch.no_grad():
                mu, _ = self.model.encode(xb_d, cb_d)
            mu_list.append(mu.cpu())

        X_all = torch.cat(X_list).numpy()
        C_all = torch.cat(C_list).numpy()
        MU_all = torch.cat(mu_list).numpy()

        z0_vals = MU_all[:, 0]
        from .common import EVAL_QUANTILES
        qs = list(EVAL_QUANTILES)
        z0_targets = np.quantile(z0_vals, qs)

        # Episode id per row -- only needed for donor_policy="same_episode".
        ep_index = None
        if donor_policy == "same_episode":
            if self.data_path is None:
                raise ValueError(
                    "donor_policy='same_episode' needs the training NPZ, but this "
                    "adapter was built without data_path")
            _d = np.load(self.data_path, allow_pickle=True)
            if "meta_ep_index" not in _d.files:
                raise ValueError(
                    f"donor_policy='same_episode' needs 'meta_ep_index' in "
                    f"{self.data_path}; found {list(_d.files)}")
            ep_index = _d["meta_ep_index"]
            if len(ep_index) != len(MU_all):
                raise ValueError(
                    f"meta_ep_index has {len(ep_index)} rows but the loader "
                    f"yielded {len(MU_all)} -- they must be the same split")
        elif donor_policy != "any":
            raise ValueError(f"unknown donor_policy {donor_policy!r}")

        targets = OrderedDict()
        Xg_out = {}
        X_anchor_out = {}
        idx_anchor_out = {}
        donor_eps_out = {}

        for i, (q, z0_tgt) in enumerate(zip(qs, z0_targets)):
            name = f"q{int(q * 100)}"

            idx = int(np.argmin(np.abs(z0_vals - z0_tgt)))
            idx_anchor_out[name] = idx

            anchor_raw = _denormalize_np(self.model, X_all[idx:idx + 1])
            X_anchor_out[name] = anchor_raw[0]

            targets[name] = {
                "value": float(z0_tgt),
                "label": f"{name} (z0={z0_tgt:.3f})",
            }

            rng = np.random.RandomState(1234 + i)
            if gen_mode == "empirical":
                if ep_index is None:
                    pool = np.arange(len(MU_all))
                else:
                    # Same kitchen the replay will reset to.
                    pool = np.flatnonzero(ep_index == ep_index[idx])
                donor_idxs = pool[rng.choice(len(pool), size=n_gen, replace=True)]
                donor_eps_out[name] = (
                    sorted({int(e) for e in ep_index[donor_idxs]})
                    if ep_index is not None else None)
                z_samples = MU_all[donor_idxs].copy()
                z_samples[:, 0] = z0_tgt
            else:
                z_samples = rng.randn(n_gen, MU_all.shape[1]).astype(np.float32)
                z_samples[:, 0] = z0_tgt

            z_tensor = torch.from_numpy(z_samples).to(device).float()
            cond_tensor = torch.from_numpy(
                np.tile(C_all[idx], (n_gen, 1))
            ).to(device).float()

            with torch.no_grad():
                gen = self.model.decode(z_tensor, cond_tensor)

            gen_np = _denormalize_np(self.model, gen.cpu().numpy())
            Xg_out[name] = gen_np

        return {
            "targets": targets,
            "Xg": Xg_out,
            "X_anchor": X_anchor_out,
            "idx_anchor": idx_anchor_out,
            "donor_policy": donor_policy,
            "donor_episodes": donor_eps_out,
        }
