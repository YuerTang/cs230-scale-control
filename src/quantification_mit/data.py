from typing import Optional
import numpy as np
import torch
from torch.utils.data import Dataset


def choose_timesteps(src: str, dst: str, T: int = 10, action_mode: str = "nearest") -> None:
    """
    Linearly resamples each trajectory to length T.
    """
    d = np.load(src, allow_pickle=True)

    def lin_resample(arr: np.ndarray, T: int) -> np.ndarray:
        Ti, D = arr.shape
        if Ti == 1:
            return np.repeat(arr, T, axis=0).astype(np.float32)
        x = np.arange(Ti, dtype=np.float64)
        xt = np.linspace(0, Ti - 1, T, dtype=np.float64)
        out = np.empty((T, D), dtype=np.float32)
        for j in range(D):
            out[:, j] = np.interp(xt, x, arr[:, j].astype(np.float64))
        return out

    def nn_resample(arr: np.ndarray, T: int) -> np.ndarray:
        Ti = arr.shape[0]
        if Ti == 1:
            return np.repeat(arr, T, axis=0).astype(np.float32)
        idx = np.linspace(0, Ti - 1, T).round().astype(int)
        return arr[idx].astype(np.float32)

    trajs = d["trajectories"]
    assert trajs.dtype == object, f"expect object array for trajectories, got {trajs.dtype}"
    X = np.stack([lin_resample(t, T) for t in trajs], axis=0).astype(np.float32)  # (N, T, D)

    openness = d["openness"] if "openness" in d.files else np.array([], dtype=np.float32)
    actions_resampled = None
    if "actions" in d.files:
        acts = d["actions"]
        assert len(acts) == len(trajs), "actions and trajectories length mismatch"
        if action_mode == "nearest":
            actions_resampled = np.stack([nn_resample(a, T) for a in acts], axis=0).astype(np.float32)
        elif action_mode == "linear":
            actions_resampled = np.stack([lin_resample(a, T) for a in acts], axis=0).astype(np.float32)
        else:
            raise ValueError(f"Unknown action_mode={action_mode!r}")

    save_kwargs = dict(
        trajectories=X,
        openness=openness,
        desc=f"Resampled to T={T}, preserved all dims; actions_mode={action_mode}",
    )
    # Preserve ALL extra keys (door_positions, meta_seed, etc.)
    handled = {"trajectories", "actions", "openness", "desc"}
    for key in d.files:
        if key not in handled:
            save_kwargs[key] = d[key]

    if actions_resampled is not None:
        save_kwargs["actions"] = actions_resampled  # (N, T, A)

    np.savez_compressed(dst, **save_kwargs)
    print("Saved:", dst, "| X.shape:", X.shape, "| actions:",
          None if actions_resampled is None else actions_resampled.shape)


class Traj3DDataset(Dataset):
    """Trajectory dataset with 3D output for Conv1DBetaVAE.

    Loads trajectory data from NPZ and keeps the (N, T, D) shape for use
    with convolutional VAE models that process sequential data.
    Data is always standardized (per-dimension zero-mean, unit-variance).

    Attributes:
        X: Trajectories of shape (N, T, D), standardized.
        y: Target labels (openness) of shape (N,).
        seq_len: Sequence length T.
        feature_dim: Feature dimension D.
        feat_mean: Per-dimension mean (D,).
        feat_std: Per-dimension std (D,).
    """

    def __init__(self, npz_path: str, stats: dict = None):
        """
        Args:
            stats: Dict with 'mean' and 'std' tensors (shape (D,) each).
                   If None, compute from this dataset.
                   Pass training stats for val/test sets.
        """
        d = np.load(npz_path, allow_pickle=True)
        X = d["trajectories"]  # (N, T, D)
        y = d["openness"]  # (N,)
        assert X.ndim == 3, f"Need (N,T,D), got {X.shape}"
        assert y.ndim == 1 and len(y) == len(X), "y shape mismatch"

        self.X = torch.tensor(X, dtype=torch.float32)  # (N, T, D)
        self.y = torch.tensor(y, dtype=torch.float32)  # (N,)
        self.seq_len = X.shape[1]
        self.feature_dim = X.shape[2]

        # Per-dimension standardization (always applied)
        if stats is not None:
            self.feat_mean = stats['mean'].clone()
            self.feat_std = stats['std'].clone()
        else:
            self.feat_mean = self.X.mean(dim=(0, 1))   # (D,)
            self.feat_std = self.X.std(dim=(0, 1))      # (D,)
        self.feat_std = torch.clamp(self.feat_std, min=1e-8)
        self.X = (self.X - self.feat_mean) / self.feat_std

    def get_stats(self) -> dict:
        """Return standardization stats for use with val/test sets."""
        return {'mean': self.feat_mean, 'std': self.feat_std}

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[i], self.y[i]


_WARNED_LEGACY_RANK_LABEL = False


def split_batch(batch, model=None):
    """Split any dataloader batch into (x, condition, openness).

    The single source of truth for "which tensor is the condition and which is
    the ranking label". Every consumer -- trainer, metrics, encoders,
    reconstruction, plotting -- must go through this rather than unpacking a
    2-tuple by hand, because the three dataset classes disagree on shape:

      Traj3DStateRankDataset -> (X, condition, openness_raw)   3-tuple  PREFERRED
      Traj3DStateDataset     -> (X, condition)                 2-tuple  legacy
      Traj3DDataset          -> (X, openness_raw)              2-tuple  no condition

    Returns tensors on their original device, UNCLAMPED. Callers that need the
    training-time clamp apply it themselves (see trainer._unpack_batch) -- the
    metric paths deliberately do not, so that reported correlations are computed
    on the same values as before this helper existed.

    `condition` is None whenever the model has no condition_dim (or no model is
    given), so a plain Beta-VAE never receives one.

    NOTE the 1-D case: for a scalar-conditioned CVAE the label and the condition
    are the SAME array, so it is returned as both. Returning None there would
    make Conv1DConditionalVAE.forward raise TypeError on its required argument.
    """
    global _WARNED_LEGACY_RANK_LABEL
    wants_cond = getattr(model, "condition_dim", 0) > 0

    if len(batch) == 3:
        x, cond, openness = batch
        return x, (cond if wants_cond else None), openness

    x, y = batch
    if y.dim() == 2:
        # Legacy: openness has to be dug out of the condition by slot index. Only
        # correct while `openness` happens to be first in condition_keys.
        if not _WARNED_LEGACY_RANK_LABEL:
            _WARNED_LEGACY_RANK_LABEL = True
            print("  [WARN] legacy state dataset: the ranking label is being read "
                  "from condition slot 0, which is only openness by coincidence of "
                  "key ordering, and it is STANDARDIZED. Set "
                  "data.rank_label_separate: true to use Traj3DStateRankDataset.")
        return x, (y if wants_cond else None), y[:, 0]
    return x, (y if wants_cond else None), y
