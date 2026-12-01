"""Dataset with state conditions (dessert/tray positions) for CVAE training.

Extends Traj3DDataset to load additional per-sample condition arrays from NPZ
and return them as a single condition vector alongside the trajectory.

Condition vector: [openness, left_dessert_xyz, right_dessert_xyz, tray_xyz] = 10D
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class Traj3DStateDataset(Dataset):
    """Trajectory dataset with state conditions for Conv1DConditionalVAE.

    Loads trajectory data and object positions from NPZ. Returns
    (trajectory, condition_vector) pairs where condition_vector concatenates
    openness + spatial conditions.

    Attributes:
        X: Trajectories of shape (N, T, D), standardized.
        conditions: Condition vectors of shape (N, C), standardized.
        seq_len: Sequence length T.
        feature_dim: Feature dimension D.
        condition_dim: Condition dimension C.
        feat_mean: Per-dimension mean (D,).
        feat_std: Per-dimension std (D,).
        cond_mean: Per-dimension condition mean (C,).
        cond_std: Per-dimension condition std (C,).
    """

    def __init__(
        self,
        npz_path: str,
        condition_keys: list[str],
        stats: dict = None,
    ):
        """
        Args:
            npz_path: Path to NPZ file with 'trajectories', 'openness', and
                condition arrays (e.g. 'left_dessert_pos', 'tray_pos').
            condition_keys: List of NPZ keys to concatenate as conditions.
                Each key should map to an (N,) or (N, K) array.
                Example: ['openness', 'left_dessert_pos', 'right_dessert_pos', 'tray_pos']
            stats: Dict with 'mean' and 'std' tensors for standardization.
                If None, compute from this dataset. Pass training stats for val/test.
        """
        d = np.load(npz_path, allow_pickle=True)
        X = d["trajectories"]  # (N, T, D)
        assert X.ndim == 3, f"Need (N,T,D), got {X.shape}"

        self.X = torch.tensor(X, dtype=torch.float32)
        self.seq_len = X.shape[1]
        self.feature_dim = X.shape[2]

        # Build condition vector by concatenating requested keys
        cond_parts = []
        for key in condition_keys:
            arr = d[key]
            if arr.ndim == 1:
                arr = arr[:, None]  # (N,) -> (N, 1)
            assert arr.shape[0] == len(X), f"{key} length mismatch: {arr.shape[0]} vs {len(X)}"
            cond_parts.append(arr.astype(np.float32))

        conditions = np.concatenate(cond_parts, axis=1)  # (N, C)
        self.conditions = torch.tensor(conditions, dtype=torch.float32)
        self.condition_dim = conditions.shape[1]

        # Also store openness separately for compatibility with eval code
        self.y = torch.tensor(d["openness"], dtype=torch.float32)

        # Per-dimension standardization of trajectories
        if stats is not None:
            self.feat_mean = stats["mean"].clone()
            self.feat_std = stats["std"].clone()
        else:
            self.feat_mean = self.X.mean(dim=(0, 1))  # (D,)
            self.feat_std = self.X.std(dim=(0, 1))  # (D,)
        self.feat_std = torch.clamp(self.feat_std, min=1e-8)
        self.X = (self.X - self.feat_mean) / self.feat_std

        # Per-dimension standardization of all conditions (including openness)
        if stats is not None and "cond_mean" in stats:
            self.cond_mean = stats["cond_mean"].clone()
            self.cond_std = stats["cond_std"].clone()
        else:
            self.cond_mean = self.conditions.mean(dim=0)  # (C,)
            self.cond_std = self.conditions.std(dim=0)  # (C,)
        self.cond_std = torch.clamp(self.cond_std, min=1e-8)
        self.conditions = (self.conditions - self.cond_mean) / self.cond_std

    def get_stats(self) -> dict:
        """Return standardization stats for use with val/test sets."""
        return {
            "mean": self.feat_mean, "std": self.feat_std,
            "cond_mean": self.cond_mean, "cond_std": self.cond_std,
        }

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[i], self.conditions[i]


class Traj3DStateRankDataset(Traj3DStateDataset):
    """Same as Traj3DStateDataset, but the ranking label travels on its own channel.

    WHY THIS EXISTS — two silent bugs in the 2-tuple path, both fixed here.

    Traj3DStateDataset returns (X, conditions). The trainer therefore has to dig
    the ranking label out of the condition vector, which it does with `y[:, 0]`:

      BUG 1 (positional coupling). `conditions` is built by concatenating the
        arrays named in `condition_keys`, so after np.concatenate the NAMES ARE
        GONE -- it is a bare (N, C) array. `y[:, 0]` means "slot 0", not
        "openness". It is only correct because `openness` happens to be listed
        first. Drop openness from condition_keys and slot 0 silently becomes
        left_handle_pos[x] (~2.1 m), so the ranking loss would order trajectories
        by where the fridge sits in the room. No error, plausible loss curves.

      BUG 2 (standardize-then-clamp). `conditions` is standardized in __init__,
        putting openness in roughly [-1.76, +1.71]. The trainer then applies
        .clamp(0, 1), which is a harmless no-op for RAW openness but on the
        standardized value pins 50.3% of labels to 0.0 and 21.0% to 1.0. The
        hinge loss only learns from pairs with y_i > y_j, so every pair inside
        the pinned group becomes a tie and teaches nothing: measured, 30% of
        usable ordered pairs destroyed (0.499 -> 0.351).

    Returning openness separately and RAW fixes both: there is no slot to guess,
    and the trainer's clamp becomes the no-op it was written to be.

    Returns (trajectory, condition, openness_raw) -- a 3-tuple. The parent class
    is left untouched so the ~24 existing 2-tuple call sites (evaluation
    adapters, analysis, baselines) keep working and old results stay reproducible.
    """

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # self.y is set from d["openness"] BEFORE the condition standardization
        # and is never standardized, so it is the raw label in [0, 1].
        return self.X[i], self.conditions[i], self.y[i]
