"""Shared utilities for evaluation pipeline."""

import io

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from quantification_mit.data import Traj3DDataset

# Evaluation sweep levels, shared by every adapter and by scripts/train.py's
# periodic eval so the quantile set is defined ONCE. Levels are named from these
# (q10..q100 for Beta-VAE z0 quantiles, o10..o100 for CVAE openness targets).
#
# 1.0 is included so the sweep covers FULLY OPEN. Two things to know about it:
#   * for a Beta-VAE, np.quantile(z0, 1.0) is the MAXIMUM observed z0 -- a single
#     extreme sample, not a robust quantile, so its anchor is by definition the
#     most-open training trajectory and is the most outlier-prone level.
#   * for a CVAE, 1.0 is a genuine target openness and the anchor is whichever
#     row sits nearest it, which may be well short of 1.0 if the data tops out
#     lower (the fridge sets top out at 0.925-0.980).
EVAL_QUANTILES = tuple(i / 10 for i in range(1, 11))   # 0.1 .. 1.0


def fig_to_pil(fig) -> Image.Image:
    """Render a matplotlib figure to a PIL Image (PNG)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    buf.seek(0)
    img = Image.open(buf).copy()
    buf.close()
    return img


def make_loader(data_path: str, batch_size: int = 128, shuffle: bool = False,
                stats: dict = None) -> DataLoader:
    """Create a DataLoader from an NPZ file path."""
    ds = Traj3DDataset(data_path, stats=stats)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def make_state_loader(data_path: str, condition_keys: list, batch_size: int = 128,
                      shuffle: bool = False, stats: dict = None) -> DataLoader:
    """Create a DataLoader with state conditions from an NPZ file path.

    Yields 3-tuples (X, condition, openness_raw) via Traj3DStateRankDataset, NOT
    the 2-tuples the legacy Traj3DStateDataset gives. The difference matters:
    with a 2-tuple there is no label channel, so every consumer was forced to
    guess that the ranking label lives at condition[0]. That guess is only right
    when openness is listed first in condition_keys. With
    condition_keys=["right_handle_pos_fixed"] slot 0 is the handle's x
    coordinate instead, so z0_pearson collapses to ~0 on a model that actually
    scores 0.995. The 2-tuple's slot 0 is also STANDARDIZED, while the 3-tuple's
    label channel is raw openness in [0, 1].

    The swap is unconditional because every consumer now routes through
    data.split_batch, which accepts both shapes. It adds no new requirement on
    the NPZ either: Traj3DStateRankDataset only re-exposes self.y, which the
    parent already reads from d["openness"] on every load.

    NOTE this ignores cfg.data.rank_label_separate, which scripts/train.py uses
    to pick the dataset class. For a checkpoint trained with that flag off, eval
    now reads the raw label channel while training read clamped-standardized
    condition[0]. z0_pearson is unaffected (Pearson is affine-invariant), but
    rank_accuracy will differ from previously reported values for such runs.
    """
    from quantification_mit.data_state import Traj3DStateRankDataset
    ds = Traj3DStateRankDataset(data_path, condition_keys=condition_keys, stats=stats)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def get_video_recorder(task_name: str):
    """Return the record_trajectory_with_pd function for the given task."""
    if task_name in ("door-open", "window-open", "drawer-close"):
        from quantification_mit.envs.metaworld.video import record_trajectory_with_pd as _rec
        # Bind task_name so callers don't need to pass it
        import functools
        return functools.partial(_rec, task_name=task_name)
    elif task_name.startswith("robosuite-"):
        from quantification_mit.envs.robosuite.video import record_trajectory_with_pd
        return record_trajectory_with_pd
    elif task_name == "robocasa-fridge-open":
        from quantification_mit.envs.robocasa.fridge_open import record_trajectory_with_pd
        return record_trajectory_with_pd
    elif task_name == "robocasa-dessert-upgrade":
        from quantification_mit.envs.robocasa.dessert_upgrade import record_trajectory_with_pd
        return record_trajectory_with_pd
    elif task_name == "robocasa-dessert-place":
        from quantification_mit.envs.robocasa.dessert_place import record_trajectory_with_pd
        return record_trajectory_with_pd
    else:
        raise ValueError(f"Unknown task: {task_name}")


def pick_representative_traj(gen_batch: np.ndarray) -> np.ndarray:
    """Pick trajectory closest to batch mean by L2 distance."""
    batch_mean = gen_batch.mean(axis=0)
    dists = np.linalg.norm((gen_batch - batch_mean).reshape(len(gen_batch), -1), axis=1)
    return gen_batch[int(np.argmin(dists))]
