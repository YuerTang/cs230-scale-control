"""Re-anchor a fridge subtask trajectory onto the LIVE handle.

WHY: subtask-B trajectories are VAE-generated in ABSOLUTE world coordinates, for
a handle position averaged over training data. Replayed in one specific episode
the whole approach lands a few cm off, the grasp misses, and the door does not
move even though the controller tracks the commanded path faithfully. Measured
start-gaps: 6.34 cm with global generation donors, 3.78 cm with same-episode
donors, against a 3.39 cm reconstruction floor.

HOW IT DIFFERS FROM THE ROBOSUITE VERSION: robosuite's align_place_trajectory
translates the whole trajectory rigidly, which is right there because the cube IS
the target and moves rigidly with it. The fridge door swings on a FIXED hinge, so
rigidly translating the post-grasp arc pushes it off the true arc and fights a
rigid constraint -- the mechanism behind handle slip. Default mode="decay"
therefore applies the full correction over the approach and fades it to zero
across the pull. mode="rigid" reproduces the robosuite behaviour for A/B.

Only x/y are corrected. The grasp-relative z offset has a 10.6 cm IQR across the
dataset (the gripper grabs at varying heights along the handle), so it is not a
reliable constant; x/y have ~1 cm spread.

Hook it into record_composite_fridge_with_pd immediately after subtask 1 returns
and BEFORE the transition block computes target_start_2:

    trajectory_second = align_fridge_trajectory(
        trajectory_second, env, second_side, verbose=verbose)
    target_start_2 = trajectory_second[0, :3]   # now the corrected start
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from .fridge_open import (
    _get_live_fridge_handle_pos,
    _get_live_fridge_handle_quat,
)

# --- Empirical grasp point in the handle's LOCAL frame -----------------------
# Median offset of the EEF grasp point from the handle geom origin, measured per
# door on the *_hpose training sets (n~700 each, sampled every 5th row):
#
#     left  : [+0.0022, +0.0075, +0.0607] m
#     right : [+0.0041, +0.0095, +0.0714] m
#
# The two doors differ by ~2 mm in x/y and ~11 mm in z. Since only x/y are
# applied, one constant would have been adequate -- but they are kept per-side
# because it costs nothing and removes a symmetry assumption that has not been
# checked for other fixtures.
GRASP_OFFSET_LOCAL = {
    "left":  np.array([0.0022, 0.0075, 0.0607], dtype=np.float64),
    "right": np.array([0.0041, 0.0095, 0.0714], dtype=np.float64),
}

# Dataset median grasp-onset index (of 50). Used only if detection fails, which
# it does not on any current fridge set -- all three have a clean onset in 100%
# of rows.
DEFAULT_GRASP_IDX = 33


def grasp_onset_index(traj: np.ndarray) -> int:
    """Index of the first gripper CLOSE.

    GRIPPER CONVENTION (measured in-sim, not inferred): +1 = CLOSE, -1 = OPEN.
    So the grasp is the first (<=0 -> >0) transition in dim 6. Verified present
    in 100% of rows of all three fridge datasets, median index 33/50.
    """
    g = np.asarray(traj)[:, 6]
    closed = g > 0.0
    onset = np.where((~closed[:-1]) & closed[1:])[0]
    if len(onset):
        return int(onset[0] + 1)
    return int(min(DEFAULT_GRASP_IDX, len(traj) - 1))


def live_grasp_target(env, door_side: str, handle_quat_xyzw=None) -> np.ndarray:
    """Where the gripper should actually be at grasp, THIS episode.

    = live handle position + (handle rotation) . (per-door local grasp offset)

    The handle orientation is read live when not supplied. Falling back to world
    axes costs up to 1.6 cm in XY on this dataset -- roughly a third of the gap
    being corrected -- so the live read is worth doing.
    """
    handle_pos = _get_live_fridge_handle_pos(env, door_side)
    if handle_pos is None:
        raise RuntimeError(
            f"no live handle geom for door_side={door_side!r}; cannot align")
    handle_pos = np.asarray(handle_pos, dtype=np.float64)

    offset_local = GRASP_OFFSET_LOCAL[door_side]
    if handle_quat_xyzw is None:
        handle_quat_xyzw = _get_live_fridge_handle_quat(env, door_side)

    if handle_quat_xyzw is not None:
        offset_world = R.from_quat(
            np.asarray(handle_quat_xyzw, dtype=np.float64)).apply(offset_local)
    else:
        offset_world = offset_local        # world-axis fallback, <=1.6 cm error

    return handle_pos + offset_world


def align_fridge_trajectory(
    traj: np.ndarray,
    env,
    door_side: str,
    *,
    handle_quat_xyzw=None,
    mode: str = "decay",       # "decay" (hinge-aware) or "rigid" (robosuite-style)
    correct_z: bool = False,   # z grasp offset is unreliable (10.6 cm IQR)
    max_shift_m: float = 0.25,
    return_info: bool = False,
    verbose: bool = False,
):
    """Return a corrected COPY of a fridge trajectory, re-anchored to the handle.

    Args:
        traj: (T, 7) absolute-world position (0:3), rotvec relative to R_home
            (3:6), gripper (6). Rotation and gripper are returned untouched.
        env, door_side: door_side must be THIS subtask's side. Passing the wrong
            side aligns to the other door and silently ruins the trajectory.
        mode: "decay" applies the full correction up to the grasp then fades it
            to zero by the last waypoint; "rigid" shifts everything equally.
        correct_z: leave False unless you have re-measured the z offset.
        max_shift_m: refuse corrections larger than this. A shift of a quarter
            metre means the trajectory belongs to a different kitchen (episodes
            sit up to 5.74 m apart), and silently dragging it would produce a
            plausible-looking video of the arm missing the fridge entirely.

    Returns:
        (T, 7) float32, or (traj, info) when return_info=True.
    """
    if mode not in ("decay", "rigid"):
        raise ValueError(f"unknown mode {mode!r}; use 'decay' or 'rigid'")
    if door_side not in GRASP_OFFSET_LOCAL:
        raise ValueError(f"door_side must be 'left' or 'right', got {door_side!r}")

    traj = np.asarray(traj, dtype=np.float64).copy()
    if traj.ndim != 2 or traj.shape[1] < 7:
        raise ValueError(f"expected (T, 7+) trajectory, got {traj.shape}")
    T = len(traj)

    gi = grasp_onset_index(traj)
    real_grasp = live_grasp_target(env, door_side, handle_quat_xyzw)
    b_grasp = traj[gi, :3].copy()

    delta = real_grasp - b_grasp
    if not correct_z:
        delta[2] = 0.0

    shift = float(np.linalg.norm(delta))
    if shift > max_shift_m:
        raise ValueError(
            f"alignment shift {shift:.3f} m exceeds max_shift_m={max_shift_m}. "
            f"The trajectory's grasp point is {shift:.2f} m from this episode's "
            f"{door_side} handle, which usually means it was generated for a "
            f"different kitchen. Check that the trajectory and ep_index come "
            f"from the same episode.")

    # Time weighting. 1.0 through the approach; for "decay", 1 -> 0 from the
    # grasp to the final waypoint, so the pull is left on the hinge's own arc.
    w = np.ones(T, dtype=np.float64)
    if mode == "decay":
        tail = T - 1 - gi
        if tail > 0:
            w[gi:] = np.linspace(1.0, 0.0, tail + 1)

    traj[:, :3] += delta[np.newaxis, :] * w[:, np.newaxis]

    gap_xy_cm = float(np.linalg.norm((real_grasp - b_grasp)[:2]) * 100.0)
    if verbose:
        print(f"  [align] door={door_side} grasp_idx={gi}/{T} mode={mode} "
              f"xy gap={gap_xy_cm:.2f} cm "
              f"delta_xy=[{delta[0]*100:+.2f}, {delta[1]*100:+.2f}] cm")

    traj = traj.astype(np.float32)
    if return_info:
        return traj, {"grasp_idx": gi, "delta": delta,
                      "xy_gap_cm": gap_xy_cm, "mode": mode}
    return traj
