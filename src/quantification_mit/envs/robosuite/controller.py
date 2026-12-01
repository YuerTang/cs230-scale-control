"""Robosuite trajectory replay controller.

Replays generated trajectories in robosuite environments using OSC_POSE
(via the BASIC composite controller). For each waypoint, computes delta
position AND orientation actions from the current EE pose, clips them,
and sends them as actions.

Creates the correct environment based on task_name:
  - robosuite-door: standard Door (door starts closed, robot opens)
  - robosuite-door-close: DoorPreOpened (door starts open, robot closes)
  - robosuite-close-place-cube: DoorWithItemPreOpened (door closed + cube)
  - robosuite-close-place-door: DoorWithItemPreOpened (door open + cube)

For the place task, restores the cube to its original collection position
before replaying, so the open-loop trajectory aligns with the cube.
For VAE-generated trajectories without a stored position, the cube position
is inferred from the trajectory's grasp point.

Returns a result dataclass compatible with MetaWorld's PDExecutionResult.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation as R


@dataclass
class RobosuiteExecutionResult:
    """Result from trajectory execution in robosuite."""

    initial_hinge: float
    final_hinge: float
    openness: float  # Normalized [0, 1]
    steps: int
    ee_trajectory: np.ndarray  # (steps, 3)
    hinge_trajectory: np.ndarray  # (steps,)


def _make_env(task_name, horizon, seed):
    """Create the correct robosuite environment for the given task."""
    import robosuite as suite

    from .custom_envs import DoorPreOpened, DoorWithItemPreOpened

    controller_configs = suite.load_composite_controller_config(controller="BASIC")
    common_kw = dict(
        robots="Panda",
        controller_configs=controller_configs,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        horizon=horizon,
        seed=seed,
    )

    # Shelf config for open-then-place composite tasks
    # Must match collect_open_then_place.py geometry
    _open_composite_shelf_kw = dict(
        shelf_pos=(-0.10, 0.10, 0.775),
        shelf_half=(0.20, 0.35, 0.025),
        item_x_range=(-0.18, -0.02),
        item_y_range=(0.25, 0.35),
    )

    if task_name in ("robosuite-door-close",):
        env = DoorPreOpened(
            initial_openness_range=(0.8, 1.0),
            use_latch=False,
            **common_kw,
        )
    elif task_name == "robosuite-close-place-cube":
        env = DoorWithItemPreOpened(
            initial_openness_range=(0.0, 0.0),
            **common_kw,
        )
    elif task_name == "robosuite-close-place-door":
        env = DoorWithItemPreOpened(
            initial_openness_range=(0.8, 1.0),
            **common_kw,
        )
    elif task_name == "robosuite-open-place-door":
        env = DoorWithItemPreOpened(
            initial_openness_range=(0.0, 0.0),
            use_latch=False,
            **_open_composite_shelf_kw,
            **common_kw,
        )
    elif task_name == "robosuite-open-place-cube":
        env = DoorWithItemPreOpened(
            initial_openness_range=(1.0, 1.0),
            use_latch=False,
            **_open_composite_shelf_kw,
            **common_kw,
        )
    else:
        env = suite.make("Door", use_latch=False, **common_kw)

    return env


def _binarize_gripper(trajectory):
    """Binarize gripper dim (col 6) to -1 (open) / +1 (close).

    VAE-generated trajectories may have continuous gripper values.
    Uses adaptive threshold: (min + max) / 2, with a guard for
    trajectories where gripper range is too narrow.
    """
    if trajectory.shape[1] < 7:
        return trajectory
    grip = trajectory[:, 6]
    grip_range = grip.max() - grip.min()
    if grip_range > 0.3:
        threshold = (grip.min() + grip.max()) / 2
    else:
        threshold = 0.0
    trajectory[:, 6] = np.where(grip > threshold, 1.0, -1.0)
    return trajectory


def _find_grasp_onset(trajectory):
    """Find the first waypoint where the gripper closes (dim 6 transitions from <0 to >0)."""
    if trajectory.shape[1] < 7:
        return None
    gripper = trajectory[:, 6]
    for i in range(1, len(gripper)):
        if gripper[i] > 0 and gripper[i - 1] <= 0:
            return i
    return None


def _find_release_onset(trajectory):
    """Find first waypoint where gripper opens after initial close (dim 6: >0 to <=0)."""
    grasp = _find_grasp_onset(trajectory)
    if grasp is None:
        return None
    gripper = trajectory[:, 6]
    for i in range(grasp + 1, len(gripper)):
        if gripper[i] <= 0 and gripper[i - 1] > 0:
            return i
    return None


def infer_item_pos_from_trajectory(trajectory, shelf_z=0.821):
    """Infer the cube position from a place trajectory's grasp point.

    For VAE-generated trajectories that don't have a stored initial_item_pos,
    we extract the XY at the gripper-close transition and use the known shelf z.

    Args:
        trajectory: (T, 7+) with gripper in dim 6.
        shelf_z: Known cube z on shelf surface (shelf_top + cube_half_height).

    Returns:
        (3,) array [x, y, z] of inferred cube position.
    """
    grasp_onset = _find_grasp_onset(trajectory)
    if grasp_onset is None:
        # Fallback: use trajectory midpoint XY
        mid = len(trajectory) // 4
        return np.array([trajectory[mid, 0], trajectory[mid, 1], shelf_z])

    return np.array([
        trajectory[grasp_onset, 0],
        trajectory[grasp_onset, 1],
        shelf_z,
    ])


def _set_item_pos(env, item_pos):
    """Set the cube's position in the environment.

    Uses the item's free joint to place the cube at the desired position
    with an upright orientation.
    """
    item_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0])  # upright, MuJoCo wxyz
    joint_qpos = np.concatenate([item_pos, item_quat_wxyz])
    env.sim.data.set_joint_qpos(env.item.joints[0], joint_qpos)
    env.sim.forward()


def _set_item2_pos(env, item2_pos):
    """Set the second cube's position in a DoorWithTwoItemsPreOpened env."""
    item_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0])
    joint_qpos = np.concatenate([item2_pos, item_quat_wxyz])
    env.sim.data.set_joint_qpos(env.item2.joints[0], joint_qpos)
    env.sim.forward()


def align_place_trajectory(trajectory, item_pos):
    """Shift a place trajectory so its grasp point aligns with the actual cube.

    VAE-generated trajectories target an approximate cube position (averaged
    over training data).  This function detects the grasp onset, computes the
    XYZ offset between the grasp point and the real cube position, and shifts
    the entire trajectory by that offset.  Only position dims (0:3) are
    modified; rotation and gripper dims are untouched.

    Args:
        trajectory: (T, D) array, D >= 7.  Modified **in-place** and returned.
        item_pos: (3,) actual cube position [x, y, z].

    Returns:
        trajectory (same object, shifted in-place).
    """
    traj_bin = _binarize_gripper(trajectory.copy())
    grasp = _find_grasp_onset(traj_bin)
    if grasp is None:
        return trajectory

    grasp_xyz = trajectory[grasp, :3].copy()
    offset = np.asarray(item_pos, dtype=np.float64) - grasp_xyz
    # Keep Z offset small — only correct the gap, don't move approach height
    # The cube top is at item_pos[2], gripper should be ~at that height to grasp
    trajectory[:, :3] += offset
    return trajectory


def execute_trajectory_robosuite_door(
    trajectory: np.ndarray,
    *,
    seed: int = 0,
    kp: float = 10.0,
    kp_ori: float = 3.0,
    steps_per_waypoint: int = 10,
    hinge_open_threshold: float = 0.4,
    verbose: bool = True,
    task_name: str = "robosuite-door",
    initial_item_pos: Optional[np.ndarray] = None,
) -> RobosuiteExecutionResult:
    """Execute a trajectory in robosuite using OSC_POSE position+orientation tracking.

    Creates the correct environment based on task_name.

    For the place task, if initial_item_pos is provided, the cube is placed at
    that position before replay (matching the collection conditions). If not
    provided, the position is inferred from the trajectory's grasp point.

    Args:
        trajectory: (T, 6+) array of waypoints. If 7+ dims, dim 6 is the gripper
            command (-1=open, +1=closed). If only 6 dims, falls back to a
            60%-heuristic (open first 60%, close last 40%).
        seed: Random seed for environment reproducibility.
        kp: Proportional gain for position error.
        kp_ori: Proportional gain for orientation error.
        steps_per_waypoint: Simulation steps per trajectory waypoint.
        hinge_open_threshold: Hinge angle for fully-open door.
        verbose: Print progress messages.
        task_name: Task identifier for env selection.
        initial_item_pos: (3,) cube position from collection. If None and
            task is place, inferred from the trajectory's grasp point.

    Returns:
        RobosuiteExecutionResult with execution metrics.
    """
    env = _make_env(
        task_name,
        horizon=len(trajectory) * steps_per_waypoint + 500,
        seed=seed,
    )

    is_place_task = task_name in ("robosuite-close-place-cube", "robosuite-open-place-cube")

    try:
        np.random.seed(seed)
        obs = env.reset()

        # For place task, disable door collision
        if is_place_task and hasattr(env, "disable_door_collision"):
            env.disable_door_collision()

        # Restore cube position for place task
        cube_start = None
        door_pos = None
        if is_place_task and hasattr(env, "item"):
            if initial_item_pos is not None:
                item_pos = np.asarray(initial_item_pos, dtype=np.float64)
            else:
                item_pos = infer_item_pos_from_trajectory(trajectory)
            _set_item_pos(env, item_pos)
            obs = env._get_observations()
            cube_start = item_pos.copy()
            door_pos = np.array(obs["door_pos"]).copy()
            # Align generated trajectory to actual cube position
            trajectory = align_place_trajectory(trajectory.copy(), item_pos)
            if verbose:
                print(f"[Robosuite Execute] Cube placed at {item_pos}")

        initial_hinge = float(obs["hinge_qpos"])

        # Record initial EE orientation for rotation vector delta tracking.
        R_initial = R.from_quat(obs["robot0_eef_quat"])

        ee_positions = []
        hinge_values = []
        done = False

        T = len(trajectory)
        has_gripper_dim = trajectory.shape[1] >= 7
        if not has_gripper_dim:
            grasp_step = int(T * 0.6)

        if verbose:
            grip_msg = "from trajectory dim 6" if has_gripper_dim else f"heuristic (closes at waypoint {int(T * 0.6)})"
            print(f"[Robosuite Execute] task={task_name}, {T} waypoints x {steps_per_waypoint} steps, "
                  f"initial_hinge={initial_hinge:.4f}, gripper: {grip_msg}")

        for t in range(T - 1):
            target_xyz = trajectory[t + 1][:3]
            # Target orientation = rotvec_delta * R_initial
            R_target = R.from_rotvec(trajectory[t + 1][3:6]) * R_initial

            # Gripper: use stored command if available, else 60% heuristic
            if has_gripper_dim:
                gripper = 1.0 if trajectory[t + 1, 6] > 0 else -1.0
            else:
                gripper = -1.0 if t < grasp_step else 1.0

            for step in range(steps_per_waypoint):
                eef = obs["robot0_eef_pos"]

                # Position error
                pos_error = target_xyz - eef

                # Orientation error via rotation matrices (avoids gimbal lock)
                R_current = R.from_quat(obs["robot0_eef_quat"])
                R_error = R_target * R_current.inv()
                ori_error = R_error.as_rotvec()

                action = np.zeros(7)
                action[:3] = np.clip(kp * pos_error, -1, 1)

                action[3:6] = np.clip(kp_ori * ori_error, -1, 1)
                action[6] = gripper

                obs, _, done, _ = env.step(action)

                ee_positions.append(eef.copy())
                hinge_values.append(float(obs["hinge_qpos"]))

                if done:
                    break
            if done:
                break

        final_hinge = hinge_values[-1] if hinge_values else initial_hinge
        if is_place_task and cube_start is not None:
            cube_final = env.item_pos.copy()
            if task_name == "robosuite-open-place-cube":
                # Place-open: nearness toward far shelf (robot's side)
                target_pos = np.array([-0.30, -0.20, cube_start[2]])
            else:
                # Place (close-composite): nearness toward door
                target_pos = np.array([door_pos[0], door_pos[1], cube_start[2]])
            direction = target_pos - cube_start
            denom = np.dot(direction, direction)
            if denom < 1e-8:
                openness = 0.0
            else:
                openness = float(np.clip(
                    np.dot(cube_final - cube_start, direction) / denom, 0, 1
                ))
        elif task_name in ("robosuite-door-close", "robosuite-close-place-door"):
            # For close tasks, report closedness to match training data convention
            openness = float(np.clip(1.0 - final_hinge / hinge_open_threshold, 0, 1))
        else:
            openness = float(np.clip(final_hinge / hinge_open_threshold, 0, 1))

        if verbose:
            print(f"[Robosuite Complete] steps={len(hinge_values)}, openness={openness:.4f}")

        return RobosuiteExecutionResult(
            initial_hinge=initial_hinge,
            final_hinge=final_hinge,
            openness=openness,
            steps=len(hinge_values),
            ee_trajectory=np.array(ee_positions),
            hinge_trajectory=np.array(hinge_values),
        )

    finally:
        env.close()
