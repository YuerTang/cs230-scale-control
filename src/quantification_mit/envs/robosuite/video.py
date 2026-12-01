"""Video recording for robosuite Door trajectory execution.

Uses robosuite's offscreen renderer to produce MP4 videos of trajectory replay.
Mirrors the interface of MetaWorld video modules (video.py, video_window_open.py).

Tracks both position AND orientation from the trajectory, matching the
orientation-aware replay controller in controller.py.

Creates the correct environment based on task_name:
  - robosuite-door: standard Door (door starts closed, robot opens)
  - robosuite-door-close: DoorPreOpened (door starts open, robot closes)
  - robosuite-close-place-cube: DoorWithItemPreOpened (door closed + cube, robot picks/places)
  - robosuite-close-place-door: DoorWithItemPreOpened (door open + cube, robot closes)

For the place task, restores the cube to its original collection position
before replaying. For VAE-generated trajectories, the cube position is
inferred from the trajectory's grasp point.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import imageio
from scipy.spatial.transform import Rotation as R

from .controller import (
    RobosuiteExecutionResult,
    infer_item_pos_from_trajectory,
    align_place_trajectory,
    _binarize_gripper,
    _set_item_pos,
    _set_item2_pos,
)


def _make_env(task_name, camera_name, horizon, seed):
    """Create the correct robosuite environment for the given task."""
    import robosuite as suite

    from .custom_envs import DoorPreOpened, DoorWithItemPreOpened
    from .custom_envs.door_with_two_items_pre_opened import DoorWithTwoItemsPreOpened

    controller_configs = suite.load_composite_controller_config(controller="BASIC")
    common_kw = dict(
        robots="Panda",
        controller_configs=controller_configs,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=False,
        camera_names=[camera_name],
        camera_heights=480,
        camera_widths=640,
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
    elif task_name == "robosuite-open-place-2x-door":
        env = DoorWithTwoItemsPreOpened(
            initial_openness_range=(0.0, 0.0),
            use_latch=False,
            shelf_pos=(-0.10, 0.10, 0.775),
            shelf_half=(0.20, 0.35, 0.025),
            item_x_range=(-0.18, -0.10),
            item_y_range=(0.25, 0.35),
            item2_x_range=(-0.08, -0.02),
            item2_y_range=(0.25, 0.35),
            **common_kw,
        )
    elif task_name in ("robosuite-open-place-2x-cube-a", "robosuite-open-place-2x-cube-b"):
        env = DoorWithTwoItemsPreOpened(
            initial_openness_range=(1.0, 1.0),
            use_latch=False,
            shelf_pos=(-0.10, 0.10, 0.775),
            shelf_half=(0.20, 0.35, 0.025),
            item_x_range=(-0.18, -0.10),
            item_y_range=(0.25, 0.35),
            item2_x_range=(-0.08, -0.02),
            item2_y_range=(0.25, 0.35),
            **common_kw,
        )
    else:
        env = suite.make("Door", use_latch=False, **common_kw)

    return env


def record_trajectory_with_pd(
    trajectory: np.ndarray,
    output_path: str,
    *,
    seed: int = 0,
    kp: float = 10.0,
    kp_ori: float = 3.0,
    steps_per_waypoint: int = 10,
    hinge_open_threshold: float = 0.4,
    fps: int = 30,
    camera_name: str = "frontview",
    verbose: bool = True,
    task_name: str = "robosuite-door",
    initial_item_pos: Optional[np.ndarray] = None,
    # Accept and ignore MetaWorld-specific kwargs for compatibility
    door_pos: Optional[np.ndarray] = None,
    obj_pos: Optional[np.ndarray] = None,
    qpos0: Optional[np.ndarray] = None,
    qvel0: Optional[np.ndarray] = None,
) -> RobosuiteExecutionResult:
    """Execute trajectory in robosuite Door and record video.

    Creates the correct environment based on task_name.

    For the place task, if initial_item_pos is provided, the cube is placed at
    that position before replay. If not provided, the position is inferred
    from the trajectory's grasp point.

    Args:
        trajectory: (T, 6+) waypoints. If 7+ dims, dim 6 is gripper (-1/+1).
        output_path: Path for MP4 output.
        seed: Random seed.
        task_name: Task identifier for env selection.
        initial_item_pos: (3,) cube position from collection. If None and
            task is place, inferred from the trajectory's grasp point.

    Returns:
        RobosuiteExecutionResult with openness and step count.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    env = _make_env(
        task_name, camera_name,
        horizon=len(trajectory) * steps_per_waypoint + 500,
        seed=seed,
    )

    is_place_task = task_name in ("robosuite-close-place-cube", "robosuite-open-place-cube",
                                  "robosuite-open-place-2x-cube-a",
                                  "robosuite-open-place-2x-cube-b")

    writer = None
    try:
        np.random.seed(seed)
        obs = env.reset()

        # For place task, disable door collision (arm passes through freely)
        if is_place_task and hasattr(env, "disable_door_collision"):
            env.disable_door_collision()

        # Restore cube position for place task
        cube_start = None
        door_pos_ref = None
        if is_place_task and hasattr(env, "item"):
            if initial_item_pos is not None:
                item_pos = np.asarray(initial_item_pos, dtype=np.float64)
            else:
                item_pos = infer_item_pos_from_trajectory(trajectory)
            _set_item_pos(env, item_pos)
            obs = env._get_observations()
            cube_start = item_pos.copy()
            door_pos_ref = np.array(obs["door_pos"]).copy()
            if verbose:
                print(f"[Record Robosuite] Cube placed at {item_pos}")

        initial_hinge = float(obs["hinge_qpos"])

        # Record initial EE orientation for rotation vector delta tracking
        R_initial = R.from_quat(obs["robot0_eef_quat"])

        if verbose:
            print(f"[Record Robosuite] task={task_name}, initial_hinge={initial_hinge:.4f}")

        # Render initial frame
        frame = env.sim.render(
            width=640, height=480, camera_name=camera_name
        )
        frame = np.flip(frame, axis=0)  # robosuite renders upside-down
        writer = imageio.get_writer(output_path, fps=fps)
        writer.append_data(frame)

        ee_positions = []
        hinge_values = []
        done = False

        trajectory = _binarize_gripper(trajectory.copy())

        T = len(trajectory)
        has_gripper_dim = trajectory.shape[1] >= 7
        if not has_gripper_dim:
            grasp_step = int(T * 0.6)

        if verbose:
            grip_msg = "from trajectory dim 6" if has_gripper_dim else f"heuristic (closes at waypoint {int(T * 0.6)})"
            print(f"[Record Robosuite] {T} waypoints -> {output_path}, "
                  f"gripper: {grip_msg}, kp_pos={kp}, kp_ori={kp_ori}")

        for t in range(T - 1):
            target_xyz = trajectory[t + 1][:3]
            R_target = R.from_rotvec(trajectory[t + 1][3:6]) * R_initial

            if has_gripper_dim:
                gripper = 1.0 if trajectory[t + 1, 6] > 0 else -1.0
            else:
                gripper = -1.0 if t < grasp_step else 1.0

            for step in range(steps_per_waypoint):
                eef = obs["robot0_eef_pos"]
                pos_error = target_xyz - eef

                R_current = R.from_quat(obs["robot0_eef_quat"])
                R_error = R_target * R_current.inv()
                ori_error = R_error.as_rotvec()

                action = np.zeros(7)
                action[:3] = np.clip(kp * pos_error, -1, 1)
                action[3:6] = np.clip(kp_ori * ori_error, -1, 1)
                action[6] = gripper

                obs, _, done, _ = env.step(action)

                # Render every few steps to keep video manageable
                if step % 2 == 0:
                    frame = env.sim.render(
                        width=640, height=480, camera_name=camera_name
                    )
                    frame = np.flip(frame, axis=0)
                    writer.append_data(frame)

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
                # Open-place cube: nearness toward far shelf (robot's side)
                target_pos = np.array([-0.30, -0.20, cube_start[2]])
            else:
                # Close-place cube: nearness toward door
                target_pos = np.array([door_pos_ref[0], door_pos_ref[1], cube_start[2]])
            direction = target_pos - cube_start
            denom = np.dot(direction, direction)
            if denom < 1e-8:
                openness = 0.0
            else:
                openness = float(np.clip(
                    np.dot(cube_final - cube_start, direction) / denom, 0, 1
                ))
        elif task_name in ("robosuite-door-close", "robosuite-close-place-door"):
            openness = float(np.clip(1.0 - final_hinge / hinge_open_threshold, 0, 1))
        else:
            openness = float(np.clip(final_hinge / hinge_open_threshold, 0, 1))

        if verbose:
            print(f"[Record Robosuite] Done. openness={openness:.4f}")

        return RobosuiteExecutionResult(
            initial_hinge=initial_hinge,
            final_hinge=final_hinge,
            openness=openness,
            steps=len(hinge_values),
            ee_trajectory=np.array(ee_positions),
            hinge_trajectory=np.array(hinge_values),
        )

    finally:
        if writer is not None:
            writer.close()
        env.close()


# ---------------------------------------------------------------------------
# Composite video: replay two subtask trajectories sequentially in one env
# ---------------------------------------------------------------------------

# Map composite task combination to which task_name creates the right env
_COMPOSITE_COMBOS = {
    # (task_a, task_b) -> env task for _make_env
    ("robosuite-open-place-door", "robosuite-open-place-cube"): "robosuite-open-place-door",
    ("robosuite-close-place-door", "robosuite-close-place-cube"): "robosuite-close-place-door",
}


def _transition_to_waypoint(
    target_xyz, R_target, obs, env, *,
    kp=10.0, kp_ori=3.0, max_steps=200, pos_threshold=0.02,
    writer=None, camera_name="frontview", render_every=2,
):
    """PD-control arm from current position to a target waypoint.

    Used between composite subtasks to bridge the gap between
    where subtask A ended and where subtask B expects to start.
    Gripper stays open. Stops when position error < threshold or max_steps reached.

    Returns updated obs.
    """
    for step in range(max_steps):
        eef = obs["robot0_eef_pos"]
        pos_error = target_xyz - eef
        if np.linalg.norm(pos_error) < pos_threshold:
            break
        R_current = R.from_quat(obs["robot0_eef_quat"])
        R_error = R_target * R_current.inv()
        ori_error = R_error.as_rotvec()

        action = np.zeros(7)
        action[:3] = np.clip(kp * pos_error, -1, 1)
        action[3:6] = np.clip(kp_ori * ori_error, -1, 1)
        action[6] = -1.0  # gripper open

        obs, _, done, _ = env.step(action)

        if writer is not None and step % render_every == 0:
            frame = env.sim.render(width=640, height=480, camera_name=camera_name)
            writer.append_data(np.flip(frame, axis=0))

        if done:
            break
    return obs


def _replay_subtask(
    trajectory, obs, env, R_initial, *,
    kp, kp_ori, steps_per_waypoint,
    writer, camera_name, render_every=2,
):
    """Replay one subtask trajectory and append frames to writer.

    Returns (obs, ee_positions, hinge_values, done).
    """
    trajectory = _binarize_gripper(trajectory.copy())

    T = len(trajectory)
    has_gripper_dim = trajectory.shape[1] >= 7
    if not has_gripper_dim:
        grasp_step = int(T * 0.6)

    ee_positions = []
    hinge_values = []
    done = False

    for t in range(T - 1):
        target_xyz = trajectory[t + 1][:3]
        R_target = R.from_rotvec(trajectory[t + 1][3:6]) * R_initial

        if has_gripper_dim:
            gripper = 1.0 if trajectory[t + 1, 6] > 0 else -1.0
        else:
            gripper = -1.0 if t < grasp_step else 1.0

        for step in range(steps_per_waypoint):
            eef = obs["robot0_eef_pos"]
            pos_error = target_xyz - eef
            R_current = R.from_quat(obs["robot0_eef_quat"])
            R_error = R_target * R_current.inv()
            ori_error = R_error.as_rotvec()

            action = np.zeros(7)
            action[:3] = np.clip(kp * pos_error, -1, 1)
            action[3:6] = np.clip(kp_ori * ori_error, -1, 1)
            action[6] = gripper

            obs, _, done, _ = env.step(action)

            if writer is not None and step % render_every == 0:
                frame = env.sim.render(
                    width=640, height=480, camera_name=camera_name
                )
                writer.append_data(np.flip(frame, axis=0))

            ee_positions.append(eef.copy())
            hinge_values.append(float(obs["hinge_qpos"]))

            if done:
                break
        if done:
            break

    return obs, ee_positions, hinge_values, done


def record_composite_trajectory_with_pd(
    trajectory_a: np.ndarray,
    trajectory_b: np.ndarray,
    output_path: str,
    *,
    seed: int = 0,
    kp: float = 10.0,
    kp_ori: float = 3.0,
    steps_per_waypoint: int = 10,
    hinge_open_threshold: float = 0.4,
    fps: int = 30,
    camera_name: str = "frontview",
    verbose: bool = True,
    task_name_a: str = "robosuite-open-place-door",
    task_name_b: str = "robosuite-open-place-cube",
    initial_item_pos_b: Optional[np.ndarray] = None,
) -> Tuple[RobosuiteExecutionResult, RobosuiteExecutionResult]:
    """Record two subtask trajectories sequentially in one environment.

    Creates a single environment matching subtask A's initial state, replays
    trajectory A, then continues in the same environment to replay trajectory B.
    All frames go into one MP4 file.

    Args:
        trajectory_a: (T1, 6+) waypoints for subtask A (e.g., open door).
        trajectory_b: (T2, 6+) waypoints for subtask B (e.g., place cube).
        output_path: Path for combined MP4 output.
        task_name_a: Task identifier for subtask A (determines env and replay logic).
        task_name_b: Task identifier for subtask B.
        initial_item_pos_b: (3,) cube position for subtask B. If None, inferred
            from trajectory B's grasp point.

    Returns:
        Tuple of (result_a, result_b) with per-subtask metrics.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    combo_key = (task_name_a, task_name_b)
    if combo_key not in _COMPOSITE_COMBOS:
        raise ValueError(
            f"Unsupported composite combination: {combo_key}. "
            f"Valid: {list(_COMPOSITE_COMBOS.keys())}"
        )

    total_waypoints = len(trajectory_a) + len(trajectory_b)
    env = _make_env(
        task_name_a, camera_name,
        horizon=total_waypoints * steps_per_waypoint + 1000,
        seed=seed,
    )

    writer = None
    try:
        np.random.seed(seed)
        obs = env.reset()
        initial_hinge = float(obs["hinge_qpos"])
        # Capture the home orientation once — this is the SAME R_home used
        # during data collection (env.reset() → robot at home pose).
        # All subtask trajectories store rotation deltas relative to R_home,
        # so we must use it as the reference for ALL subtasks.
        R_home = R.from_quat(obs["robot0_eef_quat"])

        if verbose:
            print(f"[Composite] task_a={task_name_a}, task_b={task_name_b}, "
                  f"initial_hinge={initial_hinge:.4f}")

        # Render initial frame
        frame = env.sim.render(width=640, height=480, camera_name=camera_name)
        writer = imageio.get_writer(output_path, fps=fps)
        writer.append_data(np.flip(frame, axis=0))

        # Place cube at its real position before subtask A so it's visible
        # on the shelf during door opening (matches triple composite behavior).
        if hasattr(env, "item"):
            if initial_item_pos_b is not None:
                _set_item_pos(env, np.asarray(initial_item_pos_b, dtype=np.float64))
            else:
                _set_item_pos(env, infer_item_pos_from_trajectory(trajectory_b))
            obs = env._get_observations()

        # ===== SUBTASK A =====
        if verbose:
            print(f"[Composite] Subtask A: {len(trajectory_a)} waypoints")

        obs, ee_a, hinge_a, done = _replay_subtask(
            trajectory_a, obs, env, R_home,
            kp=kp, kp_ori=kp_ori, steps_per_waypoint=steps_per_waypoint,
            writer=writer, camera_name=camera_name,
        )

        final_hinge_a = hinge_a[-1] if hinge_a else initial_hinge
        if task_name_a in ("robosuite-door-close", "robosuite-close-place-door"):
            openness_a = float(np.clip(1.0 - final_hinge_a / hinge_open_threshold, 0, 1))
        else:
            openness_a = float(np.clip(final_hinge_a / hinge_open_threshold, 0, 1))

        result_a = RobosuiteExecutionResult(
            initial_hinge=initial_hinge,
            final_hinge=final_hinge_a,
            openness=openness_a,
            steps=len(hinge_a),
            ee_trajectory=np.array(ee_a),
            hinge_trajectory=np.array(hinge_a),
        )

        if verbose:
            print(f"[Composite] Subtask A done: openness={openness_a:.3f}, "
                  f"steps={len(hinge_a)}")

        if done:
            # Environment horizon reached during subtask A — still return partial
            result_b = RobosuiteExecutionResult(
                initial_hinge=final_hinge_a, final_hinge=final_hinge_a,
                openness=0.0, steps=0,
                ee_trajectory=np.zeros((0, 3)),
                hinge_trajectory=np.zeros(0),
            )
            return result_a, result_b

        # ===== TRANSITION: prepare for subtask B (place) =====
        # Disable door collision so arm can pass through
        if hasattr(env, "disable_door_collision"):
            env.disable_door_collision()

        # Set cube position for place subtask
        cube_start = None
        door_pos_ref = None
        if hasattr(env, "item"):
            if initial_item_pos_b is None:
                raise ValueError(
                    "initial_item_pos_b is required for composite replay. "
                    "Pass the mean initial_item_pos from training data."
                )
            item_pos = np.asarray(initial_item_pos_b, dtype=np.float64)
            _set_item_pos(env, item_pos)
            obs = env._get_observations()
            cube_start = item_pos.copy()
            door_pos_ref = np.array(obs["door_pos"]).copy()
            if verbose:
                print(f"[Composite] Cube set to {item_pos}")

        # Align place trajectory to actual cube position
        if cube_start is not None:
            trajectory_b = align_place_trajectory(trajectory_b.copy(), cube_start)

        # ===== TRANSITION: move arm to subtask B's starting position =====
        target_start_b = trajectory_b[0, :3]
        # Use R_home for transition target: rotvec deltas were recorded
        # relative to R_home during collection, so the correct absolute
        # orientation at trajectory_b[0] is rotvec_delta * R_home.
        R_target_start = R.from_rotvec(trajectory_b[0, 3:6]) * R_home

        if verbose:
            eef_now = obs["robot0_eef_pos"]
            gap = np.linalg.norm(target_start_b - eef_now)
            print(f"[Composite] Transition: arm at {eef_now}, "
                  f"target {target_start_b}, gap={gap:.3f}m")

        obs = _transition_to_waypoint(
            target_start_b, R_target_start, obs, env,
            kp=kp, kp_ori=kp_ori,
            writer=writer, camera_name=camera_name,
        )

        hinge_at_transition = float(obs["hinge_qpos"])

        if verbose:
            eef_after = obs["robot0_eef_pos"]
            gap_after = np.linalg.norm(target_start_b - eef_after)
            print(f"[Composite] Transition done: arm at {eef_after}, "
                  f"gap={gap_after:.3f}m")

        # ===== SUBTASK B (place — no handle tracking) =====
        if verbose:
            print(f"[Composite] Subtask B: {len(trajectory_b)} waypoints")

        obs, ee_b, hinge_b, _ = _replay_subtask(
            trajectory_b, obs, env, R_home,
            kp=kp, kp_ori=kp_ori, steps_per_waypoint=steps_per_waypoint,
            writer=writer, camera_name=camera_name,
        )

        final_hinge_b = hinge_b[-1] if hinge_b else hinge_at_transition

        # Compute place openness = cube displacement toward target
        if cube_start is not None:
            cube_final = env.item_pos.copy()
            if task_name_b == "robosuite-open-place-cube":
                target_pos = np.array([-0.30, -0.20, cube_start[2]])
            else:
                target_pos = np.array([door_pos_ref[0], door_pos_ref[1], cube_start[2]])
            direction = target_pos - cube_start
            denom = np.dot(direction, direction)
            openness_b = 0.0 if denom < 1e-8 else float(np.clip(
                np.dot(cube_final - cube_start, direction) / denom, 0, 1
            ))
        else:
            openness_b = 0.0

        result_b = RobosuiteExecutionResult(
            initial_hinge=hinge_at_transition,
            final_hinge=final_hinge_b,
            openness=openness_b,
            steps=len(hinge_b),
            ee_trajectory=np.array(ee_b),
            hinge_trajectory=np.array(hinge_b),
        )

        if verbose:
            print(f"[Composite] Subtask B done: openness={openness_b:.3f}, "
                  f"steps={len(hinge_b)}")
            print(f"[Composite] Total steps: {len(hinge_a) + len(hinge_b)}")

        return result_a, result_b

    finally:
        if writer is not None:
            writer.close()
        env.close()


# ---------------------------------------------------------------------------
# Triple composite: replay three subtask trajectories in one env
# ---------------------------------------------------------------------------

_TRIPLE_COMPOSITE_COMBOS = {
    # (task_a, task_b, task_c) -> env task for _make_env
    (
        "robosuite-open-place-2x-door",
        "robosuite-open-place-2x-cube-a",
        "robosuite-open-place-2x-cube-b",
    ): "robosuite-open-place-2x-door",
}


def record_triple_composite_trajectory_with_pd(
    trajectory_a: np.ndarray,
    trajectory_b: np.ndarray,
    trajectory_c: np.ndarray,
    output_path: str,
    *,
    seed: int = 0,
    kp: float = 10.0,
    kp_ori: float = 3.0,
    steps_per_waypoint: int = 10,
    hinge_open_threshold: float = 1.0,
    fps: int = 30,
    camera_name: str = "frontview",
    verbose: bool = True,
    task_name_a: str = "robosuite-open-place-2x-door",
    task_name_b: str = "robosuite-open-place-2x-cube-a",
    task_name_c: str = "robosuite-open-place-2x-cube-b",
    initial_item_pos_b: Optional[np.ndarray] = None,
    initial_item_pos_c: Optional[np.ndarray] = None,
) -> Tuple[RobosuiteExecutionResult, RobosuiteExecutionResult, RobosuiteExecutionResult]:
    """Record three subtask trajectories sequentially in one environment.

    Creates a DoorWithTwoItemsPreOpened environment, replays trajectory A
    (open door), then B (place cube A), then C (place cube B). All frames
    go into one MP4 file.

    Args:
        trajectory_a: (T1, 6+) waypoints for subtask A (open door).
        trajectory_b: (T2, 6+) waypoints for subtask B (place cube A).
        trajectory_c: (T3, 6+) waypoints for subtask C (place cube B).
        output_path: Path for combined MP4 output.
        task_name_a/b/c: Task identifiers for each subtask.
        initial_item_pos_b: (3,) cube A position. If None, inferred from traj B.
        initial_item_pos_c: (3,) cube B position. If None, inferred from traj C.

    Returns:
        Tuple of (result_a, result_b, result_c) with per-subtask metrics.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    combo_key = (task_name_a, task_name_b, task_name_c)
    if combo_key not in _TRIPLE_COMPOSITE_COMBOS:
        raise ValueError(
            f"Unsupported triple composite combination: {combo_key}. "
            f"Valid: {list(_TRIPLE_COMPOSITE_COMBOS.keys())}"
        )

    total_waypoints = len(trajectory_a) + len(trajectory_b) + len(trajectory_c)
    env = _make_env(
        _TRIPLE_COMPOSITE_COMBOS[combo_key], camera_name,
        horizon=total_waypoints * steps_per_waypoint + 1500,
        seed=seed,
    )

    writer = None
    try:
        np.random.seed(seed)
        obs = env.reset()

        # Place both cubes at their training positions before any replay
        if hasattr(env, "item"):
            pos_b = (np.asarray(initial_item_pos_b, dtype=np.float64)
                     if initial_item_pos_b is not None
                     else infer_item_pos_from_trajectory(trajectory_b))
            _set_item_pos(env, pos_b)
        if hasattr(env, "item2"):
            pos_c = (np.asarray(initial_item_pos_c, dtype=np.float64)
                     if initial_item_pos_c is not None
                     else infer_item_pos_from_trajectory(trajectory_c))
            _set_item2_pos(env, pos_c)

        obs = env._get_observations()
        initial_hinge = float(obs["hinge_qpos"])
        # Capture R_home once — all subtask trajectories store rotation
        # deltas relative to this home orientation from env.reset().
        R_home = R.from_quat(obs["robot0_eef_quat"])

        if verbose:
            print(f"[Triple] task_a={task_name_a}, task_b={task_name_b}, "
                  f"task_c={task_name_c}, initial_hinge={initial_hinge:.4f}")

        # Render initial frame
        frame = env.sim.render(width=640, height=480, camera_name=camera_name)
        writer = imageio.get_writer(output_path, fps=fps)
        writer.append_data(np.flip(frame, axis=0))

        # ===== SUBTASK A (open door) =====
        if verbose:
            print(f"[Triple] Subtask A: {len(trajectory_a)} waypoints")

        obs, ee_a, hinge_a, done = _replay_subtask(
            trajectory_a, obs, env, R_home,
            kp=kp, kp_ori=kp_ori, steps_per_waypoint=steps_per_waypoint,
            writer=writer, camera_name=camera_name,
        )

        final_hinge_a = hinge_a[-1] if hinge_a else initial_hinge
        if task_name_a in ("robosuite-door-close", "robosuite-close-place-door"):
            openness_a = float(np.clip(1.0 - final_hinge_a / hinge_open_threshold, 0, 1))
        else:
            openness_a = float(np.clip(final_hinge_a / hinge_open_threshold, 0, 1))

        result_a = RobosuiteExecutionResult(
            initial_hinge=initial_hinge, final_hinge=final_hinge_a,
            openness=openness_a, steps=len(hinge_a),
            ee_trajectory=np.array(ee_a), hinge_trajectory=np.array(hinge_a),
        )

        if verbose:
            print(f"[Triple] Subtask A done: openness={openness_a:.3f}")

        _empty_result = lambda h: RobosuiteExecutionResult(
            initial_hinge=h, final_hinge=h, openness=0.0, steps=0,
            ee_trajectory=np.zeros((0, 3)), hinge_trajectory=np.zeros(0),
        )

        if done:
            return result_a, _empty_result(final_hinge_a), _empty_result(final_hinge_a)

        # ===== TRANSITION A→B: disable door, prepare cube A =====
        if hasattr(env, "disable_door_collision"):
            env.disable_door_collision()

        cube_a_start = env.item_pos.copy() if hasattr(env, "item") else None
        cube_b_start = env.item2_pos.copy() if hasattr(env, "item2") else None
        door_pos_ref = np.array(obs["door_pos"]).copy()
        hinge_after_open = float(obs["hinge_qpos"])
        # Compute placement target Y using door panel geometry (matching policy)
        panel_edge_y = door_pos_ref[1] + 0.22 * np.sin(hinge_after_open)
        near_door_y = panel_edge_y + 0.05  # PANEL_MARGIN

        # Align place trajectories to actual cube positions
        if cube_a_start is not None:
            trajectory_b = align_place_trajectory(trajectory_b.copy(), cube_a_start)
        if cube_b_start is not None:
            trajectory_c = align_place_trajectory(trajectory_c.copy(), cube_b_start)

        # ===== TRANSITION A→B: move arm to subtask B's starting position =====
        target_start_b = trajectory_b[0, :3]
        R_target_start_b = R.from_rotvec(trajectory_b[0, 3:6]) * R_home

        if verbose:
            eef_now = obs["robot0_eef_pos"]
            gap = np.linalg.norm(target_start_b - eef_now)
            print(f"[Triple] Transition A→B: arm at {eef_now}, "
                  f"target {target_start_b}, gap={gap:.3f}m")

        obs = _transition_to_waypoint(
            target_start_b, R_target_start_b, obs, env,
            kp=kp, kp_ori=kp_ori,
            writer=writer, camera_name=camera_name,
        )

        hinge_at_ab = float(obs["hinge_qpos"])

        if verbose:
            eef_after = obs["robot0_eef_pos"]
            gap_after = np.linalg.norm(target_start_b - eef_after)
            print(f"[Triple] Transition A→B done: gap={gap_after:.3f}m")
            print(f"[Triple] Subtask B: {len(trajectory_b)} waypoints")

        # ===== SUBTASK B (place cube A) =====
        obs, ee_b, hinge_b, done = _replay_subtask(
            trajectory_b, obs, env, R_home,
            kp=kp, kp_ori=kp_ori, steps_per_waypoint=steps_per_waypoint,
            writer=writer, camera_name=camera_name,
        )

        # Compute place openness for cube A (displacement toward door panel edge)
        if cube_a_start is not None:
            cube_a_final = env.item_pos.copy()
            target_pos_a = np.array([cube_a_start[0], near_door_y, cube_a_start[2]])
            direction_a = target_pos_a - cube_a_start
            denom_a = np.dot(direction_a, direction_a)
            openness_b = 0.0 if denom_a < 1e-8 else float(np.clip(
                np.dot(cube_a_final - cube_a_start, direction_a) / denom_a, 0, 1
            ))
        else:
            openness_b = 0.0

        result_b = RobosuiteExecutionResult(
            initial_hinge=hinge_at_ab,
            final_hinge=hinge_b[-1] if hinge_b else hinge_at_ab,
            openness=openness_b, steps=len(hinge_b),
            ee_trajectory=np.array(ee_b), hinge_trajectory=np.array(hinge_b),
        )

        if verbose:
            print(f"[Triple] Subtask B done: openness={openness_b:.3f}")

        if done:
            return result_a, result_b, _empty_result(hinge_b[-1] if hinge_b else hinge_at_ab)

        # ===== TRANSITION B→C: lift gripper, then move to subtask C start =====
        # Lift up after placing cube A to avoid dragging across the shelf
        eef_now = obs["robot0_eef_pos"].copy()
        lift_target = eef_now.copy()
        lift_target[2] += 0.10  # lift 10cm
        R_current_ori = R.from_quat(obs["robot0_eef_quat"])

        if verbose:
            print(f"[Triple] Lift after place A: {eef_now} → z+0.10")

        obs = _transition_to_waypoint(
            lift_target, R_current_ori, obs, env,
            kp=kp, kp_ori=kp_ori, max_steps=100,
            writer=writer, camera_name=camera_name,
        )

        target_start_c = trajectory_c[0, :3]
        R_target_start_c = R.from_rotvec(trajectory_c[0, 3:6]) * R_home

        if verbose:
            eef_now = obs["robot0_eef_pos"]
            gap = np.linalg.norm(target_start_c - eef_now)
            print(f"[Triple] Transition B→C: arm at {eef_now}, "
                  f"target {target_start_c}, gap={gap:.3f}m")

        obs = _transition_to_waypoint(
            target_start_c, R_target_start_c, obs, env,
            kp=kp, kp_ori=kp_ori,
            writer=writer, camera_name=camera_name,
        )

        hinge_at_bc = float(obs["hinge_qpos"])

        if verbose:
            eef_after = obs["robot0_eef_pos"]
            gap_after = np.linalg.norm(target_start_c - eef_after)
            print(f"[Triple] Transition B→C done: gap={gap_after:.3f}m")
            print(f"[Triple] Subtask C: {len(trajectory_c)} waypoints")

        # ===== SUBTASK C (place cube B) =====
        obs, ee_c, hinge_c, done = _replay_subtask(
            trajectory_c, obs, env, R_home,
            kp=kp, kp_ori=kp_ori, steps_per_waypoint=steps_per_waypoint,
            writer=writer, camera_name=camera_name,
        )

        # Compute place openness for cube B (displacement toward door panel edge)
        if cube_b_start is not None:
            cube_b_final = env.item2_pos.copy()
            target_pos_c = np.array([cube_b_start[0], near_door_y, cube_b_start[2]])
            direction_c = target_pos_c - cube_b_start
            denom_c = np.dot(direction_c, direction_c)
            openness_c = 0.0 if denom_c < 1e-8 else float(np.clip(
                np.dot(cube_b_final - cube_b_start, direction_c) / denom_c, 0, 1
            ))
        else:
            openness_c = 0.0

        result_c = RobosuiteExecutionResult(
            initial_hinge=hinge_at_bc,
            final_hinge=hinge_c[-1] if hinge_c else hinge_at_bc,
            openness=openness_c, steps=len(hinge_c),
            ee_trajectory=np.array(ee_c), hinge_trajectory=np.array(hinge_c),
        )

        if verbose:
            print(f"[Triple] Subtask C done: openness={openness_c:.3f}")
            print(f"[Triple] Total steps: {len(hinge_a) + len(hinge_b) + len(hinge_c)}")

        return result_a, result_b, result_c

    finally:
        if writer is not None:
            writer.close()
        env.close()
