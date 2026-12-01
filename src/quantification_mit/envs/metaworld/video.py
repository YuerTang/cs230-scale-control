"""Video recording for all MetaWorld trajectory execution.

Unified recorder that handles door-open, window-open, and drawer-close
using task-specific environment parameters from the registry.
"""

from __future__ import annotations
import os
from typing import Optional

import numpy as np
import gymnasium as gym
import mujoco
import imageio

from .environment import (
    FIXED_DOOR_POS,
    DEFAULT_PD_KP,
    DEFAULT_STEPS_PER_WAYPOINT,
    fix_door_position,
    compute_reference_opening_delta,
    _try_mj_name2id,
    _clip_action,
    get_task_env_params,
)
from .controller import PDExecutionResult
from quantification_mit.envs.registry import fix_object_position


def record_trajectory_with_pd(
    trajectory: np.ndarray,
    output_path: str,
    *,
    task_name: str = "door-open",
    seed: int = 0,
    obj_pos: Optional[np.ndarray] = None,
    kp: float = DEFAULT_PD_KP,
    steps_per_waypoint: int = DEFAULT_STEPS_PER_WAYPOINT,
    qpos0: Optional[np.ndarray] = None,
    qvel0: Optional[np.ndarray] = None,
    fps: int = 60,
    verbose: bool = True,
    reference_angles: Optional[tuple] = None,
    # Legacy compat: door_pos maps to obj_pos for door-open
    door_pos: Optional[np.ndarray] = None,
) -> PDExecutionResult:
    """Execute trajectory with PD controller and record video to MP4.

    Args:
        trajectory: (T, 6) array of waypoints.
        output_path: Path to save MP4 video.
        task_name: MetaWorld task name ("door-open", "window-open", "drawer-close").
        seed: Random seed for environment.
        obj_pos: Fixed object position. If None, uses task default.
        kp: Proportional gain.
        steps_per_waypoint: Simulation steps per waypoint.
        qpos0: Optional initial joint positions.
        qvel0: Optional initial joint velocities.
        fps: Video frame rate.
        verbose: Whether to print progress.
        reference_angles: (a0_ref, aS_ref) tuple for openness normalization.
        door_pos: Legacy alias for obj_pos (door-open only).

    Returns:
        PDExecutionResult with execution data.
    """
    params = get_task_env_params(task_name)
    env_name = params["env_name"]
    joint_name = params["joint_name"]
    body_name = params["body_name"]
    default_pos = params["default_pos"]

    # Handle legacy door_pos parameter
    if obj_pos is None and door_pos is not None:
        obj_pos = door_pos
    if obj_pos is None:
        obj_pos = default_pos

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    np.random.seed(seed)
    env = gym.make("Meta-World/MT1", env_name=env_name, render_mode="rgb_array")

    writer = None
    try:
        obs, _ = env.reset(seed=int(seed))
        model, data = env.unwrapped.model, env.unwrapped.data

        fix_object_position(env, body_name, obj_pos)

        if qpos0 is not None and qvel0 is not None:
            data.qpos[:] = np.asarray(qpos0, dtype=np.float64)
            data.qvel[:] = np.asarray(qvel0, dtype=np.float64)
            mujoco.mj_forward(model, data)

        ee_sid = _try_mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, b"rightEndEffector")
        if ee_sid < 0:
            ee_sid = _try_mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, b"right_end_effector")
        hinge_jid = _try_mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        hinge_adr = model.jnt_qposadr[hinge_jid] if hinge_jid >= 0 else None

        initial_angle = float(data.qpos[hinge_adr]) if hinge_adr is not None else 0.0

        frame = env.render()
        if frame is not None:
            writer = imageio.get_writer(output_path, fps=fps)
            writer.append_data(frame)

        ee_positions = []
        angles = []
        actions_taken = []

        T = len(trajectory)
        if verbose:
            print(f"[Record {task_name}] {T} waypoints -> {output_path}")

        for t in range(T - 1):
            target = trajectory[t + 1][:3]

            for step in range(steps_per_waypoint):
                actual_ee = data.site_xpos[ee_sid].copy() if ee_sid >= 0 else np.zeros(3)
                error = target - actual_ee
                action = np.concatenate([kp * error, [1.0]])
                action = np.clip(action, -1.0, 1.0)

                obs, _, terminated, truncated, _ = env.step(action)

                frame = env.render()
                if frame is not None and writer is not None:
                    writer.append_data(frame)

                ee_positions.append(actual_ee.copy())
                if hinge_adr is not None:
                    angles.append(float(data.qpos[hinge_adr]))
                actions_taken.append(action.copy())

                if terminated or truncated:
                    break

            if terminated or truncated:
                break

        final_angle = angles[-1] if angles else initial_angle

        if reference_angles is not None:
            a0_ref, aS_ref = reference_angles
        else:
            a0_ref, aS_ref, _ = compute_reference_opening_delta(
                seed=seed, qpos0=qpos0, qvel0=qvel0, door_pos=obj_pos,
                env_name=env_name, joint_name=joint_name, body_name=body_name,
            )
        denom = aS_ref - a0_ref
        openness = float(np.clip((final_angle - a0_ref) / denom, 0, 1)) if abs(denom) > 1e-8 else 0.0

        if verbose:
            print(f"[Record {task_name}] Done. openness={openness:.4f}")

        return PDExecutionResult(
            initial_angle=initial_angle,
            final_angle=final_angle,
            openness=openness,
            steps=len(angles),
            ee_trajectory=np.array(ee_positions),
            angle_trajectory=np.array(angles),
            actions=np.array(actions_taken),
        )

    finally:
        if writer is not None:
            writer.close()
        env.close()


def record_actions_to_mp4(
    actions: np.ndarray,
    out_path: str,
    *,
    seed: int = 0,
    qpos0: Optional[np.ndarray] = None,
    qvel0: Optional[np.ndarray] = None,
    custom_timestep: Optional[float] = 0.01,
    fps: int = 60,
    door_pos: Optional[np.ndarray] = None,
) -> None:
    """Record action execution to MP4 video (legacy, door-open only)."""
    if door_pos is None:
        door_pos = FIXED_DOOR_POS

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.random.seed(seed)
    env = gym.make("Meta-World/MT1", env_name="door-open-v3", render_mode="rgb_array")
    writer = None
    try:
        _, _ = env.reset(seed=int(seed))
        model, data = env.unwrapped.model, env.unwrapped.data

        fix_door_position(env, door_pos)

        if custom_timestep is not None:
            model.opt.timestep = float(custom_timestep)
        if (qpos0 is not None) and (qvel0 is not None):
            data.qpos[:] = np.asarray(qpos0, dtype=np.float64)
            data.qvel[:] = np.asarray(qvel0, dtype=np.float64)
            mujoco.mj_forward(model, data)
        frame = env.render()
        if frame is not None:
            writer = imageio.get_writer(out_path, fps=int(fps))
            writer.append_data(frame)
        for a in np.asarray(actions, dtype=np.float32):
            a = _clip_action(a, env.action_space)
            _, _, terminated, truncated, _ = env.step(a)
            frame = env.render()
            if frame is not None and writer is not None:
                writer.append_data(frame)
            if terminated or truncated:
                break
    finally:
        if writer is not None:
            writer.close()
        env.close()
