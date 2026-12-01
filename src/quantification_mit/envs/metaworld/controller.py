"""Closed-loop PD controllers for all MetaWorld tasks.

Unified controller that handles door-open, window-open, and drawer-close
using task-specific environment parameters from the registry.
"""

from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import gymnasium as gym
import mujoco

from .environment import (
    FIXED_DOOR_POS,
    DEFAULT_PD_KP,
    DEFAULT_STEPS_PER_WAYPOINT,
    fix_door_position,
    compute_reference_opening_delta,
    _try_mj_name2id,
    _clip_action,
    features_from_waypoints,
    get_task_env_params,
)
from quantification_mit.envs.registry import fix_object_position


@dataclass
class PDExecutionResult:
    """Result from closed-loop PD trajectory execution."""
    initial_angle: float
    final_angle: float
    openness: float  # Normalized [0, 1]
    steps: int
    ee_trajectory: np.ndarray  # (steps, 3)
    angle_trajectory: np.ndarray  # (steps,)
    actions: np.ndarray  # (steps, 4)


def execute_trajectory_with_pd(
    trajectory: np.ndarray,
    *,
    task_name: str = "door-open",
    seed: int = 0,
    obj_pos: Optional[np.ndarray] = None,
    kp: float = DEFAULT_PD_KP,
    steps_per_waypoint: int = DEFAULT_STEPS_PER_WAYPOINT,
    qpos0: Optional[np.ndarray] = None,
    qvel0: Optional[np.ndarray] = None,
    render: bool = False,
    playback_fps: int = 60,
    pause_end: float = 0.0,
    reference_angles: Optional[Tuple[float, float]] = None,
    verbose: bool = True,
    # Legacy compat: door_pos maps to obj_pos for door-open
    door_pos: Optional[np.ndarray] = None,
) -> PDExecutionResult:
    """Execute trajectory using closed-loop PD controller.

    This is the RECOMMENDED method for executing trajectories. The controller
    tracks waypoints using actual robot state feedback, making it robust to
    trajectory resampling artifacts and small perturbations.

    Args:
        trajectory: (T, 6) array of [x, y, z, roll, pitch, yaw] waypoints.
        task_name: MetaWorld task name ("door-open", "window-open", "drawer-close").
        seed: Random seed for environment.
        obj_pos: Fixed object position [x, y, z]. If None, uses task default.
        kp: Proportional gain for PD controller (default 10.0).
        steps_per_waypoint: Simulation steps per trajectory waypoint (default 10).
        qpos0: Optional initial joint positions to restore.
        qvel0: Optional initial joint velocities to restore.
        render: Whether to render the environment.
        playback_fps: Frames per second for rendering.
        pause_end: Seconds to pause at end of execution.
        reference_angles: (a0_ref, aS_ref) tuple for openness normalization.
        verbose: Whether to print progress messages.
        door_pos: Legacy alias for obj_pos (door-open only).

    Returns:
        PDExecutionResult with execution data including openness.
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

    np.random.seed(seed)
    env = gym.make(
        "Meta-World/MT1",
        env_name=env_name,
        render_mode="rgb_array" if render else None
    )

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

        ee_positions = []
        angles = []
        actions_taken = []

        T = len(trajectory)
        total_steps = (T - 1) * steps_per_waypoint

        if verbose:
            print(f"[PD Execute {task_name}] {T} waypoints x {steps_per_waypoint} steps = {total_steps} total steps")

        for t in range(T - 1):
            target = trajectory[t + 1][:3]

            for step in range(steps_per_waypoint):
                actual_ee = data.site_xpos[ee_sid].copy() if ee_sid >= 0 else np.zeros(3)
                error = target - actual_ee
                action_xyz = kp * error
                action = np.concatenate([action_xyz, [1.0]])
                action = np.clip(action, -1.0, 1.0)

                obs, _, terminated, truncated, info = env.step(action)

                ee_positions.append(actual_ee.copy())
                if hinge_adr is not None:
                    angles.append(float(data.qpos[hinge_adr]))
                actions_taken.append(action.copy())

                if render:
                    env.render()
                    time.sleep(1.0 / float(playback_fps))

                if terminated or truncated:
                    break

            if terminated or truncated:
                if verbose:
                    print(f"  Early termination at waypoint {t}")
                break

            if verbose and (t + 1) % 10 == 0:
                current_angle = angles[-1] if angles else 0.0
                if task_name == "door-open":
                    print(f"  Waypoint {t+1}/{T-1} | door={np.degrees(current_angle):.1f} deg")
                else:
                    print(f"  Waypoint {t+1}/{T-1} | {task_name}={current_angle:.4f}")

        final_angle = angles[-1] if angles else initial_angle

        if render and pause_end > 0:
            if verbose:
                if task_name == "door-open":
                    print(f"[Pause] {pause_end:.1f}s to inspect final: {np.degrees(final_angle):.1f} deg")
                else:
                    print(f"[Pause] {pause_end:.1f}s to inspect final: {final_angle:.4f}")
            time.sleep(pause_end)

        if reference_angles is not None:
            a0_ref, aS_ref = reference_angles
        else:
            a0_ref, aS_ref, _ = compute_reference_opening_delta(
                seed=seed, qpos0=qpos0, qvel0=qvel0, door_pos=obj_pos,
                env_name=env_name, joint_name=joint_name, body_name=body_name,
            )

        denom = aS_ref - a0_ref
        if abs(denom) > 1e-8:
            openness = float(np.clip((final_angle - a0_ref) / denom, 0, 1))
        else:
            openness = 0.0

        if verbose:
            print(f"[PD Complete {task_name}] steps={len(angles)}, openness={openness:.4f}, "
                  f"angle={'%.1f deg' % np.degrees(final_angle) if task_name == 'door-open' else '%.4f' % final_angle}")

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
        env.close()


# ---------------------------------------------------------------------------
# Legacy functions (door-open only)
# ---------------------------------------------------------------------------

def trajectory_to_actions(
    trajectory: np.ndarray,
    *,
    tracker: Optional[Any] = None,
    seed: int = 0,
    qpos0: Optional[np.ndarray] = None,
    qvel0: Optional[np.ndarray] = None,
    custom_timestep: Optional[float] = 0.01,
    door_pos: Optional[np.ndarray] = None,
    kp: float = DEFAULT_PD_KP,
    verbose: bool = True,
) -> np.ndarray:
    """Convert trajectory waypoints to actions (legacy function, door-open only).

    Note: For better results, use execute_trajectory_with_pd() instead.

    Returns:
        (T-1, 4) array of actions.
    """
    if door_pos is None:
        door_pos = FIXED_DOOR_POS

    np.random.seed(seed)
    env = gym.make("Meta-World/MT1", env_name="door-open-v3", render_mode=None)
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
        ee_sid = _try_mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, b"rightEndEffector")
        if ee_sid < 0:
            ee_sid = _try_mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, b"right_end_effector")
        action_dim = env.action_space.shape[0]
        actions: List[np.ndarray] = []
        T = len(trajectory)
        use_tracker = tracker is not None
        if verbose:
            print(f"[Generate] Converting {T-1} waypoints using "
                  f"{'tracker' if use_tracker else f'PD (kp={kp})'}")
        for t in range(T - 1):
            curr = trajectory[t][:3].astype(np.float64)
            nxt = trajectory[t + 1][:3].astype(np.float64)
            ee = data.site_xpos[ee_sid].copy() if ee_sid >= 0 else np.zeros(3)
            if use_tracker:
                xin = features_from_waypoints(curr, nxt).reshape(1, -1)
                a = tracker.predict(xin)[0]
            else:
                a = np.zeros(action_dim, dtype=np.float32)
                a[:3] = kp * (nxt - ee)
                a[3:4] = 1.0
            a = _clip_action(a, env.action_space)
            actions.append(a)
            _, _, terminated, truncated, _ = env.step(a)
            if verbose and (t % 100 == 0):
                print(f"  Generated {t}/{T-1} actions...")
            if terminated or truncated:
                if verbose:
                    print(f"  Early termination at step {t}")
                break
        if verbose:
            print(f"[Generate] Complete! Generated {len(actions)} actions")
        return np.asarray(actions, dtype=np.float32)
    finally:
        env.close()


def execute_action(
    actions: np.ndarray,
    *,
    seed: int = 0,
    render: bool = True,
    qpos0: Optional[np.ndarray] = None,
    qvel0: Optional[np.ndarray] = None,
    custom_timestep: Optional[float] = 0.01,
    playback_fps: int = 60,
    pause_end: float = 3.0,
    return_stats: bool = False,
    door_pos: Optional[np.ndarray] = None,
    verbose: bool = True,
) -> Optional[Dict[str, Any]]:
    """Execute actions with exact state restoration (legacy, door-open only).

    Note: For trajectory execution, prefer execute_trajectory_with_pd().
    """
    if door_pos is None:
        door_pos = FIXED_DOOR_POS

    np.random.seed(seed)
    env = gym.make("Meta-World/MT1", env_name="door-open-v3",
                   render_mode="rgb_array" if render else None)
    try:
        obs, info = env.reset(seed=seed)
        model, data = env.unwrapped.model, env.unwrapped.data

        fix_door_position(env, door_pos)

        if custom_timestep is not None:
            model.opt.timestep = float(custom_timestep)

        if (qpos0 is not None) and (qvel0 is not None):
            data.qpos[:] = np.asarray(qpos0, dtype=np.float64)
            data.qvel[:] = np.asarray(qvel0, dtype=np.float64)
            mujoco.mj_forward(model, data)
            obs = env.unwrapped._get_obs()

        ee_sid = _try_mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, b"rightEndEffector")
        hinge_jid = _try_mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, b"doorjoint")
        hinge_adr = model.jnt_qposadr[hinge_jid] if hinge_jid >= 0 else None

        actions = np.asarray(actions, dtype=np.float32)
        if return_stats:
            obs_buf, rew_buf, ee_buf, ang_buf = [], [], [], []

        success_steps = 0
        if verbose:
            print(f"[Execute] Running {len(actions)} actions...")

        for step_idx, action in enumerate(actions):
            action = _clip_action(action, env.action_space)
            obs, reward, terminated, truncated, info = env.step(action)

            if render:
                env.render()
                time.sleep(1.0 / float(playback_fps))

            if return_stats:
                obs_buf.append(obs)
                rew_buf.append(reward)
                if ee_sid >= 0:
                    ee_buf.append(data.site_xpos[ee_sid].copy())
                if hinge_adr is not None:
                    ang_buf.append(float(data.qpos[hinge_adr]))

            if info.get("success", False):
                success_steps += 1

            if terminated or truncated:
                if verbose:
                    print("  Episode terminated/truncated")
                break

        if render and pause_end > 0:
            final_angle = float(data.qpos[hinge_adr]) if hinge_adr is not None else 0.0
            if verbose:
                print(f"[Pause] {pause_end:.1f}s to inspect final: {np.degrees(final_angle):.1f} deg")
            time.sleep(pause_end)

        if not return_stats:
            return None

        final_angle = float(data.qpos[hinge_adr]) if hinge_adr is not None else 0.0
        return {
            "steps": len(actions),
            "success_steps": success_steps,
            "final_door_angle": final_angle,
            "observations": np.array(obs_buf) if obs_buf else None,
            "rewards": np.array(rew_buf) if rew_buf else None,
            "ee_positions": np.array(ee_buf) if ee_buf else None,
            "door_angles": np.array(ang_buf) if ang_buf else None,
        }
    finally:
        env.close()
