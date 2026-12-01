"""MuJoCo environment setup utilities for MetaWorld tasks.

Provides functions for fixing object positions and computing reference
angles needed for reproducible trajectory execution.
"""

from __future__ import annotations
from typing import Optional, Tuple

import numpy as np
import gymnasium as gym
import mujoco
from quantification_mit.envs.registry import fix_object_position, get_task_config

# MetaWorld randomizes door position on reset. For reproducible execution,
# we fix the door at this position (matches data collection).
FIXED_DOOR_POS = np.array([0.05, 0.90, 0.15])

# Closed-loop PD controller parameters (tuned for T=50 resampled trajectories)
DEFAULT_PD_KP = 10.0
DEFAULT_STEPS_PER_WAYPOINT = 10

# Default object positions per task
FIXED_WINDOW_POS = np.array([0.05, 0.90, 0.15])
FIXED_DRAWER_POS = np.array([0.05, 0.90, 0.15])

# Task-specific constants
TASK_ENV_PARAMS = {
    "door-open": {
        "env_name": "door-open-v3",
        "joint_name": b"doorjoint",
        "body_name": b"door",
        "default_pos": FIXED_DOOR_POS,
    },
    "window-open": {
        "env_name": "window-open-v3",
        "joint_name": b"window_slide",
        "body_name": b"window",
        "default_pos": FIXED_WINDOW_POS,
    },
    "drawer-close": {
        "env_name": "drawer-close-v3",
        "joint_name": b"goal_slidey",
        "body_name": b"drawer",
        "default_pos": FIXED_DRAWER_POS,
    },
}


def get_task_env_params(task_name: str) -> dict:
    """Get MetaWorld env parameters for a task. Falls back to door-open."""
    return TASK_ENV_PARAMS.get(task_name, TASK_ENV_PARAMS["door-open"])


def fix_door_position(
    env, door_pos: np.ndarray = FIXED_DOOR_POS
) -> None:
    """Fix door body position after environment reset.

    IMPORTANT: Must be called after every env.reset()!

    MetaWorld randomizes door position on reset, which makes trajectories
    non-reproducible. This function locks the door at a fixed position.
    """
    fix_object_position(env, b"door", door_pos)


def _hinge_jid_adr(model, name: bytes = b"doorjoint"):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise RuntimeError(f"Joint {name!r} not found")
    return jid, int(model.jnt_qposadr[jid])


def _get_angle_rad(data, adr: int) -> float:
    return float(data.qpos[adr])


def _try_mj_name2id(model, obj_type, name_bytes) -> int:
    try:
        return mujoco.mj_name2id(model, obj_type, name_bytes)
    except Exception:
        return -1


def _clip_action(action: np.ndarray, space) -> np.ndarray:
    if hasattr(space, "low") and hasattr(space, "high"):
        return np.clip(action, space.low, space.high)
    return np.clip(action, -1.0, 1.0)


def compute_reference_opening_delta(
    *,
    seed: int,
    qpos0,
    qvel0,
    timestep: float = 0.01,
    max_steps: int = 600,
    joint_name: bytes = b"doorjoint",
    door_pos: Optional[np.ndarray] = None,
    env_name: str = "door-open-v3",
    body_name: bytes = b"door",
    policy_cls: Optional[str] = None,
    policy_module: Optional[str] = None,
) -> tuple[float, float, float]:
    """Compute reference opening angles by running expert policy.

    Returns:
        Tuple of (initial_angle, final_angle, delta).
    """
    if door_pos is None:
        door_pos = FIXED_DOOR_POS

    if policy_cls is None or policy_module is None:
        task_name = env_name.replace("-v3", "")
        cfg = get_task_config(task_name)
        if policy_cls is None:
            policy_cls = cfg["policy_cls"]
        if policy_module is None:
            policy_module = cfg["policy_module"]

    import importlib
    mod = importlib.import_module(policy_module)
    PolicyClass = getattr(mod, policy_cls)

    env = gym.make("Meta-World/MT1", env_name=env_name, render_mode=None)
    try:
        policy = PolicyClass()
        obs, _ = env.reset(seed=int(seed))
        model, data = env.unwrapped.model, env.unwrapped.data

        fix_object_position(env, body_name, door_pos)

        if timestep is not None:
            model.opt.timestep = float(timestep)
        if qpos0 is not None and qvel0 is not None:
            data.qpos[:] = np.asarray(qpos0, dtype=np.float64)
            data.qvel[:] = np.asarray(qvel0, dtype=np.float64)
            mujoco.mj_forward(model, data)
        _, adr = _hinge_jid_adr(model, joint_name)
        a0 = _get_angle_rad(data, adr)
        aS = a0
        for _ in range(int(max_steps)):
            action = np.clip(policy.get_action(obs), -1.0, 1.0)
            obs, reward, terminated, truncated, info = env.step(action)
            aS = _get_angle_rad(data, adr)
            if int(info.get("success", 0)) == 1:
                break
            if terminated or truncated:
                break
        denom = float(aS - a0)
        return a0, aS, denom
    finally:
        env.close()


def openness_exec_vs_dataset_norm(aT_rad: float, a0_ref: float, denom_ref: float) -> float:
    if not (np.isfinite(denom_ref) and abs(denom_ref) > 1e-8):
        return 0.0
    val = (aT_rad - a0_ref) / denom_ref
    return float(np.clip(val, 0.0, 1.0))


def features_from_waypoints(curr_pos3: np.ndarray, next_pos3: np.ndarray) -> np.ndarray:
    vel = next_pos3 - curr_pos3
    return np.concatenate([curr_pos3, next_pos3, vel], axis=0)
