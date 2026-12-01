"""Task configuration registry for all simulation environments.

Maps task names to environment-specific parameters (env name, joint name,
body name, object positions NPZ key, and expert policy class).
Supports MetaWorld, robosuite, and RoboCasa environments.
"""

from __future__ import annotations

import os
from typing import Dict, Any, Optional

import numpy as np
import mujoco


TASK_CONFIGS: Dict[str, Dict[str, Any]] = {
    "door-open": {
        "env_name": "door-open-v3",
        "joint_name": b"doorjoint",
        "body_name": b"door",
        "object_pos_key": "door_positions",
        "policy_cls": "SawyerDoorOpenV3Policy",
        "policy_module": "metaworld.policies.sawyer_door_open_v3_policy",
    },
    "window-open": {
        "env_name": "window-open-v3",
        "joint_name": b"window_slide",
        "body_name": b"window",
        "object_pos_key": "window_positions",
        "policy_cls": "SawyerWindowOpenV3Policy",
        "policy_module": "metaworld.policies.sawyer_window_open_v3_policy",
    },
    "drawer-close": {
        "env_name": "drawer-close-v3",
        "joint_name": b"goal_slidey",
        "body_name": b"drawer",
        "object_pos_key": "drawer_positions",
        "policy_cls": "SawyerDrawerCloseV3Policy",
        "policy_module": "metaworld.policies.sawyer_drawer_close_v3_policy",
    },
    "robosuite-door": {
        "env_type": "robosuite",
        "env_name": "Door",
        "robot": "Panda",
        "hinge_open_threshold": 0.4,
    },
    "robosuite-door-close": {
        "env_type": "robosuite",
        "env_name": "Door",
        "robot": "Panda",
        "hinge_open_threshold": 0.4,
    },
    "robosuite-close-place-cube": {
        "env_type": "robosuite",
        "env_name": "Door",
        "robot": "Panda",
        "hinge_open_threshold": 0.4,
    },
    "robosuite-close-place-door": {
        "env_type": "robosuite",
        "env_name": "Door",
        "robot": "Panda",
        "hinge_open_threshold": 0.4,
    },
    "robosuite-open-place-door": {
        "env_type": "robosuite",
        "env_name": "Door",
        "robot": "Panda",
        "hinge_open_threshold": 0.4,
    },
    "robosuite-open-place-cube": {
        "env_type": "robosuite",
        "env_name": "Door",
        "robot": "Panda",
        "hinge_open_threshold": 0.4,
    },
    "robosuite-open-place-2x-door": {
        "env_type": "robosuite",
        "env_name": "Door",
        "robot": "Panda",
        "hinge_open_threshold": 1.0,
    },
    "robosuite-open-place-2x-cube-a": {
        "env_type": "robosuite",
        "env_name": "Door",
        "robot": "Panda",
        "hinge_open_threshold": 1.0,
    },
    "robosuite-open-place-2x-cube-b": {
        "env_type": "robosuite",
        "env_name": "Door",
        "robot": "Panda",
        "hinge_open_threshold": 1.0,
    },
    "robocasa-fridge-open": {
        "env_type": "robocasa",
        "env_name": "OpenFridge",
        "robot": "PandaOmron",
    },
    "robocasa-dessert-upgrade": {
        "env_type": "robocasa",
        "env_name": "DessertUpgrade",
        "robot": "PandaOmron",
    },
    "robocasa-dessert-place": {
        "env_type": "robocasa",
        "env_name": "DessertUpgrade",
        "robot": "PandaOmron",
    },
}


def detect_task_from_npz(npz_path: str) -> str:
    """Infer task name from NPZ filename.

    Looks for known substrings like 'door_open', 'window_open', 'drawer_close'
    in the filename.

    Returns:
        Task name string (e.g. 'door-open', 'window-open', 'drawer-close').

    Raises:
        ValueError: If no known task can be detected.
    """
    basename = os.path.basename(npz_path).lower()
    mapping = {
        "robocasa_dessert_upgrade_c3_dessert": "robocasa-dessert-place",
        "robocasa_dessert_left": "robocasa-dessert-upgrade",
        "robocasa_dessert_right": "robocasa-dessert-upgrade",
        "robocasa_dessert_place": "robocasa-dessert-place",
        "robocasa_dessert_upgrade": "robocasa-dessert-upgrade",
        "robocasa_fridge_left": "robocasa-fridge-open",
        "robocasa_fridge_right": "robocasa-fridge-open",
        "robocasa_fridge_open": "robocasa-fridge-open",
        "robosuite_open_two": "robosuite-open-place-2x-door",
        "robosuite_place_two_a": "robosuite-open-place-2x-cube-a",
        "robosuite_place_two_b": "robosuite-open-place-2x-cube-b",
        "robosuite_open_composite": "robosuite-open-place-door",
        "robosuite_close_composite": "robosuite-close-place-door",
        "robosuite_place_open": "robosuite-open-place-cube",
        "robosuite_place": "robosuite-close-place-cube",
        "robosuite_door_close": "robosuite-door-close",
        "robosuite_door": "robosuite-door",
        "door_open": "door-open",
        "window_open": "window-open",
        "drawer_close": "drawer-close",
    }
    for pattern, task_name in mapping.items():
        if pattern in basename:
            return task_name
    raise ValueError(
        f"Cannot detect task from filename '{basename}'. "
        f"Expected one of: {list(mapping.keys())}"
    )


def get_task_config(task_name: str) -> Dict[str, Any]:
    """Get configuration dict for a task name.

    Raises:
        KeyError: If task_name is not in the registry.
    """
    if task_name not in TASK_CONFIGS:
        raise KeyError(
            f"Unknown task '{task_name}'. Available: {list(TASK_CONFIGS.keys())}"
        )
    return TASK_CONFIGS[task_name]


def fix_object_position(env, body_name: bytes, obj_pos: np.ndarray) -> None:
    """Fix an object's body position after environment reset.

    Generic version of fix_door_position that works for any MetaWorld task.
    Must be called after every env.reset().

    Args:
        env: MetaWorld environment (after reset).
        body_name: MuJoCo body name (e.g. b"door", b"window", b"drawer").
        obj_pos: Target position [x, y, z].
    """
    model, data = env.unwrapped.model, env.unwrapped.data
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        raise RuntimeError(f"Body {body_name!r} not found in model")
    model.body_pos[bid] = obj_pos
    mujoco.mj_forward(model, data)


def get_object_positions_from_npz(
    npz_data, task_name: str
) -> Optional[np.ndarray]:
    """Extract per-trajectory object positions from an NPZ file.

    Tries the task-specific key (e.g. 'window_positions') first, then
    falls back to legacy keys like 'door_positions' or 'door_pos'.

    Returns:
        (N, 3) array of positions, or None if not found.
    """
    cfg = get_task_config(task_name)
    pos_key = cfg.get("object_pos_key")

    if pos_key is None:
        return None

    if pos_key in npz_data.files:
        return npz_data[pos_key]

    # Legacy fallback for door-open
    if task_name == "door-open" and "door_pos" in npz_data.files:
        N = npz_data["trajectories"].shape[0]
        return np.tile(npz_data["door_pos"], (N, 1))

    return None
