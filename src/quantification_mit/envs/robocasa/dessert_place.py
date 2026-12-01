"""Video recording for RoboCasa DessertPlace (single-dessert placement).

Uses RoboCasa's offscreen renderer to produce MP4 videos of trajectory replay.
Based on video_robocasa_dessert_upgrade.py but with distance-based completion
(dessert1-to-tray distance) instead of discrete check_obj_in_receptacle.

The PD controller replays waypoints using PandaOmron's 11D action space:
  arm_pos(3) + arm_ori(3) + gripper(1) + base(3) + torso(1)

Completion metric: 1 - dist(dessert1, tray) / initial_dist.
"""

from __future__ import annotations

import gzip
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import imageio
from scipy.spatial.transform import Rotation as R


@dataclass
class RoboCasaExecutionResult:
    """Result from trajectory execution in RoboCasa."""

    initial_qpos: float
    final_qpos: float
    openness: float  # completion normalized [0, 1]
    steps: int
    ee_trajectory: np.ndarray  # (steps, 3)


class _BaseFreezer:
    """Locks Omron base joints to prevent sliding from arm reactive forces."""

    BASE_DAMPING = 100000.0

    def __init__(self, env):
        self._env = env
        self._joints = []
        for i in range(env.sim.model.njnt):
            name = env.sim.model.joint_id2name(i)
            if "mobilebase" in name:
                qpos_addr = env.sim.model.get_joint_qpos_addr(name)
                qvel_addr = env.sim.model.get_joint_qvel_addr(name)
                self._joints.append((qpos_addr, qvel_addr))
                env.sim.model.dof_damping[qvel_addr] = self.BASE_DAMPING
        self._init_qpos = []
        for qpos_addr, _ in self._joints:
            self._init_qpos.append(env.sim.data.qpos[qpos_addr].copy())

    def freeze(self):
        """Reset base joints to initial positions. Call after every env.step()."""
        for (qpos_addr, qvel_addr), init_qpos in zip(self._joints, self._init_qpos):
            self._env.sim.data.qpos[qpos_addr] = init_qpos
            self._env.sim.data.qvel[qvel_addr] = 0.0


def _binarize_gripper(trajectory: np.ndarray) -> np.ndarray:
    """Snap gripper column (dim 6) to {-1, +1}."""
    if trajectory.shape[1] >= 7:
        trajectory[:, 6] = np.where(trajectory[:, 6] > 0, 1.0, -1.0)
    return trajectory


def _make_env(camera_name: str, horizon: int, seed: int):
    """Create DessertUpgrade env with PandaOmron and offscreen rendering."""
    import importlib
    import sys

    import robosuite
    # Patch _destroy_sim for robosuite 1.5.2 compatibility
    _base_cls = robosuite.environments.base.MujocoEnv
    if not hasattr(_base_cls, '_destroy_sim_patched'):
        _orig_destroy = _base_cls._destroy_sim
        def _safe_destroy(self):
            if not hasattr(self, "sim"):
                self.sim = None
            _orig_destroy(self)
        _base_cls._destroy_sim = _safe_destroy
        _base_cls._destroy_sim_patched = True

    # scripts/robocasa/ directory can shadow the real robocasa package when
    # running from scripts/5_evaluate_models.py. Guard against that.
    robocasa_mod = sys.modules.get("robocasa")
    if robocasa_mod is None or not hasattr(robocasa_mod, "make"):
        sys.modules.pop("robocasa", None)
        orig_path = sys.path[:]
        sys.path = [p for p in sys.path if not p.endswith("/scripts") and not p.endswith("\\scripts")]
        try:
            robocasa_mod = importlib.import_module("robocasa")
        finally:
            sys.path = orig_path
        sys.modules["robocasa"] = robocasa_mod

    import robocasa  # noqa: F811 — now guaranteed to be the real package
    from robosuite.controllers import load_composite_controller_config

    cc = load_composite_controller_config(controller="BASIC", robot="PandaOmron")
    env = robocasa.make(
        "DessertUpgrade",
        robots="PandaOmron",
        controller_configs=cc,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=False,
        camera_names=[camera_name],
        camera_heights=480,
        camera_widths=640,
        horizon=horizon,
        seed=seed,
        ignore_done=True,
        control_freq=20,
    )

    return env


def _reset_to_demo(env, demo_dir, ep_index):
    """Reset environment to match a specific demo episode's kitchen layout."""
    ep_dir = Path(demo_dir) / "extras" / f"episode_{ep_index:06d}"
    if not ep_dir.exists():
        raise FileNotFoundError(f"Demo episode dir not found: {ep_dir}")

    with open(ep_dir / "ep_meta.json") as f:
        ep_meta = json.load(f)

    if hasattr(env, "set_ep_meta"):
        env.set_ep_meta(ep_meta)
    return env.reset()


def _get_dessert_tray_dist(env):
    """Get current distance between dessert1 and receptacle (tray) bodies."""
    model = env.sim.model
    data = env.sim.data

    d1_id = None
    r_id = None
    for i in range(model.nbody):
        name = model.body_id2name(i)
        if name and "dessert1" in name.lower() and d1_id is None:
            d1_id = i
        if name and "receptacle" in name.lower() and r_id is None:
            r_id = i

    if d1_id is None or r_id is None:
        return None

    d1_pos = data.body_xpos[d1_id]
    r_pos = data.body_xpos[r_id]
    return float(np.linalg.norm(d1_pos - r_pos))


def record_trajectory_with_pd(
    trajectory: np.ndarray,
    output_path: str,
    *,
    seed: int = 0,
    kp: float = 5.0,
    kp_ori: float = 3.0,
    steps_per_waypoint: int = 10,
    fps: int = 30,
    camera_name: str = "robot0_agentview_center",
    verbose: bool = True,
    # Accept and ignore kwargs from other task types for compatibility
    task_name: Optional[str] = None,
    door_pos: Optional[np.ndarray] = None,
    obj_pos: Optional[np.ndarray] = None,
    qpos0: Optional[np.ndarray] = None,
    qvel0: Optional[np.ndarray] = None,
    initial_item_pos: Optional[np.ndarray] = None,
    hinge_open_threshold: Optional[float] = None,
    demo_dir: Optional[str] = None,
    ep_index: Optional[int] = None,
) -> RoboCasaExecutionResult:
    """Execute trajectory in RoboCasa DessertUpgrade and record video.

    Completion is measured by dessert1-to-tray distance reduction.

    Args:
        trajectory: (T, 6+) waypoints [x, y, z, rx, ry, rz, (gripper)].
        output_path: Path for MP4 output.
        seed: Random seed for env reset.
        kp: Position proportional gain.
        kp_ori: Orientation proportional gain.
        steps_per_waypoint: Sim steps per trajectory waypoint.
        fps: Video frame rate.
        camera_name: Camera for rendering.
        verbose: Print progress info.
        demo_dir: Path to lerobot demo directory (for resetting to correct kitchen).
        ep_index: Episode index within demo_dir to reset to.

    Returns:
        RoboCasaExecutionResult with completion and step count.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    env = _make_env(
        camera_name, horizon=len(trajectory) * steps_per_waypoint + 500, seed=seed,
    )

    writer = None
    try:
        np.random.seed(seed)

        # Reset to matching demo kitchen if metadata available
        if demo_dir is not None and ep_index is not None:
            obs = _reset_to_demo(env, demo_dir, ep_index)
            if verbose:
                print(f"[Record DessertPlace] Reset to demo ep={ep_index}")
        else:
            obs = env.reset()

        R_initial = R.from_quat(obs["robot0_eef_quat"])

        # Measure initial dessert1-to-tray distance
        initial_dist = _get_dessert_tray_dist(env)
        if initial_dist is None:
            initial_dist = 1.0  # fallback
        if verbose:
            print(f"[Record DessertPlace] initial dessert1-tray dist={initial_dist:.4f}m")

        # Frame transform: BASIC composite controller uses input_ref_frame="base"
        arm_ctrl = env.robots[0].composite_controller.part_controllers["right"]
        origin_ori = arm_ctrl.origin_ori.copy()

        # Freeze Omron base to prevent sliding from arm reactive forces
        freezer = _BaseFreezer(env)

        # Render initial frame
        frame = env.sim.render(width=640, height=480, camera_name=camera_name)
        frame = np.flip(frame, axis=0)
        writer = imageio.get_writer(output_path, fps=fps)
        writer.append_data(frame)

        trajectory = _binarize_gripper(trajectory.copy())
        T = len(trajectory)
        has_gripper_dim = trajectory.shape[1] >= 7

        ee_positions = []
        done = False

        if verbose:
            print(f"[Record DessertPlace] {T} waypoints -> {output_path}, "
                  f"kp_pos={kp}, kp_ori={kp_ori}")

        for t in range(T - 1):
            target_xyz = trajectory[t + 1][:3]
            R_target = R.from_rotvec(trajectory[t + 1][3:6]) * R_initial

            # Gripper: use stored command if available, else default open
            if has_gripper_dim:
                gripper_val = 1.0 if trajectory[t + 1, 6] > 0 else -1.0
            else:
                gripper_val = -1.0  # default: gripper open

            for step in range(steps_per_waypoint):
                eef = obs["robot0_eef_pos"]
                pos_error_world = target_xyz - eef

                R_current = R.from_quat(obs["robot0_eef_quat"])
                R_error = R_target * R_current.inv()
                ori_error_world = R_error.as_rotvec()

                # Transform world-frame errors to arm base frame
                pos_error_base = origin_ori.T @ pos_error_world
                ori_error_base = origin_ori.T @ ori_error_world

                # 11D action: arm(6) + gripper(1) + base(3) + torso(1)
                action = np.zeros(11)
                action[:3] = np.clip(kp * pos_error_base, -1, 1)
                action[3:6] = np.clip(kp_ori * ori_error_base, -1, 1)
                action[6] = gripper_val
                # base [7:10] and torso [10] stay zero

                obs, _, done, _ = env.step(action)
                freezer.freeze()

                if step % 2 == 0:
                    frame = env.sim.render(
                        width=640, height=480, camera_name=camera_name,
                    )
                    frame = np.flip(frame, axis=0)
                    writer.append_data(frame)

                ee_positions.append(eef.copy())

                if done:
                    break
            if done:
                break

        # Measure final distance-based completion
        final_dist = _get_dessert_tray_dist(env)
        if final_dist is None:
            final_dist = initial_dist

        if initial_dist > 0.01:
            completion = float(np.clip(1.0 - final_dist / initial_dist, 0.0, 1.0))
        else:
            completion = 1.0

        if verbose:
            print(f"[Record DessertPlace] Done. completion={completion:.4f}, "
                  f"dist: {initial_dist:.4f} -> {final_dist:.4f}m")

        return RoboCasaExecutionResult(
            initial_qpos=0.0,
            final_qpos=completion,
            openness=completion,
            steps=len(ee_positions),
            ee_trajectory=np.array(ee_positions) if ee_positions else np.zeros((0, 3)),
        )

    finally:
        if writer is not None:
            writer.close()
        env.close()
