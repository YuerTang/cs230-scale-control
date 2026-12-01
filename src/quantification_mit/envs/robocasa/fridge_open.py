"""Video recording for RoboCasa OpenFridge trajectory execution.

Uses RoboCasa's offscreen renderer to produce MP4 videos of trajectory replay.
Provides PD trajectory replay and video recording for the OpenFridge task.

The PD controller replays waypoints using PandaOmron's 11D action space:
  arm_pos(3) + arm_ori(3) + gripper(1) + base(3) + torso(1)

CRITICAL: The BASIC composite controller uses input_ref_frame="base", so all
arm actions must be transformed from world frame to the arm's base frame via
origin_ori.T @ error_world. Without this, the arm flies in random directions.

Openness metric: fridge_door_hinge_qpos / joint_range_max.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import imageio
from scipy.spatial.transform import Rotation as R


@dataclass
class RoboCasaExecutionResult:
    """Result from trajectory execution in RoboCasa."""

    initial_qpos: float
    final_qpos: float
    openness: float  # normalized [0, 1] — best of L/R for back-compat
    steps: int
    ee_trajectory: np.ndarray  # (steps, 3)
    left_openness: float = 0.0   # always populated for OpenFridge
    right_openness: float = 0.0  # always populated for OpenFridge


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


class _RightDoorHolder:
    """Holds the fridge right-door hinge at a target qpos throughout replay.

    After pre_open_right sets qpos=0.95*range, physics can still drift the
    door back (gravity, arm bumps). Call hold() after every env.step() to
    pin the door at the target position.
    """

    def __init__(self, env, open_fraction=0.95):
        self._env = env
        self._qpos_addr = None
        self._qvel_addr = None
        self._target_qpos = 0.0
        model = env.sim.model
        for i in range(model.njnt):
            name = model.joint_id2name(i)
            if (name and "fridge" in name.lower()
                    and "right_door" in name.lower() and model.jnt_type[i] == 3):
                self._qpos_addr = int(model.jnt_qposadr[i])
                self._qvel_addr = int(model.jnt_dofadr[i])
                range_max = (float(model.jnt_range[i, 1])
                             if model.jnt_limited[i] else np.pi / 2)
                self._target_qpos = range_max * open_fraction
                break

    def hold(self):
        """Reset right door to target qpos. Call after every env.step()."""
        if self._qpos_addr is None:
            return
        self._env.sim.data.qpos[self._qpos_addr] = self._target_qpos
        self._env.sim.data.qvel[self._qvel_addr] = 0.0


def _make_env(camera_name: str, horizon: int, seed: int):
    """Create OpenFridge env with PandaOmron and offscreen rendering."""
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
        "OpenFridge",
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

    if not hasattr(env, "_destroy_sim"):
        env._destroy_sim = lambda: None

    return env


def _get_fridge_door_qpos(env, door_side=None):
    """Read the fridge door hinge joint position and range max.

    Args:
        env: robosuite environment
        door_side: "left" or "right" to track a specific door.
            If None, returns the joint with the largest current qpos.
    """
    model = env.sim.model
    data = env.sim.data

    best_qpos = -1.0
    best_range_max = np.pi / 2

    for i in range(model.njnt):
        name = model.joint_id2name(i)
        if name is None:
            continue
        name_lower = name.lower()
        # Match fridge door hinge joints (not freezer, not drawer)
        if "fridge" in name_lower and "door" in name_lower:
            # Check it's a hinge (nq=1, type=3 in MuJoCo)
            jtype = model.jnt_type[i]
            if jtype != 3:  # 3 = hinge
                continue
            # Filter by side if specified (match _left_door / _right_door
            # to avoid false matches from fixture prefixes like "right_group_1")
            if door_side == "left" and "left_door" not in name_lower:
                continue
            if door_side == "right" and "right_door" not in name_lower:
                continue
            addr = model.jnt_qposadr[i]
            qpos = float(data.qpos[addr])
            if qpos > best_qpos:
                best_qpos = qpos
                # range_max from joint limits
                if model.jnt_limited[i]:
                    best_range_max = float(model.jnt_range[i, 1])
                else:
                    best_range_max = np.pi / 2

    return best_qpos, best_range_max


def _find_split_t_from_states(env, sim_states, door_side):
    """Compute the left/right split point from a demo's states.npz.

    For R→L episodes, returns the first timestep where the right door sustains
    >=95% openness for 5 consecutive steps (matches convert_fridge_leftright.py).
    Used to set the MuJoCo state to the pose where the left-door subtask begins.

    Args:
        env: robosuite environment (already reset to the target demo's kitchen).
        sim_states: (T, state_dim) array from states.npz.
        door_side: "left" returns the right-door split point (start of left-door
            subtask). "right" returns 0 (start of episode).

    Returns:
        int timestep index, or 0 if no split found.
    """
    if door_side == "right":
        return 0

    model = env.sim.model
    # Find right-door hinge joint qpos address and range
    right_qadr = None
    right_rmax = np.pi / 2
    for i in range(model.njnt):
        name = model.joint_id2name(i)
        if name is None:
            continue
        name_lower = name.lower()
        if ("fridge" in name_lower and "right_door" in name_lower
                and model.jnt_type[i] == 3):
            right_qadr = int(model.jnt_qposadr[i])
            if model.jnt_limited[i]:
                right_rmax = float(model.jnt_range[i, 1])
            break
    if right_qadr is None:
        return 0

    # sim_states has a time prefix: state[0] is time, then qpos starts at index 1
    right_openness = np.clip(
        sim_states[:, 1 + right_qadr] / right_rmax, 0.0, 1.0,
    )
    threshold = 0.95
    sustain = 5
    above = right_openness >= threshold
    for t in range(len(above) - sustain):
        if np.all(above[t:t + sustain]):
            return int(t)
    return int(np.argmax(right_openness))


def _load_demo_state_at(env, demo_dir, ep_index, t):
    """Load the MuJoCo state at timestep `t` from an episode's states.npz.

    Sets env.sim.data.qpos / qvel to match the demo at that timestep, then
    steps the sim forward so derived observables are consistent.

    Returns the updated observation dict.
    """
    from pathlib import Path
    ep_dir = Path(demo_dir) / "extras" / f"episode_{ep_index:06d}"
    sim_states = np.load(ep_dir / "states.npz")["states"]
    t = max(0, min(t, len(sim_states) - 1))

    nq = env.sim.model.nq
    nv = env.sim.model.nv
    state = sim_states[t]
    env.sim.data.qpos[:] = state[1:1 + nq]
    env.sim.data.qvel[:] = state[1 + nq:1 + nq + nv]
    env.sim.forward()
    return env._get_observations(), sim_states


def _get_live_fridge_handle_pos(env, door_side):
    """Query MuJoCo for the fridge handle's world position.

    Reads the handle_main geom directly from the simulation state, so it
    accounts for parent body rotations and current joint values. This is
    the correct way to get handle position — do NOT trust any XML-parsed
    value, which ignores rotations and is wrong for non-axis-aligned
    fridge fixtures.

    Args:
        env: robosuite environment (after reset).
        door_side: "left" or "right".

    Returns:
        np.ndarray shape (3,) with the handle's world XYZ, or None if
        the geom is not found.
    """
    if door_side not in ("left", "right"):
        return None
    model = env.sim.model
    data = env.sim.data
    target = f"fridge_{door_side}_door_handle_main"
    for i in range(model.ngeom):
        name = model.geom_id2name(i)
        if name is None:
            continue
        name_lower = name.lower()
        if "fridge" in name_lower and target in name_lower:
            return np.asarray(data.geom_xpos[i]).copy()
    return None


def _get_live_fridge_handle_quat(env, door_side):
    """Query MuJoCo for the fridge handle's world orientation, as xyzw.

    Sibling of _get_live_fridge_handle_pos, reading the same geom. Needed to
    rotate a handle-local grasp offset into world coordinates; without it the
    offset is applied along world axes, which costs up to 1.6 cm in XY on this
    dataset (measured) -- around a third of the start-gap we are correcting.

    Returns np.ndarray shape (4,) [x, y, z, w], or None if the geom is missing.
    """
    if door_side not in ("left", "right"):
        return None
    model, data = env.sim.model, env.sim.data
    target = f"fridge_{door_side}_door_handle_main"
    for i in range(model.ngeom):
        name = model.geom_id2name(i)
        if name is None:
            continue
        if "fridge" in name.lower() and target in name.lower():
            # geom_xmat is row-major 3x3 in world frame
            m = np.asarray(data.geom_xmat[i]).reshape(3, 3)
            return R.from_matrix(m).as_quat()   # scipy returns xyzw
    return None


def _reset_to_demo(env, demo_dir, ep_index):
    """Reset environment to match a specific demo episode's kitchen layout.

    Loads ep_meta.json from the demo episode, sets it on the env, then resets.
    This preserves the composite controller state (reset_from_xml_string breaks it).
    """
    import json
    from pathlib import Path

    ep_dir = Path(demo_dir) / "extras" / f"episode_{ep_index:06d}"
    if not ep_dir.exists():
        raise FileNotFoundError(f"Demo episode dir not found: {ep_dir}")

    with open(ep_dir / "ep_meta.json") as f:
        ep_meta = json.load(f)

    # set_ep_meta + reset() reproduces the kitchen layout while keeping
    # the composite controller properly initialised (unlike reset_from_xml_string
    # which creates a new sim but leaves controller refs stale).
    if hasattr(env, "set_ep_meta"):
        env.set_ep_meta(ep_meta)
    return env.reset()


def record_trajectory_with_pd(
    trajectory: np.ndarray,
    output_path: str,
    *,
    seed: int = 0,
    kp: float = 10.0,
    kp_ori: float = 5.0,
    kp_base: float = 5.0,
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
    door_side: Optional[str] = None,
    pre_open_left: bool = False,
    pre_open_right: bool = False,
    handle_pos: Optional[np.ndarray] = None,
    use_demo_split_state: bool = False,
    freeze_base: bool = False,
    record_video: bool = True,
    debug_firstframe: bool = False,
    inject_wide_camera: bool = False,
) -> RoboCasaExecutionResult:
    """Execute trajectory in RoboCasa OpenFridge and record video.

    The GT demos open the fridge using wrist rotation (to hook the handle)
    plus mobile base movement (to pull away from the fridge).  The arm
    position actions in the original demos are zero — the EE moves because
    the base moves.  This controller replicates that strategy:

      - Base XY commands track the world-frame position error (the pull).
      - Arm commands handle fine Z correction + orientation (the hook).
      - No base freezer — the base must be free to pull.

    Args:
        trajectory: (T, 6+) waypoints [x, y, z, rx, ry, rz, (gripper)].
            Rotation is rotvec delta relative to initial EE orientation.
        output_path: Path for MP4 output.
        seed: Random seed for env reset.
        kp: Arm position proportional gain.
        kp_ori: Orientation proportional gain.
        kp_base: Base velocity proportional gain (tracks world-Y pull).
        steps_per_waypoint: Sim steps per trajectory waypoint.
        fps: Video frame rate.
        camera_name: Camera for rendering.
        verbose: Print progress info.
        demo_dir: Path to lerobot demo directory (for resetting to correct kitchen).
        ep_index: Episode index within demo_dir to reset to.
        door_side: "left" or "right" to track a specific door.

    Returns:
        RoboCasaExecutionResult with openness and step count.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    env = _make_env(
        camera_name, horizon=len(trajectory) * steps_per_waypoint + 500, seed=seed,
    )

    writer = None
    def _dbg(label):
        """One-line state dump for first-frame divergence diagnostics."""
        if not debug_firstframe:
            return
        try:
            m = env.sim.model
            d = env.sim.data
            qpos_addrs = {}
            for jn in ("mobilebase0_joint_mobile_forward",
                       "mobilebase0_joint_mobile_side",
                       "mobilebase0_joint_mobile_yaw"):
                try:
                    qpos_addrs[jn[len("mobilebase0_joint_mobile_"):]] = (
                        m.get_joint_qpos_addr(jn))
                except Exception:
                    qpos_addrs[jn] = None
            chassis = {k: (float(d.qpos[a]) if a is not None else None)
                       for k, a in qpos_addrs.items()}
            eef = env._get_observations().get("robot0_eef_pos")
            print(f"[DBG][freeze={freeze_base}] {label:30s}  "
                  f"eef_pos={None if eef is None else np.round(eef, 4).tolist()}  "
                  f"chassis fwd={chassis.get('forward'):.4f} "
                  f"side={chassis.get('side'):.4f} "
                  f"yaw={chassis.get('yaw'):.4f}")
        except Exception as e:
            print(f"[DBG][freeze={freeze_base}] {label} — probe failed: {e}")

    try:
        np.random.seed(seed)

        # Reset to matching demo kitchen if metadata available
        if demo_dir is not None and ep_index is not None:
            obs = _reset_to_demo(env, demo_dir, ep_index)
            if verbose:
                print(f"[Record RoboCasa OpenFridge] Reset to demo ep={ep_index}")
        else:
            obs = env.reset()
        _dbg("after _reset_to_demo")

        if inject_wide_camera:
            from .wide_camera import inject_wide_kitchen_camera
            obs = inject_wide_kitchen_camera(env)

        # Capture R_home BEFORE any state-load / pre-open modifications.
        # Trajectory rotation deltas are relative to the demo's t=0 home pose,
        # which is the fresh-reset orientation captured here.
        R_home_preload = R.from_quat(obs["robot0_eef_quat"])

        # Load the demo's MuJoCo state at split_t (start of left-door subtask).
        # This puts the arm, base, doors, and all objects in exactly the pose
        # the human was in when they started the left door — matches the
        # trajectory's t=0 exactly, so no transition is needed afterwards.
        # Only meaningful for left-door replay (right-door starts from reset).
        demo_state_loaded = False
        if (use_demo_split_state and demo_dir is not None
                and ep_index is not None and door_side == "left"):
            sim_states = np.load(os.path.join(
                demo_dir, "extras", f"episode_{ep_index:06d}", "states.npz"
            ))["states"]
            split_t = _find_split_t_from_states(env, sim_states, door_side="left")
            obs, _ = _load_demo_state_at(env, demo_dir, ep_index, split_t)
            demo_state_loaded = True
            if verbose:
                print(f"[Record RoboCasa OpenFridge] Loaded demo state at "
                      f"split_t={split_t} (ep={ep_index})")

        # Pre-open left door (legacy flag — was used for right-door subtask
        # under the previous R→L assumption; typically not needed now).
        if pre_open_left:
            model = env.sim.model
            for i in range(model.njnt):
                name = model.joint_id2name(i)
                if (name and "fridge" in name.lower()
                        and "left_door" in name.lower() and model.jnt_type[i] == 3):
                    addr = model.jnt_qposadr[i]
                    if model.jnt_limited[i]:
                        range_max_left = float(model.jnt_range[i, 1])
                    else:
                        range_max_left = np.pi / 2
                    env.sim.data.qpos[addr] = range_max_left * 0.95
                    if verbose:
                        print(f"[Record RoboCasa OpenFridge] Pre-opened left door: "
                              f"{name} qpos={range_max_left * 0.95:.4f}")
            env.sim.forward()

        # Pre-open right door for left-door subtask replay.
        # Data convention (R→L episodes): right door is the FIRST subtask (fresh
        # state), left door is the SECOND subtask starting from "right door at
        # 95% open". Without this, left-door trajectories replay in the wrong
        # initial state and fail to reach/open the left handle.
        if pre_open_right:
            model = env.sim.model
            for i in range(model.njnt):
                name = model.joint_id2name(i)
                if (name and "fridge" in name.lower()
                        and "right_door" in name.lower() and model.jnt_type[i] == 3):
                    addr = model.jnt_qposadr[i]
                    if model.jnt_limited[i]:
                        range_max_right = float(model.jnt_range[i, 1])
                    else:
                        range_max_right = np.pi / 2
                    env.sim.data.qpos[addr] = range_max_right * 0.95
                    if verbose:
                        print(f"[Record RoboCasa OpenFridge] Pre-opened right door: "
                              f"{name} qpos={range_max_right * 0.95:.4f}")
            env.sim.forward()

        # When pre_open_right is set, also hold it at 95% throughout replay
        # so physics drift can't let it settle back closed.
        right_door_holder = _RightDoorHolder(env) if pre_open_right else None

        initial_qpos, range_max = _get_fridge_door_qpos(env, door_side)
        # R_home = home EEF orientation at reset. The NPZ trajectory stores
        # rotation deltas relative to the original demo's t=0 (home), so every
        # target orientation must be computed as R_delta * R_home. Never update
        # R_home after the arm moves — doing so double-applies the rotation.
        # Use the pre-load capture when demo-state loading moved the arm away
        # from home; otherwise the current obs is still at home.
        R_home = R_home_preload

        # If trajectory starts far from current EEF (e.g. left/right door
        # splits that begin mid-demo), first move the arm+base to the
        # trajectory's starting position before replaying.
        eef_start = obs["robot0_eef_pos"]
        traj_start = trajectory[0, :3]
        gap = np.linalg.norm(traj_start - eef_start)
        if debug_firstframe:
            print(f"[DBG][freeze={freeze_base}] gap-check: traj_start="
                  f"{np.round(traj_start, 4).tolist()}  eef_start="
                  f"{np.round(eef_start, 4).tolist()}  gap={gap:.4f}m  "
                  f"will_transition={gap > 0.02}")
        if gap > 0.02:
            # Frame transform for transition
            arm_ctrl = env.robots[0].composite_controller.part_controllers["right"]
            origin_ori = arm_ctrl.origin_ori.copy()
            R_target_start = R.from_rotvec(trajectory[0, 3:6]) * R_home
            if verbose:
                print(f"[Record RoboCasa OpenFridge] Approaching traj start: "
                      f"gap={gap:.3f}m")
            obs = _transition_to_waypoint_robocasa(
                traj_start, R_target_start, obs, env, origin_ori,
                kp=kp, kp_ori=kp_ori, max_steps=1000, pos_threshold=0.01,
                writer=None, camera_name=camera_name,
            )
            gap_after = np.linalg.norm(traj_start - obs["robot0_eef_pos"])
            if verbose:
                print(f"[Record RoboCasa OpenFridge] Approach done: "
                      f"gap={gap_after:.3f}m")
            _dbg("after gap-bridge transition")

        # Frame transform: BASIC composite controller uses input_ref_frame="base"
        arm_ctrl = env.robots[0].composite_controller.part_controllers["right"]
        origin_ori = arm_ctrl.origin_ori.copy()

        # Optional: lock omni-base joints so arm reactive forces can't slide
        # the chassis. Paired with zeroing action[7:10] below. Init AFTER any
        # gap-bridge transition so the captured qpos reflects post-bridge pose.
        base_freezer = _BaseFreezer(env) if freeze_base else None

        if verbose:
            print(f"[Record RoboCasa OpenFridge] initial_qpos={initial_qpos:.4f}, "
                  f"range_max={range_max:.4f}")

        # -- Pre-grasp phase: bring the arm to the handle before trajectory replay.
        #
        # GRIPPER SIGN CONVENTION (measured in-sim 2026-07-31, do not guess):
        #     action[6] = +1  ->  finger width 0.0010  ->  CLOSE
        #     action[6] = -1  ->  finger width 0.0794  ->  OPEN
        # Same convention as robosuite and as the rest of envs/robocasa/. Earlier
        # comments in this file claimed the opposite; they were wrong.
        #
        # WHAT THE DATA ACTUALLY LOOKS LIKE: dim 6 is -1 (OPEN) at t=0 in 100% of
        # rows across all three fridge datasets, and the arm starts ~0.34 m from
        # the handle. The gripper closes partway in -- the first -1 -> +1
        # transition sits at median index 33/50. So these trajectories contain
        # their own reach AND grasp; they do NOT start grasped, contrary to the
        # comment that used to sit here.
        #
        # The flag below is therefore named for what it MEASURES, not for what
        # the old name claimed. It is true for ~100% of rows, so this block runs
        # essentially always.
        has_gripper_dim = trajectory.shape[1] >= 7
        gripper_open_at_start = has_gripper_dim and trajectory[0, 6] < 0

        # Override stored handle_pos with live MuJoCo query — the NPZ-stored
        # value comes from XML parsing that ignores rotations and is wrong
        # for rotated fridge fixtures (off by up to ~0.85m).
        if door_side is not None:
            live_handle = _get_live_fridge_handle_pos(env, door_side)
            if live_handle is not None:
                if handle_pos is not None and verbose:
                    diff = np.linalg.norm(live_handle - handle_pos)
                    print(f"[Record RoboCasa OpenFridge] Live handle vs NPZ "
                          f"handle diff={diff:.3f}m; using live value "
                          f"{live_handle}")
                handle_pos = live_handle

        # BEHAVIOUR NOTE -- READ BEFORE "FIXING" THIS BLOCK.
        # Net effect as written: drive the arm to the handle, then spend 30 steps
        # with the gripper OPEN. It is a positioning move, not a grasp. That
        # happens to be exactly the state the trajectory expects at t=0 (dim 6 =
        # -1 = open), so replay works and reaches 0.892 openness on the left door.
        # The two action values below were previously labelled backwards; the
        # LABELS are corrected here, the VALUES are deliberately unchanged.
        # Swapping them to make this an actual grasp changes what the robot does
        # and must be validated against replay openness before being kept.
        if handle_pos is not None and gripper_open_at_start:
            R_grasp = R.from_rotvec(trajectory[0, 3:6]) * R_home
            # 1) Approach the handle
            if verbose:
                eef_now = obs["robot0_eef_pos"]
                print(f"[Record RoboCasa OpenFridge] Pre-grasp: moving to handle "
                      f"({np.linalg.norm(handle_pos - eef_now):.3f}m away)")
            for step in range(500):
                eef = obs["robot0_eef_pos"]
                err_world = handle_pos - eef
                if np.linalg.norm(err_world) < 0.02:
                    break
                R_cur = R.from_quat(obs["robot0_eef_quat"])
                ori_err = (R_grasp * R_cur.inv()).as_rotvec()
                origin_ori = arm_ctrl.origin_ori.copy()
                err_base = origin_ori.T @ err_world
                ori_base = origin_ori.T @ ori_err
                action = np.zeros(env.action_dim)
                action[:3] = np.clip(kp * err_base, -1, 1)
                action[3:6] = np.clip(kp_ori * ori_base, -1, 1)
                action[6] = 1.0   # CLOSE (+1 closes; label was inverted before)
                if freeze_base:
                    action[7] = 0.0
                    action[8] = 0.0
                    action[9] = 0.0
                else:
                    action[7] = np.clip(kp_base * err_base[0], -1, 1)
                    action[8] = np.clip(kp_base * err_base[1], -1, 1)
                obs, _, done, _ = env.step(action)
                if right_door_holder is not None:
                    right_door_holder.hold()
                if base_freezer is not None:
                    base_freezer.freeze()
                if done:
                    break

            # 2) Hold at the handle with the gripper OPEN for a few steps
            #    (-1 opens; this was labelled "close gripper" before)
            if not done:
                for step in range(30):
                    eef = obs["robot0_eef_pos"]
                    err_world = handle_pos - eef
                    origin_ori = arm_ctrl.origin_ori.copy()
                    err_base = origin_ori.T @ err_world
                    action = np.zeros(env.action_dim)
                    action[:3] = np.clip(kp * err_base, -1, 1)
                    action[6] = -1.0  # close gripper
                    obs, _, done, _ = env.step(action)
                    if right_door_holder is not None:
                        right_door_holder.hold()
                    if base_freezer is not None:
                        base_freezer.freeze()
                    if done:
                        break

            if verbose:
                eef_now = obs["robot0_eef_pos"]
                gap = np.linalg.norm(handle_pos - eef_now)
                print(f"[Record RoboCasa OpenFridge] Pre-grasp done: "
                      f"gap to handle={gap:.3f}m")

            # Update origin_ori after pre-grasp base movement (base-frame
            # transform depends on current base rotation). Do NOT update R_home
            # — the trajectory's rotation deltas are still anchored to the
            # original home orientation.
            origin_ori = arm_ctrl.origin_ori.copy()

        # Render initial frame
        _dbg("right before first-frame render")
        if record_video:
            frame = env.sim.render(width=640, height=480, camera_name=camera_name)
            frame = np.flip(frame, axis=0)
            writer = imageio.get_writer(output_path, fps=fps)
            writer.append_data(frame)

        T = len(trajectory)

        ee_positions = []
        qpos_values = []
        done = False

        if verbose:
            print(f"[Record RoboCasa OpenFridge] {T} waypoints -> {output_path}, "
                  f"kp={kp}, kp_ori={kp_ori}, kp_base={kp_base}")

        for t in range(T - 1):
            target_xyz = trajectory[t + 1][:3]
            R_target = R.from_rotvec(trajectory[t + 1][3:6]) * R_home

            for step in range(steps_per_waypoint):
                eef = obs["robot0_eef_pos"]
                pos_error_world = target_xyz - eef

                R_current = R.from_quat(obs["robot0_eef_quat"])
                R_error = R_target * R_current.inv()
                ori_error_world = R_error.as_rotvec()

                # Transform to arm base frame (required by OSC input_ref_frame="base")
                pos_error_base = origin_ori.T @ pos_error_world
                ori_error_base = origin_ori.T @ ori_error_world

                action = np.zeros(env.action_dim)

                # Arm tracks full XYZ + orientation in base frame
                action[:3] = np.clip(kp * pos_error_base, -1, 1)
                action[3:6] = np.clip(kp_ori * ori_error_base, -1, 1)
                # Gripper from trajectory (grasp handle, not just hook)
                if has_gripper_dim:
                    action[6] = 1.0 if trajectory[t + 1, 6] > 0 else -1.0
                else:
                    action[6] = -1.0
                # Base tracks world-frame XY to keep target within arm reach.
                # GT demos use base movement to approach/pull; without this the
                # handle is often >0.6m from the arm origin (beyond workspace).
                if freeze_base:
                    action[7] = 0.0
                    action[8] = 0.0
                    action[9] = 0.0
                else:
                    action[7] = np.clip(kp_base * pos_error_base[0], -1, 1)
                    action[8] = np.clip(kp_base * pos_error_base[1], -1, 1)

                obs, _, done, _ = env.step(action)
                if right_door_holder is not None:
                    right_door_holder.hold()
                if base_freezer is not None:
                    base_freezer.freeze()

                if record_video and step % 2 == 0:
                    frame = env.sim.render(
                        width=640, height=480, camera_name=camera_name,
                    )
                    frame = np.flip(frame, axis=0)
                    writer.append_data(frame)

                ee_positions.append(eef.copy())
                cur_qpos, _ = _get_fridge_door_qpos(env, door_side)
                qpos_values.append(cur_qpos)

                if done:
                    break
            if done:
                break

        final_qpos = qpos_values[-1] if qpos_values else initial_qpos

        # Openness: qpos / range_max, clipped to [0, 1]
        openness = float(np.clip(final_qpos / range_max, 0.0, 1.0))

        # Always read both doors for consistent per-lane reporting in
        # comparison HTMLs. Falls back to 0.0 if a door isn't present.
        left_q,  left_range  = _get_fridge_door_qpos(env, "left")
        right_q, right_range = _get_fridge_door_qpos(env, "right")
        left_openness  = float(np.clip(max(left_q,  0.0) / left_range,  0.0, 1.0)) if left_q  >= 0 else 0.0
        right_openness = float(np.clip(max(right_q, 0.0) / right_range, 0.0, 1.0)) if right_q >= 0 else 0.0

        if verbose:
            print(f"[Record RoboCasa OpenFridge] Done. openness={openness:.4f} "
                  f"(L={left_openness:.4f}, R={right_openness:.4f}), "
                  f"qpos: {initial_qpos:.4f} -> {final_qpos:.4f}")

        return RoboCasaExecutionResult(
            initial_qpos=initial_qpos,
            final_qpos=final_qpos,
            openness=openness,
            steps=len(qpos_values),
            ee_trajectory=np.array(ee_positions),
            left_openness=left_openness,
            right_openness=right_openness,
        )

    finally:
        if writer is not None:
            writer.close()
        env.close()


# ---------------------------------------------------------------------------
# Composite fridge: replay left door then right door in one env
# ---------------------------------------------------------------------------

def _transition_to_waypoint_robocasa(
    target_xyz, R_target, obs, env, origin_ori, *,
    kp=10.0, kp_ori=5.0, max_steps=200, pos_threshold=0.02,
    writer=None, camera_name="robot0_agentview_center", render_every=2,
):
    """PD-control arm+base from current position to a target waypoint (RoboCasa 11D).

    Used between composite subtasks to bridge the gap between
    where subtask A ended and where subtask B expects to start.
    Gripper stays neutral (0.0). Stops when position error < threshold.

    Returns updated obs.
    """
    kp_base = 5.0
    ori_threshold = 0.1  # radians

    arm_ctrl = env.robots[0].composite_controller.part_controllers["right"]

    for step in range(max_steps):
        eef = obs["robot0_eef_pos"]
        pos_error_world = target_xyz - eef
        pos_err_norm = np.linalg.norm(pos_error_world)

        R_current = R.from_quat(obs["robot0_eef_quat"])
        R_error = R_target * R_current.inv()
        ori_error_world = R_error.as_rotvec()
        ori_err_norm = np.linalg.norm(ori_error_world)

        if pos_err_norm < pos_threshold and ori_err_norm < ori_threshold:
            break

        # Refresh origin_ori each step (base may have moved)
        origin_ori = arm_ctrl.origin_ori.copy()

        # Transform to arm base frame
        pos_error_base = origin_ori.T @ pos_error_world
        ori_error_base = origin_ori.T @ ori_error_world

        action = np.zeros(env.action_dim)
        # Arm: XYZ tracking
        action[:3] = np.clip(kp * pos_error_base, -1, 1)
        action[3:6] = np.clip(kp_ori * ori_error_base, -1, 1)
        action[6] = 0.0  # gripper neutral
        # Base: track both forward and side to reach target
        action[7] = np.clip(kp_base * pos_error_base[0], -1, 1)
        action[8] = np.clip(kp_base * pos_error_base[1], -1, 1)

        obs, _, done, _ = env.step(action)

        if writer is not None and step % render_every == 0:
            frame = env.sim.render(width=640, height=480, camera_name=camera_name)
            writer.append_data(np.flip(frame, axis=0))

        if done:
            break
    return obs


def _replay_fridge_subtask(
    trajectory, obs, env, R_home, origin_ori, *,
    kp, kp_ori, steps_per_waypoint,
    writer, camera_name, render_every=2,
    door_side=None,
):
    """Replay one fridge subtask trajectory and append frames to writer.

    Uses base XY for the pull + arm for Z/orientation (matching GT demo strategy).

    Returns (obs, ee_positions, qpos_values, done).
    """
    T = len(trajectory)
    ee_positions = []
    qpos_values = []
    done = False

    kp_base = 5.0
    kp_arm = 10.0

    for t in range(T - 1):
        target_xyz = trajectory[t + 1][:3]
        R_target = R.from_rotvec(trajectory[t + 1][3:6]) * R_home

        for step in range(steps_per_waypoint):
            eef = obs["robot0_eef_pos"]
            pos_error_world = target_xyz - eef

            R_current = R.from_quat(obs["robot0_eef_quat"])
            R_error = R_target * R_current.inv()
            ori_error_world = R_error.as_rotvec()

            pos_error_base = origin_ori.T @ pos_error_world
            ori_error_base = origin_ori.T @ ori_error_world

            action = np.zeros(env.action_dim)
            # Arm: full XYZ tracking
            action[:3] = np.clip(kp_arm * pos_error_base, -1, 1)
            action[3:6] = np.clip(kp_ori * ori_error_base, -1, 1)
            # Gripper from trajectory (grasp handle to pull)
            has_grip = trajectory.shape[1] >= 7
            if has_grip:
                action[6] = 1.0 if trajectory[t + 1, 6] > 0 else -1.0
            else:
                action[6] = -1.0
            # Base tracks world-frame XY (arm workspace ~0.6m is often insufficient)
            action[7] = np.clip(kp_base * pos_error_base[0], -1, 1)
            action[8] = np.clip(kp_base * pos_error_base[1], -1, 1)

            obs, _, done, _ = env.step(action)

            if writer is not None and step % render_every == 0:
                frame = env.sim.render(
                    width=640, height=480, camera_name=camera_name,
                )
                writer.append_data(np.flip(frame, axis=0))

            ee_positions.append(eef.copy())
            cur_qpos, _ = _get_fridge_door_qpos(env, door_side)
            qpos_values.append(cur_qpos)

            if done:
                break
        if done:
            break

    return obs, ee_positions, qpos_values, done


def record_composite_fridge_with_pd(
    trajectory_first: np.ndarray,
    trajectory_second: np.ndarray,
    output_path: str,
    *,
    first_side: str = "left",
    second_side: str = "right",
    align_second: bool = True,
    align_mode: str = "decay",
    seed: int = 0,
    kp: float = 10.0,
    kp_ori: float = 5.0,
    steps_per_waypoint: int = 10,
    fps: int = 30,
    camera_name: str = "robot0_agentview_center",
    verbose: bool = True,
    demo_dir: Optional[str] = None,
    ep_index: Optional[int] = None,
) -> tuple:
    """Record two fridge-door subtasks back-to-back in one env, in either order.

    Creates a single OpenFridge environment, replays trajectory_first, bridges
    the gap with _transition_to_waypoint_robocasa, then replays
    trajectory_second. All frames go into one MP4.

    ORDER IS A PARAMETER. `first_side`/`second_side` default to left-then-right,
    which is what this function originally hardcoded, so existing positional
    calls are unchanged. Pass first_side="right", second_side="left" for R->L
    composition. The sides matter beyond labelling: each subtask's openness is
    read off ITS OWN door joint, so a mismatch silently reports the motionless
    door's openness.

    BOTH TRAJECTORIES MUST COME FROM THE SAME EPISODE as `ep_index`. Positions
    are absolute world coordinates and kitchens sit up to 5.74 m apart, so
    mixing episodes aims the arm at another room. Note the R->L and L->R episode
    populations are disjoint, so a leftsolo-trained model cannot supply the
    second half of an R->L composition.

    Args:
        trajectory_first: (T1, 6+) waypoints for the FIRST subtask.
        trajectory_second: (T2, 6+) waypoints for the SECOND subtask.
        output_path: Path for combined MP4 output.
        first_side / second_side: "left" or "right" -- which door each subtask
            opens. Must differ.
        align_second: re-anchor trajectory_second onto this episode's live handle
            before replaying it (see fridge_alignment). On by default because the
            generated trajectory is absolute-world and aimed at an averaged handle
            position; without this its grasp misses by several cm and the door
            does not move despite clean tracking. Set False for an A/B.
        align_mode: "decay" (full correction on the approach, faded across the
            pull -- the door is on a fixed hinge) or "rigid" (robosuite-style
            whole-trajectory shift).
        demo_dir: Path to lerobot demo directory (for resetting to correct kitchen).
        ep_index: Episode index within demo_dir to reset to.

    Returns:
        Tuple of (result_first, result_second) with per-subtask metrics.
    """
    for _s, _n in ((first_side, "first_side"), (second_side, "second_side")):
        if _s not in ("left", "right"):
            raise ValueError(f"{_n} must be 'left' or 'right', got {_s!r}")
    if first_side == second_side:
        raise ValueError(
            f"first_side and second_side are both {first_side!r}; the two "
            f"subtasks must open different doors")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    total_waypoints = len(trajectory_first) + len(trajectory_second)
    env = _make_env(
        camera_name,
        horizon=total_waypoints * steps_per_waypoint + 1000,
        seed=seed,
    )

    writer = None
    try:
        np.random.seed(seed)

        # Reset to matching demo kitchen if metadata available
        if demo_dir is not None and ep_index is not None:
            obs = _reset_to_demo(env, demo_dir, ep_index)
            if verbose:
                print(f"[Composite Fridge] Reset to demo ep={ep_index}")
        else:
            obs = env.reset()

        # R_home = home EEF orientation at reset. Fixed reference for all
        # trajectory rotation deltas (see record_trajectory_with_pd comment).
        R_home = R.from_quat(obs["robot0_eef_quat"])

        # Frame transform: BASIC composite controller uses input_ref_frame="base"
        arm_ctrl = env.robots[0].composite_controller.part_controllers["right"]
        origin_ori = arm_ctrl.origin_ori.copy()

        # Get initial door states, indexed by ROLE (first/second), not by side.
        initial_qpos_1, range_max_1 = _get_fridge_door_qpos(env, first_side)
        initial_qpos_2, range_max_2 = _get_fridge_door_qpos(env, second_side)

        if verbose:
            print(f"[Composite Fridge] order: {first_side} -> {second_side}")
            print(f"[Composite Fridge] initial {first_side}={initial_qpos_1:.4f} "
                  f"(range={range_max_1:.4f}), "
                  f"{second_side}={initial_qpos_2:.4f} (range={range_max_2:.4f})")

        # Render initial frame
        frame = env.sim.render(width=640, height=480, camera_name=camera_name)
        frame = np.flip(frame, axis=0)
        writer = imageio.get_writer(output_path, fps=fps)
        writer.append_data(frame)

        # ===== SUBTASK 1 =====
        if verbose:
            print(f"[Composite Fridge] Subtask 1 ({first_side}): "
                  f"{len(trajectory_first)} waypoints")

        obs, ee_1, qpos_1, done = _replay_fridge_subtask(
            trajectory_first, obs, env, R_home, origin_ori,
            kp=kp, kp_ori=kp_ori, steps_per_waypoint=steps_per_waypoint,
            writer=writer, camera_name=camera_name, door_side=first_side,
        )

        final_qpos_1 = qpos_1[-1] if qpos_1 else initial_qpos_1
        openness_1 = float(np.clip(final_qpos_1 / range_max_1, 0.0, 1.0))

        result_first = RoboCasaExecutionResult(
            initial_qpos=initial_qpos_1,
            final_qpos=final_qpos_1,
            openness=openness_1,
            steps=len(qpos_1),
            ee_trajectory=np.array(ee_1) if ee_1 else np.zeros((0, 3)),
        )

        if verbose:
            print(f"[Composite Fridge] {first_side} done: "
                  f"openness={openness_1:.3f}, steps={len(qpos_1)}")

        if done:
            result_second = RoboCasaExecutionResult(
                initial_qpos=initial_qpos_2,
                final_qpos=initial_qpos_2,
                openness=0.0, steps=0,
                ee_trajectory=np.zeros((0, 3)),
            )
            return result_first, result_second

        # ===== ALIGN subtask 2 onto THIS episode's handle =====
        # trajectory_second is absolute-world and was generated for an averaged
        # handle position, so replayed here its approach lands a few cm off and
        # the grasp misses -- the "good tracking, zero openness" failure. Shift it
        # onto the live handle before computing the transition target, so the
        # transition aims at the corrected start rather than the stale one.
        if align_second:
            from .fridge_alignment import align_fridge_trajectory
            trajectory_second = align_fridge_trajectory(
                trajectory_second, env, second_side,
                mode=align_mode, verbose=verbose)

        # ===== TRANSITION: move arm to the second subtask's start =====
        target_start_2 = trajectory_second[0, :3]
        R_target_start = R.from_rotvec(trajectory_second[0, 3:6]) * R_home

        if verbose:
            eef_now = obs["robot0_eef_pos"]
            gap = np.linalg.norm(target_start_2 - eef_now)
            print(f"[Composite Fridge] Transition: arm at {eef_now}, "
                  f"target {target_start_2}, gap={gap:.3f}m")

        obs = _transition_to_waypoint_robocasa(
            target_start_2, R_target_start, obs, env,
            origin_ori,
            kp=kp, kp_ori=kp_ori,
            writer=writer, camera_name=camera_name,
        )

        if verbose:
            eef_after = obs["robot0_eef_pos"]
            gap_after = np.linalg.norm(target_start_2 - eef_after)
            print(f"[Composite Fridge] Transition done: gap={gap_after:.3f}m")

        # REFRESH origin_ori BEFORE SUBTASK 2 -- this line is load-bearing.
        # origin_ori is the arm base's world rotation, used to convert world-frame
        # tracking errors into the base frame that OSC expects
        # (input_ref_frame="base"). Subtask 1 and the transition both command base
        # motion (action[7:9]), so by now the base has rotated and the value
        # captured at reset is stale. _transition_to_waypoint_robocasa does
        # re-read it every step, but only into its own local variable -- it never
        # hands the updated value back -- so without this line subtask 2 would
        # transform every arm command with the base rotation from before the robot
        # had moved at all.
        origin_ori = arm_ctrl.origin_ori.copy()

        # ===== SUBTASK 2 =====
        if verbose:
            print(f"[Composite Fridge] Subtask 2 ({second_side}): "
                  f"{len(trajectory_second)} waypoints")

        obs, ee_2, qpos_2, _ = _replay_fridge_subtask(
            trajectory_second, obs, env, R_home, origin_ori,
            kp=kp, kp_ori=kp_ori, steps_per_waypoint=steps_per_waypoint,
            writer=writer, camera_name=camera_name, door_side=second_side,
        )

        final_qpos_2 = qpos_2[-1] if qpos_2 else initial_qpos_2
        openness_2 = float(np.clip(final_qpos_2 / range_max_2, 0.0, 1.0))

        result_second = RoboCasaExecutionResult(
            initial_qpos=initial_qpos_2,
            final_qpos=final_qpos_2,
            openness=openness_2,
            steps=len(qpos_2),
            ee_trajectory=np.array(ee_2) if ee_2 else np.zeros((0, 3)),
        )

        if verbose:
            print(f"[Composite Fridge] {second_side} done: "
                  f"openness={openness_2:.3f}, steps={len(qpos_2)}")
            print(f"[Composite Fridge] Total steps: "
                  f"{len(qpos_1) + len(qpos_2)}")

        return result_first, result_second

    finally:
        if writer is not None:
            writer.close()
        env.close()
