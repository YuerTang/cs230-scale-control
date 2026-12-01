"""WHOLE_BODY_IK replay controller for RoboCasa OpenFridge (PandaOmron).

Closed-loop controller that feeds a target EE-pose trajectory to robosuite's
built-in WHOLE_BODY_IK composite controller. The IK solves the 7 arm joints to
reach each pose; base/torso are separate channels (frozen here).

STATUS (2026-07-22): WORKING. EP12 ground-truth replay opens the fridge
(left 0.613 / right 0.923, track_err 0.043 m). Was 0/0 at 0.226 m.

TWO INDEPENDENT ROBOSUITE BUGS ARE WORKED AROUND HERE. Do not revert either.

  FIX 1 (world frame) — `IKSolver.transform_pose` converts base-frame targets to
    world using the STATIC model body pose (`mobilebase0_base` .pos = [0,0,0])
    instead of the LIVE world pose (~[3.14,-4.38,0]), so base-frame targets land
    ~5.4 m off. Overriding `ik_input_ref_frame = "world"` and feeding WORLD-frame
    targets makes `solve()` skip that transform entirely. Reproduce the bug with
    `wbik_static_sweep.py --frame base` (43 cm error on a static goal).

  FIX 2 (config loaded by PATH, not by name) — this is the big one.

      load_composite_controller_config(controller="WHOLE_BODY_IK",
                                       robot="PandaOmron")

    does NOT load PandaOmron's config. `robot=` is only read when
    `controller is None`; once `controller` is a string the argument is silently
    ignored, and the loader returns the GENERIC GR1 humanoid template
    `config/default/composite/whole_body_ik.json`. That one wrong file caused:
      * actuation_part_names = ['torso','head','right','left','base','legs']
        -> dof_ids = 11 (7 arm + torso + 3 mobile base) instead of 7. The base
           joints are in the solve but are never actuated, and with q0 hardcoded
           to zeros they sit ~15.9 from "zero", so the nullspace spends the whole
           episode dragging the arm toward the arbitrary XML point where those
           joints read 0. Arm collapsed 68 cm on a hold-still command.
      * ik_input_ref_frame absent (None) -> hence FIX 1 must set it explicitly.
    Loading the robot-specific json by path gives actuation_part_names =
    ['right','left'] -> dof_ids = 7, which removes the base joints from the
    solve and with them the 68 cm drift.

    NOT fixed by loading by path: `nullspace_joint_weights` is byte-identical
    in BOTH files and is keyed by GR1 joint names, so `get(joint, 1.0)` still
    gives Kn = 1.0 on every PandaOmron joint. That is harmless once the solve
    is arm-only -- measured cost 0.004 cm, the same as Lift -- because the
    catastrophe came from q0=zeros being meaningless for the base's unbounded
    world coordinates, not from Kn itself. Only the two fields above differ
    between the generic and robot-specific configs.

  FIX 2 supersedes the old "disable the nullspace (Kn=0)" workaround, which
  treated the symptom. With 7 DOFs the nullspace is harmless (0.004 cm) and can
  be left on; `disable_nullspace` stays default-True only for continuity.

Evidence: `scratch/2026-07-22-wbik-kitchen-static/investigation.md`.
  32-pose static grid: 0.872 cm worst (11 DOF) -> 0.000 cm (7 DOF).
  EP12 replay: 0.226 m / doors 0-0 -> 0.043 m / doors 0.613-0.923.

KNOWN REMAINING GAP: the demo itself reaches left 0.999 / right 1.000, so the
left door still falls short at 0.613. Not diagnosed.

NOTE on the action layout — it CHANGES with FIX 2. With base/torso out of the IK
they become directly-commanded channels again:
    before (11-DOF IK):  action_dim=7   right(0,6) gripper(6,7)
    after  ( 7-DOF IK):  action_dim=11  right(0,6) gripper(6,7) base(7,10) torso(10,11)
`base` is JOINT_VELOCITY / relative, so 0 means "hold". `torso` is
JOINT_POSITION with input_type=absolute, so 0 means "GO TO 0.0", not "hold" —
it is explicitly held at its reset value below.
"""
from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from typing import Optional

import imageio
import numpy as np
from scipy.spatial.transform import Rotation as R

# Scene + door plumbing, extracted 2026-08-01 so this controller no longer
# depends on pd_10d / learned_tracker -- both of which are being deleted in the
# WBIK-only cut. Same code, moved.
from .doors import door_addrs as _door_addrs, door_openness as _door_openness
from .scene import reset_to_demo_xml_and_state, reset_to_demo as _reset_to_demo


@dataclass
class WBIKResult:
    left_openness: float
    right_openness: float
    track_err_mean: float
    track_err_final: float
    steps: int
    video_path: str


def _make_env_wbik(camera_name="robot0_agentview_center", horizon=100000, seed=0,
                   camera_height=480, camera_width=640):
    """OpenFridge env with WHOLE_BODY_IK: 7-DOF arm solve, world-frame targets.

    Both robosuite workarounds live here — see the module docstring:
      * config loaded BY PATH so the IK solves 7 arm DOFs, not 11;
      * `ik_input_ref_frame="world"` so targets skip the broken base transform.
    """
    import pathlib

    import robosuite
    from robosuite.controllers import load_composite_controller_config

    _base = robosuite.environments.base.MujocoEnv
    if not hasattr(_base, "_destroy_sim_patched"):
        _orig = _base._destroy_sim

        def _safe(self):
            if not hasattr(self, "sim"):
                self.sim = None
            _orig(self)

        _base._destroy_sim = _safe
        _base._destroy_sim_patched = True

    robocasa_mod = sys.modules.get("robocasa")
    if robocasa_mod is None or not hasattr(robocasa_mod, "make"):
        sys.modules.pop("robocasa", None)
        orig_path = sys.path[:]
        sys.path = [p for p in sys.path if not p.endswith("/scripts")]
        try:
            robocasa_mod = importlib.import_module("robocasa")
        finally:
            sys.path = orig_path
        sys.modules["robocasa"] = robocasa_mod
    import robocasa  # noqa: F811

    # --- FIX 2: load PandaOmron's OWN config by PATH. Passing controller by name
    # silently ignores robot= and returns the generic GR1 template -> 11 DOF. ---
    cfg_path = (pathlib.Path(robosuite.__file__).parent
                / "controllers/config/robots/default_pandaomron_whole_body_ik.json")
    assert cfg_path.exists(), (
        f"PandaOmron WBIK config not found at {cfg_path}. robosuite layout "
        f"may have changed; do NOT fall back to the by-name loader, it "
        f"returns the generic GR1 template (see module docstring).")
    cc = load_composite_controller_config(controller=str(cfg_path))
    # --- FIX 1: feed world-frame targets, skip robosuite's broken base transform ---
    cc["composite_controller_specific_configs"]["ik_input_ref_frame"] = "world"

    env = robocasa.make(
        "OpenFridge", robots="PandaOmron", controller_configs=cc,
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
        camera_names=[camera_name], camera_heights=camera_height,
        camera_widths=camera_width, horizon=horizon, seed=seed,
        ignore_done=True, control_freq=20,
    )
    if not hasattr(env, "_destroy_sim"):
        env._destroy_sim = lambda: None
    return env


def _eef_site_world(env):
    """Current gripper site world pose (pos, rotvec)."""
    m, d = env.sim.model, env.sim.data
    sid = m.site_name2id("gripper0_right_grip_site")
    pos = d.site_xpos[sid].copy()
    rotvec = R.from_matrix(d.site_xmat[sid].reshape(3, 3)).as_rotvec()
    return pos, rotvec


def resample_trajectory(traj: np.ndarray, n_steps: int) -> np.ndarray:
    """Resample a (T,7) [pos(3), axisangle(3), gripper(1)] sequence to n_steps.

    CANONICAL VERSION IS `quantification_mit.contracts.resample`, which takes the
    column layout from a TrajectorySpec instead of hardcoding it. This copy is
    kept deliberately: it sits on the live WBIK replay path, it is already
    correct, and swapping it in would change results by ~1e-7 (float32 rounding)
    for no benefit. New code should call contracts.resample. Verified equivalent
    over 120 conversions on 2026-08-01.

    Position is interpolated linearly, ORIENTATION WITH SLERP (linear
    interpolation of rotation vectors is wrong -- it does not stay on the
    rotation manifold and distorts badly for large deltas), gripper linearly and
    left for the caller to binarize.

    Args:
        traj: (T, 7). Orientation must already be in the frame you want
            interpolated -- convert before resampling, not after.
        n_steps: target length. Returns `traj` unchanged if it already matches.
    """
    from scipy.spatial.transform import Slerp

    assert traj.ndim == 2 and traj.shape[1] == 7, \
        f"expected (T,7), got {traj.shape}"
    if n_steps == len(traj):
        return traj.astype(np.float32)
    if len(traj) < 2:
        raise ValueError("need >= 2 waypoints to interpolate")

    pos = traj[:, :3].astype(np.float64)
    rot = R.from_rotvec(traj[:, 3:6].astype(np.float64))
    grip = traj[:, 6].astype(np.float64)

    t_src = np.linspace(0.0, 1.0, len(traj))
    t_dst = np.linspace(0.0, 1.0, n_steps)

    pos_i = np.stack([np.interp(t_dst, t_src, pos[:, i]) for i in range(3)], axis=1)
    rot_i = Slerp(t_src, rot)(t_dst)
    grip_i = np.interp(t_dst, t_src, grip)

    return np.concatenate(
        [pos_i, rot_i.as_rotvec(), grip_i[:, None]], axis=1).astype(np.float32)


def to_wbik_targets(traj_7d: np.ndarray, R_home, n_steps: Optional[int] = None
                    ) -> np.ndarray:
    """Convert a dataset/VAE (T,7) trajectory into what this module consumes.

    The datasets store `[world_pos(3), rotvec RELATIVE to the episode's first
    frame(3), gripper(1)]`, but `record_trajectory_with_wbik` requires ABSOLUTE
    world axis-angle. Feeding the stored array raw commands world-identity
    orientation at t=0. This performs the conversion the docstring below warns
    about, plus the timescale restoration the controller needs.

    Args:
        traj_7d: (T, 7) as stored in the trajectory NPZs / emitted by the decoder.
            Position is already absolute world and passes through untouched.
        R_home: scipy Rotation for the episode's first-frame gripper orientation
            -- the anchor the stored rotvecs are measured against. It MUST come
            from the same reset the replay performs.
        n_steps: resample to this length. **Pass it.** The controller issues one
            env.step per element, so a raw T=50 sequence gives it 50 sim steps to
            open a fridge and the door never moves (measured: 0.000 openness at
            every z0 quantile, ~14.5 cm lag). Use
            `fridge_demo.native_prefix_length()` to recover the row's true length.

    Returns:
        (n_steps or T, 7) absolute-world targets.
    """
    assert traj_7d.ndim == 2 and traj_7d.shape[1] == 7, \
        f"expected (T,7), got {traj_7d.shape}"

    pos = traj_7d[:, :3].astype(np.float64)          # already absolute world
    delta = traj_7d[:, 3:6].astype(np.float64)       # relative to R_home
    grip = traj_7d[:, 6].astype(np.float64)

    R_abs = R.from_rotvec(delta) * R_home            # <-- the key conversion
    out = np.concatenate([pos, R_abs.as_rotvec(), grip[:, None]],
                         axis=1).astype(np.float32)

    if n_steps is not None:
        out = resample_trajectory(out, n_steps)
    return out


def record_trajectory_with_wbik(
    eef_target_seq: np.ndarray,
    output_path: str,
    *,
    demo_dir: str,
    ep_index: int,
    demo_xml: Optional[str] = None,
    state0: Optional[np.ndarray] = None,
    ep_meta: Optional[dict] = None,
    seed: int = 0,
    disable_nullspace: bool = True,
    record_video: bool = True,
    camera_name: str = "robot0_agentview_center",
    fps: int = 30,
    frame_stride: int = 1,
    verbose: bool = True,
) -> WBIKResult:
    """Replay a target EE-pose trajectory through WHOLE_BODY_IK.

    Args:
        eef_target_seq: (T, 7) target = [world_pos(3), world_axisangle(3), gripper(1)].
            NOTE: orientation must be ABSOLUTE world axis-angle (not rotvec-relative-
            to-home). Build it from the demo states or convert your (T,7) rotvec
            trajectory with `R.from_rotvec(delta) * R_home` first.
        demo_dir, ep_index: episode to reset to.
        disable_nullspace: sets the IK nullspace gain Kn=0. This was REQUIRED
            back when the IK solved 11 DOFs — the base joints sit ~15.9 from
            q0=zeros and the nullspace dragged the arm 0.6 m off. With the
            7-DOF solve (FIX 2) it is no longer needed: Kn=1 costs 0.004 cm,
            the same as Lift. Left default-True for continuity; setting it
            False restores posture regulation (joint-limit avoidance), which
            may be worth having over a long replay. Untested at replay scale.
        demo_xml, state0, ep_meta: if given, restore the demo's EXACT scene via
            reset_to_demo_xml_and_state (recommended for absolute-world targets).
            If omitted, falls back to _reset_to_demo (re-samples the kitchen — the
            absolute targets will then be in the wrong place).
    """
    assert eef_target_seq.ndim == 2 and eef_target_seq.shape[1] == 7, \
        "eef_target_seq must be (T, 7) = [pos(3), axisangle(3), gripper(1)]"
    T = len(eef_target_seq)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    env = _make_env_wbik(camera_name=camera_name, horizon=T + 500, seed=seed)
    try:
        if demo_xml is not None and state0 is not None:
            reset_to_demo_xml_and_state(env, demo_xml, state0, ep_meta=ep_meta)
        else:
            _reset_to_demo(env, demo_dir, ep_index)

        # FIX (nullspace): the IK's q0=0 rest-pose pull is GR1-tuned; on PandaOmron
        # it drags the arm toward an all-joints-zero pose and knocks the gripper
        # off target (0.6 m drift even when commanded to hold still). Kn=0 disables
        # it -> stable hold + ~3x better tracking. Set after reset (reset rebuilds
        # the controller). See module docstring / the hold-still ablation.
        if disable_nullspace:
            jap = env.robots[0].composite_controller.joint_action_policy
            jap.Kn = np.zeros_like(jap.Kn)

        door = _door_addrs(env)
        adim = env.action_dim

        # With the 7-DOF solve, base and torso are direct action channels again.
        # base is JOINT_VELOCITY/relative -> leaving it 0 means "hold" (safe).
        # torso is JOINT_POSITION with input_type=absolute -> leaving it 0 means
        # "go to absolute 0.0", NOT "hold". Pin it to its reset value instead.
        # Read the slice from the controller rather than hardcoding an index:
        # the layout is computed at runtime and differs between 7- and 11-DOF.
        cc_obj = env.robots[0].composite_controller
        split = getattr(cc_obj, "_whole_body_controller_action_split_indexes", None) or {}
        torso_slice = split.get("torso")
        torso_hold = None
        if torso_slice is not None:
            tpart = cc_obj.part_controllers.get("torso")
            jnames = getattr(tpart, "joint_names", None) if tpart else None
            if jnames:
                m = env.sim.model
                adrs = [m.jnt_qposadr[m.joint_name2id(n)] for n in jnames]
                torso_hold = env.sim.data.qpos[adrs].copy()
                if verbose:
                    print(f"  torso held at {np.round(torso_hold, 5)} "
                          f"(action[{torso_slice[0]}:{torso_slice[1]}], absolute)")

        frames, errs = [], []
        for t in range(T):
            action = np.zeros(adim, dtype=np.float32)
            action[0:3] = eef_target_seq[t, 0:3]      # world position
            action[3:6] = eef_target_seq[t, 3:6]      # world axis-angle
            g = float(eef_target_seq[t, 6])
            action[6] = np.sign(g) if abs(g) > 0.01 else -1.0
            if torso_hold is not None:
                action[torso_slice[0]:torso_slice[1]] = torso_hold
            env.step(action)

            cur_pos, _ = _eef_site_world(env)
            errs.append(float(np.linalg.norm(eef_target_seq[t, 0:3] - cur_pos)))
            if record_video and t % frame_stride == 0:
                frames.append(env.sim.render(camera_name=camera_name,
                                             height=480, width=640)[::-1])
            if verbose and t % 60 == 0:
                L, Rv = _door_openness(env, door)
                print(f"  t={t:3d}  track_err={errs[-1]:.3f}m  left={L:.3f} right={Rv:.3f}")

        L, Rv = _door_openness(env, door)
        errs = np.asarray(errs)
        if record_video and frames:
            imageio.mimwrite(output_path, frames, fps=fps)
        if verbose:
            print(f"FINAL: left={L:.3f} right={Rv:.3f}  "
                  f"track_err mean={errs.mean():.3f} final={errs[-1]:.3f}m")
        return WBIKResult(
            left_openness=L, right_openness=Rv,
            track_err_mean=float(errs.mean()), track_err_final=float(errs[-1]),
            steps=T, video_path=output_path,
        )
    finally:
        env.close()
