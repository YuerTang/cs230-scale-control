"""Raw scripted rollout -> the exact V5 row representation, and back to WBIK targets.

V5 representation (unchanged from the human-demo V5 pipeline,
scripts/robocasa/convert_fridge_leftright.py `build_trajectory_7d(frame="base")` + scripts/resample.py):
  (T=50, 7) = [grip-site position in the robot BASE frame (3),
               rotvec of R_bf(t) * R_bf(0)^-1, base-frame orientation relative to the row's first
               frame (3),
               gripper command (+1 close / -1 open) (1)]
  resampled with scripts/resample.resample_trajectory (per-dimension linear interpolation on a
  uniform grid; endpoints are kept exactly).
Condition: right_handle_pos_base = closed-handle position in the base frame.
Label: openness = simulator-measured ACHIEVED openness after the 40-step hold.

Row span: the first RECORDED step (state after the first env.step from the pinned home pose) to the
last pull step inclusive; R_home (rotation reference for replay) is that first recorded orientation. The hold is not part of
the row; every replay re-adds `settle_steps` of hold, as the human-demo eval lane does.
meta_prefix_len = native number of steps in the row (needed to replay at the native timescale).
"""
import importlib.util
import os

import numpy as np
from scipy.spatial.transform import Rotation as R

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
# Load the V5 pipeline's own resampler by FILE PATH. Putting scripts/ on sys.path would shadow the
# real `robosuite` package with scripts/robosuite/ (measured: AttributeError on robosuite.environments).
_spec = importlib.util.spec_from_file_location("_v5_resample", os.path.join(REPO, "scripts", "resample.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
resample_trajectory = _mod.resample_trajectory


def raw_row(rec, S):
    """Native-length (L,7) base-frame row from a raw rollout (no resampling)."""
    L = int(rec["row_end_step"])
    base_pos = np.array(rec["init_state"]["base_pos"])
    base_rot = R.from_quat(rec["init_state"]["base_quat_xyzw"])
    pos_w = np.asarray(S["act_pos"])[:L]
    q_w = R.from_quat(np.asarray(S["act_quat"])[:L])
    pos_b = base_rot.inv().apply(pos_w - base_pos)
    R_bf = base_rot.inv() * q_w
    rv = (R_bf * R_bf[0].inv()).as_rotvec()
    grip = np.asarray(S["grip_cmd"])[:L, None]
    return np.concatenate([pos_b, rv, grip], axis=1).astype(np.float64)


def v5_row(rec, S, T=50):
    raw = raw_row(rec, S)
    row = resample_trajectory(raw.astype(np.float32), target_len=T)
    assert np.allclose(row[0], raw[0], atol=1e-5) and np.allclose(row[-1], raw[-1], atol=1e-5), "endpoint moved"
    return row, raw


def row_to_world_targets(row, base_pos, base_quat_xyzw, R_home_world, n_steps):
    """(T,7) V5 base-frame row -> (n_steps,7) WBIK targets [world pos, absolute axis-angle, grip].

    Uses the repo's verified converters: contracts.adapt (base_rel -> world_abs, rotation by
    conjugation) and whole_body_ik.to_wbik_targets (anchor rotvecs on R_home, Slerp resample)."""
    from quantification_mit.contracts import RotationAnchor, TrajectorySpec, adapt
    from quantification_mit.envs.robocasa.whole_body_ik import to_wbik_targets
    bs = TrajectorySpec(frame="base_rel", rot_anchor=RotationAnchor.RESET)
    ws = TrajectorySpec(frame="world_abs", rot_anchor=RotationAnchor.RESET)
    world, _ = adapt(np.asarray(row, dtype=np.float64), bs, ws,
                     base_pose=(np.asarray(base_pos, float), np.asarray(base_quat_xyzw, float)))
    return to_wbik_targets(world, R_home_world, n_steps=int(n_steps))


def frame_roundtrip_error(rec, S):
    """Max error (m, rad) of: raw base-frame row -> world via adapt -> vs the executed world path,
    on the NATIVE row (no resampling), and for the hinge-frame copy stored in the record."""
    from quantification_mit.contracts import RotationAnchor, TrajectorySpec, adapt
    raw = raw_row(rec, S)
    L = len(raw)
    bs = TrajectorySpec(frame="base_rel", rot_anchor=RotationAnchor.RESET)
    ws = TrajectorySpec(frame="world_abs", rot_anchor=RotationAnchor.RESET)
    world, _ = adapt(raw, bs, ws, base_pose=(np.array(rec["init_state"]["base_pos"]),
                                             np.array(rec["init_state"]["base_quat_xyzw"])))
    pos_err = float(np.abs(world[:, :3] - np.asarray(S["act_pos"])[:L]).max())
    R_home = R.from_quat(np.asarray(S["act_quat"])[0])
    Rw = R.from_rotvec(world[:, 3:6]) * R_home
    rot_err = float(((Rw.inv() * R.from_quat(np.asarray(S["act_quat"])[:L])).magnitude()).max())
    G = rec["geometry"]
    Rh = np.array(G["R_hinge_to_world"])
    hinge_back = np.asarray(S["act_pos_hinge"]) @ Rh.T + np.array(G["hinge_origin"])
    hinge_err = float(np.abs(hinge_back - np.asarray(S["act_pos"])).max())
    base_rot = R.from_quat(rec["init_state"]["base_quat_xyzw"])
    hb = base_rot.apply(G["handle_pos_base"]) + np.array(rec["init_state"]["base_pos"])
    handle_err = float(np.abs(hb - np.array(G["handle_pos"])).max())
    return dict(pos_m=pos_err, rot_rad=rot_err, hinge_m=hinge_err, handle_base_m=handle_err)
