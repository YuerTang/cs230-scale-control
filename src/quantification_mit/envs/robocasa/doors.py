"""Fridge door joints and openness, read from a live MuJoCo env.

Extracted 2026-08-01 from `pd_10d.py` (which also held a byte-equivalent copy in
`learned_tracker.py`) so the WBIK controller stops depending on modules that are
being deleted. Behaviour is unchanged -- this is a move, not a rewrite.

The RoboCasa fridge has TWO hinge joints, and which one a task cares about
depends on the subtask, so `door_openness` always returns both and lets the
caller pick. Reading the wrong one reports the motionless door's openness with
no error, which is the silent failure worth guarding against.
"""
from __future__ import annotations

import numpy as np

#: The gripper site whose world pose defines "where the end effector is".
#: WBIK reads its rotation matrix to get the replay's rotation anchor, so this
#: name has to match what the controller commands. Previously it lived as a
#: module-level constant in `wbik_kitchen_static_sweep.py` -- a diagnostic
#: script -- and `evaluation/simulation.py` imported it from there.
GRIP_SITE = "gripper0_right_grip_site"
SITE = GRIP_SITE           # legacy alias; wbik_kitchen_static_sweep exported this

#: MuJoCo joint type id for a hinge. `mjtJoint.mjJNT_HINGE == 3`.
_MJ_HINGE = 3


def door_addrs(env) -> dict:
    """Discover the left/right fridge door qpos addresses and ranges.

    Returns a dict with `left_door`/`right_door` qpos addresses (or None when a
    door is absent) and `left_range`/`right_range` in radians.

    Falls back to pi/2 for the range when a joint is unlimited -- unlimited hinges
    have no meaningful "fully open", and pi/2 is the fridge's actual travel.
    """
    model = env.sim.model
    out = {"left_door": None, "right_door": None,
           "left_range": np.pi / 2, "right_range": np.pi / 2}
    for i in range(model.njnt):
        name = model.joint_id2name(i)
        if not name:
            continue
        nl = name.lower()
        if "fridge" in nl and "door" in nl and model.jnt_type[i] == _MJ_HINGE:
            qadr = int(model.jnt_qposadr[i])
            range_max = (float(model.jnt_range[i, 1])
                         if model.jnt_limited[i] else np.pi / 2)
            if "left" in nl:
                out["left_door"] = qadr
                out["left_range"] = range_max
            elif "right" in nl:
                out["right_door"] = qadr
                out["right_range"] = range_max
    return out


def door_openness(env, addrs: dict) -> tuple[float, float]:
    """Return `(left_open, right_open)`, each clipped to [0, 1]."""
    qpos = env.sim.data.qpos
    left = right = 0.0
    if addrs.get("left_door") is not None:
        left = float(np.clip(qpos[addrs["left_door"]] / addrs["left_range"], 0, 1))
    if addrs.get("right_door") is not None:
        right = float(np.clip(qpos[addrs["right_door"]] / addrs["right_range"], 0, 1))
    return left, right


# Names the deleted modules used. Kept so their remaining callers keep working
# until Stage 3b's deletions land.
_door_addrs = door_addrs
_door_openness = door_openness
