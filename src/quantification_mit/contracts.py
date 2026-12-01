"""The seams: what a trajectory MEANS, and what a controller REQUIRES.

WHY THIS FILE EXISTS
--------------------
A trajectory in this project is a bare `(T, 7)` numpy array. Nothing about the
array says which frame its positions are in, what its rotation vectors are
measured against, or how long one row is meant to last in the simulator. Every
consumer had to know by convention -- and they disagreed:

    record_trajectory_with_pd    wants rotvec RELATIVE to a home rotation,
                                 and holds each waypoint for 10 sim steps
    record_trajectory_with_wbik  wants ABSOLUTE world axis-angle,
                                 and issues ONE sim step per element

Both take a bare array. Both accept the same input without error. Only one of
them is being given what it asks for. That mistake has already cost this project
once: feeding a T=50 row to WBIK produced 0.000 openness at every z0 quantile
and looked like a broken model for weeks (see whole_body_ik.py's docstring).

So: `TrajectorySpec` says what an array means. `ControllerSpec` says what a
controller needs. `adapt()` converts between them, and `check_compatible()`
RAISES when the conversion is impossible -- instead of running and producing a
video of a fridge that does not open.

WHAT THIS FILE DELIBERATELY DOES NOT DO
---------------------------------------
It does not merge the replay loops into one function. The controllers differ
because the *robots* differ: robosuite's Panda has a fixed base whose frame
matches world, so it feeds world-frame error straight to OSC; RoboCasa's
PandaOmron base moves, so the same code would be wrong there. WBIK has no error
term at all because the IK closes the loop. MetaWorld has no orientation channel.
Those are real physics, not sloppiness, and a single function with eight branches
would hide exactly what you need to see.

We unify the DECLARATIONS, not the loops.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from enum import Enum
from typing import Optional

import numpy as np


class SpecMismatch(ValueError):
    """Raised when a trajectory cannot be given to a controller as-is.

    Loud on purpose. The failure this replaces is silent.
    """


# ---------------------------------------------------------------------------
# Rotation anchors
# ---------------------------------------------------------------------------

class RotationAnchor(str, Enum):
    """WHICH rotation the stored rotvecs are measured against.

    Three different anchors exist in this repo, two of them in the same file.
    They are NAMED here rather than reconciled -- reconciling them changes replay
    behaviour, which is a separate decision (see the refactor plan, decision 5).

    Mixing two of these does not raise anywhere today. It makes every
    orientation target wrong by a constant rotation, and the video looks almost
    right, which is the worst kind of wrong.
    """

    #: No orientation is used at all. MetaWorld -- its action is [dx,dy,dz,grip]
    #: and dims 3:6 of the trajectory are never read.
    NONE = "none"

    #: The gripper orientation at env.reset(), read from obs["robot0_eef_quat"].
    #: robosuite (`R_initial`) and the RoboCasa PD composite (fridge_open.py:1024,
    #: taken AFTER _reset_to_demo).
    RESET = "reset"

    #: The gripper orientation captured BEFORE any state-load or pre-open
    #: modification -- fridge_open.py:467. Differs from RESET whenever the replay
    #: loads a demo state or pre-opens a door, which is exactly when it matters.
    PRE_STATE_LOAD = "pre_state_load"

    #: Read from the gripper SITE matrix of the very reset the replay performs.
    #: WBIK. Must come from the same reset or the anchor is stale.
    REPLAY_RESET = "replay_reset"


# ---------------------------------------------------------------------------
# TrajectorySpec -- what the array means
# ---------------------------------------------------------------------------

LAYOUTS = {
    # name                 -> (n_dims, pos slice, rot slice, grip index)
    "pos3_rotvec3_grip1": (7, slice(0, 3), slice(3, 6), 6),
    "pos3_rotvec3":       (6, slice(0, 3), slice(3, 6), None),
}


@dataclass(frozen=True)
class TrajectorySpec:
    """What one `(T, D)` array actually means. Travels WITH the array.

    Defaults describe what the fridge NPZs hold TODAY: absolute world positions,
    rotation vectors relative to the episode's first frame, resampled to T=50.
    """

    layout: str = "pos3_rotvec3_grip1"

    # -- positions, dims 0:3 --------------------------------------------------
    #: "world_abs"  : absolute world coordinates. What every legacy fridge NPZ
    #:                holds, and what the WBIK controller consumes.
    #: "base_rel"   : the ROBOT BASE frame -- what the demo parquet already
    #:                stores before the converter adds the base pose back.
    #:                Kitchen-independent, and free (no new data derivation).
    #: "handle_rel" : measured from the door handle. Not produced yet.
    #:
    #: Absolute coordinates pin a trajectory to the kitchen it was recorded in;
    #: the 21 fridge episodes sit a median 2.85 m apart. Both relative frames
    #: remove that, at different cost.
    frame: str = "world_abs"

    #: Which NPZ key the positions were measured against. REQUIRED when
    #: frame == "handle_rel", because replay has to add the live value back and
    #: cannot guess whether that was the left or the right handle.
    origin_key: Optional[str] = None

    # -- orientation, dims 3:6 ------------------------------------------------
    #: "rotvec_rel_anchor"    : a rotation vector to be applied ON TOP of
    #:                          `rot_anchor`. What the NPZs hold.
    #: "world_abs_axisangle"  : absolute world axis-angle. What WBIK consumes.
    rot_frame: str = "rotvec_rel_anchor"
    rot_anchor: RotationAnchor = RotationAnchor.RESET

    # -- time -----------------------------------------------------------------
    #: "resampled" : uniformly resampled to `n_steps` (50 for every trained model)
    #: "native"    : the source episode's own timestep count
    timescale: str = "resampled"
    n_steps: Optional[int] = 50

    # -- provenance, for the fridge specifically ------------------------------
    door_side: Optional[str] = None      # "left" | "right"
    order: Optional[str] = None          # "rl" | "lr" -- NEVER guess this

    def __post_init__(self):
        if self.layout not in LAYOUTS:
            raise ValueError(f"unknown layout {self.layout!r}; have {list(LAYOUTS)}")
        if self.frame not in ("world_abs", "base_rel", "handle_rel"):
            raise ValueError(f"unknown frame {self.frame!r}")
        if self.frame == "handle_rel" and not self.origin_key:
            raise ValueError(
                "frame='handle_rel' needs origin_key (e.g. 'right_handle_pos_fixed') "
                "-- replay must know which handle to add back")
        if self.rot_frame not in ("rotvec_rel_anchor", "world_abs_axisangle"):
            raise ValueError(f"unknown rot_frame {self.rot_frame!r}")
        if self.rot_frame == "world_abs_axisangle" and self.rot_anchor is not RotationAnchor.NONE:
            # An absolute orientation is not measured against anything.
            object.__setattr__(self, "rot_anchor", RotationAnchor.NONE)
        if self.order not in (None, "rl", "lr"):
            raise ValueError(f"order must be 'rl', 'lr' or None, got {self.order!r}")

    # -- convenience ---------------------------------------------------------
    @property
    def n_dims(self) -> int:
        return LAYOUTS[self.layout][0]

    @property
    def pos(self) -> slice:
        return LAYOUTS[self.layout][1]

    @property
    def rot(self) -> slice:
        return LAYOUTS[self.layout][2]

    @property
    def grip(self) -> Optional[int]:
        return LAYOUTS[self.layout][3]

    def validate_array(self, traj: np.ndarray) -> None:
        """Cheap shape check so a wrong array fails here, not 200 sim steps in."""
        if traj.ndim != 2 or traj.shape[1] != self.n_dims:
            raise SpecMismatch(
                f"spec says layout={self.layout} -> (T,{self.n_dims}), "
                f"got array of shape {traj.shape}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rot_anchor"] = self.rot_anchor.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TrajectorySpec":
        d = dict(d)
        if "rot_anchor" in d:
            d["rot_anchor"] = RotationAnchor(d["rot_anchor"])
        return cls(**d)


#: What every fridge trajectory NPZ holds today. Import this rather than
#: re-typing the defaults, so there is one place to change when the converter
#: switches to handle-relative.
FRIDGE_NPZ_SPEC = TrajectorySpec(
    layout="pos3_rotvec3_grip1",
    frame="world_abs",
    rot_frame="rotvec_rel_anchor",
    rot_anchor=RotationAnchor.RESET,
    timescale="resampled",
    n_steps=50,
)


# ---------------------------------------------------------------------------
# ControllerSpec -- what a controller requires
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ControllerSpec:
    """The eight conventions one replay controller fixes, written down once.

    These were previously re-derived inside each replay loop, which is how they
    drifted apart. Every field here was read from the controller's own source,
    not copied from a sibling -- the whole point is that the siblings differ.
    """

    name: str
    sim: str                      # "metaworld" | "robosuite" | "robocasa"
    module: str                   # import path, for error messages

    action_dim: int               # 4 | 7 | 11 | 12
    arm_channels: str             # "pos_err_kp" | "osc_delta" | "abs_world_pose"
    error_frame: str              # "world" | "arm_base_origin_ori" | "none_ik_closes_loop"
    reads_orientation: bool       # False for MetaWorld -- dims 3:6 are ignored
    gripper: str                  # "hardcoded" | "dim6_sign" | "grasp_step" | "learned"
    steps_per_waypoint: int       # 10 for most; 1 for WBIK (one step per element)
    base: str                     # "absent" | "tracks_xy" | "tracks_fwd" | "frozen" | "held_zero"
    rotation_anchor: RotationAnchor

    #: What this controller REQUIRES its input trajectory to be. `adapt()`
    #: converts to this; `check_compatible()` raises if it cannot.
    accepts: TrajectorySpec = None

    def __post_init__(self):
        if self.accepts is None:
            raise ValueError(f"{self.name}: `accepts` is required")
        if self.steps_per_waypoint < 1:
            raise ValueError(f"{self.name}: steps_per_waypoint must be >= 1")
        # THE NATIVE-TIMESCALE INVARIANT.
        # A controller that takes one sim step per element gets exactly len(traj)
        # steps for the whole task. The only way that is enough is if the
        # trajectory has been restored to the source episode's real length. Any
        # controller declaring steps_per_waypoint=1 must therefore demand
        # timescale="native" -- otherwise it will be handed a T=50 row, spend 50
        # sim steps, and move nothing, with no error anywhere.
        if self.steps_per_waypoint == 1 and self.accepts.timescale != "native":
            raise ValueError(
                f"{self.name}: steps_per_waypoint=1 means one sim step per "
                f"element, so accepts.timescale must be 'native' (got "
                f"{self.accepts.timescale!r}). A stored T=50 row would give this "
                f"controller 50 sim steps to complete the whole task.")


# ---------------------------------------------------------------------------
# Compatibility + conversion
# ---------------------------------------------------------------------------

def check_compatible(src: TrajectorySpec, dst: TrajectorySpec) -> list[str]:
    """Return the list of conversions needed to go from `src` to `dst`.

    Raises SpecMismatch if some difference cannot be bridged by `adapt()`.
    An empty list means the array can be passed straight through.
    """
    todo = []
    if src.layout != dst.layout:
        raise SpecMismatch(
            f"layout {src.layout} -> {dst.layout} is not a conversion, it is a "
            f"different kind of data")

    if src.frame != dst.frame:
        if {src.frame, dst.frame} == {"world_abs", "base_rel"}:
            todo.append("frame_base")
            return todo
        if {src.frame, dst.frame} != {"world_abs", "handle_rel"}:
            raise SpecMismatch(f"cannot convert frame {src.frame} -> {dst.frame}")
        todo.append("frame")

    if src.rot_frame != dst.rot_frame:
        todo.append("rot_frame")
    elif (src.rot_frame == "rotvec_rel_anchor"
          and src.rot_anchor is not dst.rot_anchor):
        # Same representation, DIFFERENT anchor. There is no numeric fix without
        # both anchor rotations, and silently proceeding is the bug this whole
        # file exists to prevent.
        raise SpecMismatch(
            f"both sides store rotvecs but against different anchors: "
            f"{src.rot_anchor.value} vs {dst.rot_anchor.value}. Re-anchor at the "
            f"source (regenerate, or convert with both rotations in hand) -- "
            f"adapt() will not guess.")

    if (src.timescale, src.n_steps) != (dst.timescale, dst.n_steps):
        todo.append("timescale")

    for f in ("door_side", "order"):
        a, b = getattr(src, f), getattr(dst, f)
        if a is not None and b is not None and a != b:
            raise SpecMismatch(f"{f} disagrees: {a!r} vs {b!r}")

    return todo


def adapt(
    traj: np.ndarray,
    src: TrajectorySpec,
    dst: TrajectorySpec,
    *,
    anchor_rotation=None,
    live_origin: Optional[np.ndarray] = None,
    base_pose=None,
    n_steps: Optional[int] = None,
):
    """Convert `traj` from what it IS (`src`) to what a controller NEEDS (`dst`).

    This is the one place the conversions live. Previously they were scattered:
    `to_wbik_targets` did the rotation anchoring, `resample_trajectory` did the
    timescale, and the handle-relative conversion did not exist anywhere.

    Args:
        anchor_rotation: scipy Rotation for `src.rot_anchor`. Required when the
            rotation representation changes. It MUST come from the same reset the
            replay performs -- a stale anchor is off by a constant rotation.
        live_origin: (3,) world position of `origin_key`, read live from the sim.
            Required when converting between world_abs and handle_rel.
        n_steps: overrides `dst.n_steps`. Use it for the native-length restore,
            where the target length is per-row and known only at call time.

    Returns:
        (converted array, the TrajectorySpec it now satisfies)
    """
    from scipy.spatial.transform import Rotation as R

    src.validate_array(traj)
    todo = check_compatible(src, dst)
    out = np.asarray(traj, dtype=np.float64).copy()
    cur = src

    # --- base_rel <-> world_abs ---------------------------------------------
    # THE ROTATION IS A CONJUGATION, NOT A LEFT-MULTIPLY. This is the whole
    # reason the conversion was refused until it could be tested:
    #
    #     R_world(t)      = R_base . R_bf(t)
    #     delta_world(t)  = R_world(t) . R_world(0)^-1
    #                     = R_base . delta_bf(t) . R_base^-1        <- conjugation
    #
    # If the base pose were the same in every episode this would be a fixed
    # relabel and nobody would notice. It is not: measured over the 21 fridge
    # episodes the base YAW spans -90.01 deg to +90.00 deg (std 64.1), i.e. up
    # to 180 deg apart. Drop the conjugation and the arm is commanded to a
    # plausible-looking pose that is simply wrong, with nothing raised.
    if "frame_base" in todo:
        if base_pose is None:
            raise SpecMismatch(
                f"frame {src.frame} -> {dst.frame} needs base_pose=(pos, quat_xyzw) "
                f"for the episode. The converter stores `base_pos` and "
                f"`base_quat_xyzw` per row exactly for this.")
        b_pos, b_quat = base_pose
        R_base = R.from_quat(np.asarray(b_quat, dtype=np.float64).reshape(4))
        b_pos = np.asarray(b_pos, dtype=np.float64).reshape(3)
        rv = R.from_rotvec(out[:, cur.rot].astype(np.float64))
        if src.frame == "base_rel":
            out[:, cur.pos] = R_base.apply(out[:, cur.pos]) + b_pos
            out[:, cur.rot] = (R_base * rv * R_base.inv()).as_rotvec()
        else:
            out[:, cur.pos] = R_base.inv().apply(out[:, cur.pos] - b_pos)
            out[:, cur.rot] = (R_base.inv() * rv * R_base).as_rotvec()
        cur = replace(cur, frame=dst.frame)

    # --- positions: world_abs <-> handle_rel --------------------------------
    if "frame" in todo:
        if live_origin is None:
            raise SpecMismatch(
                f"frame {src.frame} -> {dst.frame} needs live_origin, the world "
                f"position of {src.origin_key or dst.origin_key!r} read from the sim")
        live_origin = np.asarray(live_origin, dtype=np.float64).reshape(3)
        if src.frame == "handle_rel":
            out[:, cur.pos] += live_origin        # handle-relative -> absolute
        else:
            out[:, cur.pos] -= live_origin        # absolute -> handle-relative
        cur = replace(cur, frame=dst.frame, origin_key=dst.origin_key)

    # --- orientation: rotvec-relative <-> absolute world axis-angle ----------
    if "rot_frame" in todo:
        if anchor_rotation is None:
            raise SpecMismatch(
                f"rot_frame {src.rot_frame} -> {dst.rot_frame} needs "
                f"anchor_rotation (the {src.rot_anchor.value} gripper rotation)")
        rv = out[:, cur.rot]
        if src.rot_frame == "rotvec_rel_anchor":
            # delta-on-top-of-anchor  ->  absolute.  This is the conversion
            # to_wbik_targets performs; feeding the stored array raw commands
            # world-identity orientation at t=0.
            out[:, cur.rot] = (R.from_rotvec(rv) * anchor_rotation).as_rotvec()
        else:
            out[:, cur.rot] = (R.from_rotvec(rv) * anchor_rotation.inv()).as_rotvec()
        cur = replace(cur, rot_frame=dst.rot_frame, rot_anchor=dst.rot_anchor)

    # --- timescale ----------------------------------------------------------
    # EVERY REPLAY RUNS AT THE SOURCE EPISODE'S NATIVE LENGTH. A controller that
    # issues one env.step per element (WBIK) gets exactly `len(traj)` sim steps to
    # do the whole task, so handing it a T=50 row gives it 50 steps to open a
    # fridge. Measured: 0.000 openness at EVERY z0 quantile, ~14.5 cm tracking
    # lag -- a model that looked completely broken and was not.
    #
    # So when the destination asks for "native" and nobody supplied a length,
    # that is an ERROR, not a pass-through. Passing through is the exact silent
    # failure this module exists to prevent.
    target = n_steps if n_steps is not None else dst.n_steps
    if dst.timescale == "native" and target is None:
        raise SpecMismatch(
            "this controller replays at the episode's NATIVE timescale (one sim "
            "step per element), but no n_steps was given, so the trajectory would "
            "be replayed at its stored length. That silently fails: a T=50 row "
            "gives the controller 50 sim steps for the whole task and the door "
            "never moves. Recover the real length first -- "
            "fridge_demo.native_prefix_length(episode, openness_label, door_side, "
            "order) -- and pass it as n_steps.")
    if ("timescale" in todo or n_steps is not None) and target and target != len(out):
        out = resample(out, target, cur)
        cur = replace(cur, timescale=dst.timescale, n_steps=target)

    return out.astype(np.float32), cur


def resample(traj: np.ndarray, n_steps: int, spec: TrajectorySpec) -> np.ndarray:
    """Resample to `n_steps`. Positions linear, ROTATIONS SLERP, gripper linear.

    THE ONE RESAMPLER. There were four in this repo and they disagreed: the one
    that BUILDS the T=50 datasets (scripts/resample.py) linearly interpolates all
    seven dims including the rotation vectors, while the one that restores native
    length (whole_body_ik.py) uses Slerp and its docstring says lerping rotvecs
    "does not stay on the rotation manifold and distorts badly for large deltas".

    Left-door segments carry |rotvec| of 1.41 mean / 2.52 max, which is squarely
    the large-delta regime -- so this is not a theoretical concern for that data.

    Taking the layout from the spec is what makes it impossible to lerp a
    rotation by accident: the rotation columns are named, not assumed.
    """
    from scipy.spatial.transform import Rotation as R, Slerp

    spec.validate_array(traj)
    if n_steps == len(traj):
        return np.asarray(traj, dtype=np.float32)
    if len(traj) < 2:
        raise ValueError("need >= 2 waypoints to interpolate")

    t_src = np.linspace(0.0, 1.0, len(traj))
    t_dst = np.linspace(0.0, 1.0, n_steps)
    src = np.asarray(traj, dtype=np.float64)
    out = np.empty((n_steps, src.shape[1]), dtype=np.float64)

    p = spec.pos
    out[:, p] = np.stack(
        [np.interp(t_dst, t_src, src[:, i]) for i in range(p.start, p.stop)], axis=1)

    r = spec.rot
    out[:, r] = Slerp(t_src, R.from_rotvec(src[:, r]))(t_dst).as_rotvec()

    if spec.grip is not None:
        # Linear, and left for the caller to binarize -- the controllers each
        # apply their own sign convention (see ControllerSpec.gripper).
        out[:, spec.grip] = np.interp(t_dst, t_src, src[:, spec.grip])

    return out.astype(np.float32)
