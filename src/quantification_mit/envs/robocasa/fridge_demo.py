"""Demo-episode indexing for the RoboCasa OpenFridge datasets.

Answers one question the replay path needs and the NPZ does not store: **how many
native timesteps does a given dataset row correspond to?**

Rows in `robocasa_fridge_{left,right}_*.npz` are random PREFIX cuts of a
demonstration, resampled to T=50. The cut length is not saved. It is, however,
exactly recoverable: `convert_fridge_leftright.py` builds the openness label as
`np.maximum.accumulate` over the subtask slice, so the label is monotone
non-decreasing in time and

    L = argmax(cummax_openness >= y) + 1

inverts the cut. No simulator is needed -- the door curve comes straight from the
episode's `model.xml.gz` and `states.npz`.

WHY IT MATTERS: `whole_body_ik.record_trajectory_with_wbik` issues ONE env.step
per trajectory element (no `steps_per_waypoint` multiplier like the PD recorder
has), so replaying a T=50 row gives the controller 50 sim steps to open a fridge.
Measured: every z0 quantile achieves 0.000 openness with ~14.5 cm tracking lag at
T=50, versus corr(z0, achieved openness) = +0.989 once the native timescale is
restored. See `to_wbik_targets` in `whole_body_ik.py`.

NOTE ON DUPLICATION: the XML/joint parsing below mirrors
`scripts/robocasa/convert_fridge_leftright.py` (get_fridge_door_joints /
find_left_right_joints / find_split_point). It is duplicated rather than imported
because that file is a script, and library code must not import from `scripts/`.
When convert_fridge_leftright.py next settles, it should import from HERE and its
copies deleted -- this module is intended to be the single source of truth.
"""

from __future__ import annotations

import gzip
import json
import os
from dataclasses import dataclass
from typing import Optional, Tuple
from xml.etree import ElementTree as ET

import numpy as np

# Must match convert_fridge_leftright.py or the recovered length will be wrong.
TYPE_NQPOS = {"free": 7, "ball": 4, "slide": 1, "hinge": 1}
OPEN_THRESH = 0.95
SUSTAIN = 5

DEFAULT_DEMO_DIR = (
    "data/robocasa_demos/v1.0/pretrain/atomic/OpenFridge/20250819/lerobot")


@dataclass
class DemoEpisode:
    """One demonstration episode, loaded from disk."""
    ep_index: int
    xml: str
    states: np.ndarray          # (T_native, state_dim)
    ep_meta: Optional[dict]

    @property
    def n_steps(self) -> int:
        return len(self.states)


def load_demo_episode(ep_index: int, demo_dir: str = DEFAULT_DEMO_DIR) -> DemoEpisode:
    """Load an episode's XML, MuJoCo states, and metadata."""
    d = os.path.join(demo_dir, "extras", f"episode_{ep_index:06d}")
    xml_path = os.path.join(d, "model.xml.gz")
    states_path = os.path.join(d, "states.npz")
    if not (os.path.isfile(xml_path) and os.path.isfile(states_path)):
        raise FileNotFoundError(f"episode {ep_index} incomplete under {d}")

    with gzip.open(xml_path, "rb") as f:
        xml = f.read().decode()
    states = np.load(states_path, allow_pickle=True)["states"]

    meta_path = os.path.join(d, "ep_meta.json")
    ep_meta = None
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            ep_meta = json.load(f)

    return DemoEpisode(ep_index=ep_index, xml=xml, states=states, ep_meta=ep_meta)


def get_fridge_door_joints(xml_str: str) -> dict:
    """Parse the model XML for fridge door hinge joints.

    Returns {joint_name: (qpos_address, range_max)}. Immovable hinges
    (range="0 0") are skipped -- the decorative cabinet above some fridges
    exposes `fridge_top_*_leftdoorhinge`, which would otherwise be preferred
    over the real door and make `qpos / range_max` a divide-by-zero.
    """
    root = ET.fromstring(xml_str)
    qadr = 0
    results = {}
    for j in root.iter("joint"):
        name = j.attrib.get("name", "")
        jtype = j.attrib.get("type", "hinge")
        nl = name.lower()
        if "fridge" in nl and "door" in nl and jtype == "hinge":
            jrange = j.attrib.get("range", "")
            range_max = float(jrange.split()[-1]) if jrange else np.pi / 2
            if range_max > 1e-6:
                results[name] = (qadr, range_max)
        qadr += TYPE_NQPOS.get(jtype, 1)
    return results


TYPE_NDOF = {"free": 6, "ball": 3, "slide": 1, "hinge": 1}


def joint_addresses(xml_str: str) -> dict:
    """{joint_name: (qpos_address, dof_address, type)} in MuJoCo's own order.

    MuJoCo numbers bodies in pre-order and, within a body, its own joints first --
    NOT flat XML document order -- and a `<freejoint>` takes 7 qpos / 6 dof.
    `get_fridge_door_joints` walks document order and skips `<freejoint>`; on the
    OpenFridge demos both give the same door address (audited 2026-09-30, 34
    french-door episodes), but only this one also yields the DOF address needed
    to read a joint velocity from `states.npz` (`[step, qpos(nq), qvel(nv)]`).
    Raw `mujoco.MjModel.from_xml_string` cannot compile the demo XMLs off the
    recording machine (mesh paths), which is why this walks the XML.
    """
    wb = ET.fromstring(xml_str).find("worldbody")
    out, q, v = {}, [0], [0]

    def add(name, jtype):
        out[name] = (q[0], v[0], jtype)
        q[0] += TYPE_NQPOS.get(jtype, 1)
        v[0] += TYPE_NDOF.get(jtype, 1)

    def walk(body):
        for child in body:
            if child.tag == "freejoint":
                add(child.attrib.get("name", ""), "free")
            elif child.tag == "joint":
                add(child.attrib.get("name", ""), child.attrib.get("type", "hinge"))
        for child in body:
            if child.tag == "body":
                walk(child)

    if wb is not None:
        walk(wb)
    return out


def find_left_right_joints(fridge_doors: dict):
    """Identify the left and right door joints by name."""
    left_joint = right_joint = None
    for name, (qadr, rmax) in fridge_doors.items():
        if "left" in name.lower():
            left_joint = (name, qadr, rmax)
        elif "right" in name.lower():
            right_joint = (name, qadr, rmax)
    return left_joint, right_joint


def find_split_point(openness: np.ndarray) -> int:
    """First timestep where openness >= OPEN_THRESH, sustained SUSTAIN steps."""
    above = openness >= OPEN_THRESH
    for t in range(len(above) - SUSTAIN):
        if all(above[t:t + SUSTAIN]):
            return t
    return int(np.argmax(openness))


def door_openness_curves(episode: DemoEpisode) -> Tuple[np.ndarray, np.ndarray]:
    """Per-step (left, right) door openness in [0, 1] for the whole episode."""
    doors = get_fridge_door_joints(episode.xml)
    left_joint, right_joint = find_left_right_joints(doors)
    if left_joint is None or right_joint is None:
        raise RuntimeError(
            f"episode {episode.ep_index} is not a french-door fridge "
            f"(left={left_joint}, right={right_joint})")
    _, l_qadr, l_rmax = left_joint
    _, r_qadr, r_rmax = right_joint
    left = np.clip(episode.states[:, 1 + l_qadr] / l_rmax, 0.0, 1.0)
    right = np.clip(episode.states[:, 1 + r_qadr] / r_rmax, 0.0, 1.0)
    return left, right


def read_door_order(npz_path: str) -> str:
    """Read the converter's door ordering from a trajectory NPZ.

    `order` must NEVER be guessed -- see the warning on `subtask_openness`. The
    converter writes `door_order` into every NPZ it produces; this reads it back.

    Raises if the key is absent rather than defaulting, because a wrong order
    fails SILENTLY with a plausible-looking answer.
    """
    d = np.load(npz_path, allow_pickle=True)
    if "door_order" not in d.files:
        raise KeyError(
            f"{os.path.basename(npz_path)} has no 'door_order' key, so the "
            f"subtask ordering cannot be determined. Older NPZs predate it; "
            f"pass order= explicitly and verify it is right, because guessing "
            f"wrong returns a wrong length with no error.")
    order = str(np.atleast_1d(d["door_order"])[0])
    if order not in ("rl", "lr"):
        raise ValueError(f"unexpected door_order {order!r} in {npz_path}")
    return order


def subtask_openness(episode: DemoEpisode, door_side: str,
                     order: str) -> Tuple[np.ndarray, int, int]:
    """Cumulative-max openness for one subtask segment.

    Mirrors convert_fridge_leftright.py's phase-3 label construction exactly.

    ⚠️ `order` IS REQUIRED AND HAS NO DEFAULT -- ON PURPOSE. Getting it wrong
    does not raise; it returns a wrong length. With order="rl" on an L→R
    (`_left_solo`) dataset, `split_t` is computed from the RIGHT door, which in
    an L→R episode opens LAST (frame 325 of 339 on ep98). The left segment is
    then taken as frames [325:], by which point the left door is already fully
    open, so the cumulative max starts at 1.000, `argmax(comp >= y)` returns 0,
    and every query collapses to the length floor. Measured on the leftsolo set:
    all nine z0 quantiles returned L=2 instead of 76-209.

    Use `read_door_order(npz_path)` to get it from the data.

    Args:
        door_side: "right" or "left" -- which subtask's label to rebuild.
        order: "rl" (right door opens first) or "lr" (left first).

    Returns:
        (cummax_openness_over_segment, segment_start_index, split_t)
    """
    if door_side not in ("left", "right"):
        raise ValueError(f"door_side must be 'left' or 'right', got {door_side!r}")
    if order not in ("rl", "lr"):
        raise ValueError(f"order must be 'rl' or 'lr', got {order!r}")

    left, right = door_openness_curves(episode)
    split_t = find_split_point(right if order == "rl" else left)

    first_door = "right" if order == "rl" else "left"
    curve = right if door_side == "right" else left

    if door_side == first_door:
        seg, start = curve[:split_t + 1], 0
    else:
        seg, start = curve[split_t:], split_t

    return np.maximum.accumulate(seg).astype(np.float64), start, split_t


def native_prefix_length(episode: DemoEpisode, openness_label: float,
                         door_side: str, order: str) -> int:
    """Native timestep count for a dataset row with this openness label.

    The dataset row is a PREFIX of the subtask segment, resampled to T=50. Since
    the label is a cumulative max it is monotone, so the first index reaching the
    label recovers the cut exactly.

    `order` is required -- see subtask_openness. Raises on the signature of a
    wrong order rather than returning a wrong length.

    Returns a length >= 2 (a 1-step target sequence has nothing to interpolate).
    """
    comp, start, split_t = subtask_openness(episode, door_side, order=order)

    # A subtask segment must START with its door shut. If it does not, the
    # segment is wrong -- almost always a door_side/order mismatch -- and the
    # search below would return index 0 for every query. Fail loudly instead.
    if comp[0] > 0.5:
        raise ValueError(
            f"ep{episode.ep_index}: the {door_side!r} segment under order={order!r} "
            f"starts at openness {comp[0]:.3f} (segment [{start}:], split_t={split_t}). "
            f"A subtask must start with its door shut, so door_side/order are "
            f"mismatched — every length would collapse to the floor. "
            f"Use read_door_order(npz_path).")

    if np.any(comp >= openness_label):
        idx = int(np.argmax(comp >= openness_label))
    else:
        # Label exceeds anything the episode reached -- clamp to the full segment
        # rather than silently returning 0.
        idx = len(comp) - 1
    return max(2, idx + 1)
