"""Building a RoboCasa env and putting a recorded demo's scene back in it.

Extracted 2026-08-01 from `learned_tracker.py` so the WBIK controller stops
depending on a module that is being deleted. Behaviour is unchanged -- this is a
move, not a rewrite.

Two robosuite/RoboCasa workarounds live here because BOTH env factories in this
package needed them and each had its own copy:

  * `_patch_destroy_sim` -- robosuite's MujocoEnv._destroy_sim assumes `self.sim`
    exists; it does not during some failure paths, and the AttributeError masks
    the real error.
  * `_ensure_robocasa` -- when a script runs from `scripts/robocasa/`, Python
    puts that directory on sys.path and it SHADOWS the installed `robocasa`
    package. The import then yields a module with no `.make`. Stripping
    `/scripts` entries for the duration of the import fixes it.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np


def _patch_destroy_sim() -> None:
    """Make robosuite's `_destroy_sim` survive being called before `sim` exists."""
    import robosuite

    base = robosuite.environments.base.MujocoEnv
    if getattr(base, "_destroy_sim_patched", False):
        return
    orig = base._destroy_sim

    def _safe(self):
        if not hasattr(self, "sim"):
            self.sim = None
        orig(self)

    base._destroy_sim = _safe
    base._destroy_sim_patched = True


def _ensure_robocasa():
    """Import `robocasa` even when a `scripts/robocasa/` directory shadows it."""
    mod = sys.modules.get("robocasa")
    if mod is not None and hasattr(mod, "make"):
        return mod
    sys.modules.pop("robocasa", None)
    orig_path = sys.path[:]
    sys.path = [p for p in sys.path
                if not p.endswith("/scripts") and not p.endswith("\\scripts")]
    try:
        mod = importlib.import_module("robocasa")
    finally:
        sys.path = orig_path
    sys.modules["robocasa"] = mod
    return mod


def make_fridge_env(controller_config, *, camera_name="robot0_agentview_center",
                    horizon=2000, seed=0, camera_height=240, camera_width=320,
                    env_name="OpenFridge", robot="PandaOmron"):
    """Construct a RoboCasa env with an already-built controller config.

    The controller config is an ARGUMENT, not a choice made here, because the
    two remaining callers need genuinely different ones and the difference is
    load-bearing (WBIK must be loaded by PATH, not by name -- see
    `whole_body_ik`'s module docstring for why by-name silently returns the
    generic GR1 template).
    """
    _patch_destroy_sim()
    robocasa = _ensure_robocasa()
    env = robocasa.make(
        env_name, robots=robot, controller_configs=controller_config,
        has_renderer=False, has_offscreen_renderer=True,
        use_camera_obs=False, camera_names=[camera_name],
        camera_heights=camera_height, camera_widths=camera_width,
        horizon=horizon, seed=seed, ignore_done=True, control_freq=20,
    )
    if not hasattr(env, "_destroy_sim"):
        env._destroy_sim = lambda: None
    return env


def reset_to_demo(env, demo_dir, ep_index):
    """Reset to a demo episode's kitchen via `set_ep_meta` + `reset()`.

    NATIVE reset path. This regenerates the kitchen from layout_id/style_id and
    RE-SAMPLES fixture placements, so the fridge lands at a freshly-sampled world
    pose, not the demo's recorded one. The scene is internally self-consistent,
    so native action replay works -- but do NOT paint states.npz[0] on top of it.
    Use `reset_to_demo_xml_and_state` for that, and read its docstring for why.
    """
    ep_dir = Path(demo_dir) / "extras" / f"episode_{ep_index:06d}"
    with open(ep_dir / "ep_meta.json") as f:
        ep_meta = json.load(f)
    if hasattr(env, "set_ep_meta"):
        env.set_ep_meta(ep_meta)
    return env.reset()


def reset_to_demo_xml_and_state(env, demo_xml, state0, qvel0=None, ep_meta=None):
    """Restore a demo's EXACT scene: fixture poses first, then qpos/qvel.

    Use this (NOT `env.reset()` + qpos paint) whenever a replay starts from a
    recorded MuJoCo state.

    THE ROBOCASA GOTCHA THIS EXISTS TO FIX: a kitchen FIXTURE (the fridge,
    counters, cabinets) is a STATIC body welded into the MJCF. Its world pose is
    baked into the XML `<body pos=...>` and is NOT backed by any qpos. Only the
    robot joints (including mobile-base fwd/side/yaw), the gripper, the door
    HINGE angle, and free-joint OBJECTS have qpos. So:

        env.reset()                         # fixtures sampled to a NEW pose
        env.sim.data.qpos[:] = states[0]    # moves robot/arm/door-hinge only
        env.sim.forward()                   # the fridge is STILL at the new pose

    leaves the robot where it was recorded and the fridge somewhere else. The
    recorded actions then miss the handle and the door never opens. The fix is to
    rebuild the sim from the recorded XML (which carries fixture poses) FIRST,
    and only then paint qpos/qvel.

    Args:
        demo_xml: recorded model XML string (decoded from model.xml.gz).
        state0: recorded states.npz[0] = [step_counter, qpos(nq), qvel(nv)].
        qvel0: explicit qvel; if None, taken from state0, falling back to zeros.
        ep_meta: set before the priming reset when given. Not required for
            correctness -- the recorded XML is loaded afterwards either way.

    IMPORTANT: this only makes the INITIAL geometry right. Open-loop action
    replay can still drift afterwards; that needs a closed-loop tracker.
    """
    # 0. Prime with a normal reset. reset_from_xml_string() calls self.reset()
    #    internally, which rebuilds id-mappings against self.model, so that
    #    bookkeeping must already exist.
    if ep_meta is not None and hasattr(env, "set_ep_meta"):
        env.set_ep_meta(ep_meta)
    env.reset()

    # 1. Rebuild from the recorded XML so fixtures land at their recorded poses.
    xml = env.edit_model_xml(demo_xml)
    env.reset_from_xml_string(xml)
    env.sim.reset()

    # 2. Only now paint the recorded qpos/qvel.
    nq, nv = env.sim.model.nq, env.sim.model.nv
    state0 = np.asarray(state0).ravel()
    env.sim.data.qpos[:] = state0[1:1 + nq]
    if qvel0 is not None:
        env.sim.data.qvel[:] = np.asarray(qvel0).ravel()[:nv]
    elif state0.shape[0] >= 1 + nq + nv:
        env.sim.data.qvel[:] = state0[1 + nq:1 + nq + nv]
    else:
        env.sim.data.qvel[:] = 0.0
    env.sim.forward()
    return env._get_observations() if hasattr(env, "_get_observations") else None


# Name the deleted modules used. Kept until Stage 3b's deletions land.
_reset_to_demo = reset_to_demo
