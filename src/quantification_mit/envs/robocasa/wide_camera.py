"""World-fixed wide-kitchen camera for the OpenFridge env.

The chassis-mounted cameras (robot0_agentview_center / _right) move 1:1 with
the omni-base joints, so frozen-base vs base-moves rollouts look very
different even though the demo is the same. This helper injects a fixed-world
camera into the model XML at runtime — survives any chassis motion, gives a
consistent external "kitchen-wide" view for video comparisons.

Coordinates are hardcoded from a probe on OpenFridge ep10 (chassis at
(3.18, -4.45, 0.70) at env reset). Chassis position varies < 0.15m across
the 4 high-openness eps the comparison page uses, so framing stays consistent.

Usage (inside a controller, after _reset_to_demo):
    if inject_wide_camera:
        obs = inject_wide_kitchen_camera(env)
"""
from __future__ import annotations

import re


_WIDE_KITCHEN_XML = (
    '<camera name="wide_kitchen" mode="fixed" '
    'pos="0.180 -5.050 2.150" '
    'xyaxes="0.2559 -0.9667 0.0000 0.3237 0.0857 0.9423" '
    'fovy="55"/>'
)


def inject_wide_kitchen_camera(env):
    """Add a world-fixed wide-kitchen camera to the live env's model.

    Saves qpos/qvel before reset_from_xml_string and restores them after so the
    robot stays at its current pose (the env's reset_to_demo result).

    Returns:
        obs dict from env._get_observations() after restoration.
    """
    if "wide_kitchen" in [
        env.sim.model.camera_id2name(i) for i in range(env.sim.model.ncam)
    ]:
        return env._get_observations()  # already injected; no-op

    saved_qpos = env.sim.data.qpos.copy()
    saved_qvel = env.sim.data.qvel.copy()

    xml = env.sim.model.get_xml()
    new_xml = re.sub(r"</worldbody>", _WIDE_KITCHEN_XML + "\n</worldbody>",
                     xml, count=1)
    env.reset_from_xml_string(new_xml)
    env.sim.reset()
    env.sim.data.qpos[:] = saved_qpos
    env.sim.data.qvel[:] = saved_qvel
    env.sim.forward()
    return env._get_observations()
