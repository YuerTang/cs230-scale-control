"""
DoorPreOpened — robosuite Door environment that starts with the door open.

Subclasses Door to set hinge_qpos at reset, so the door starts at a
random initial openness. Used for the close-door task (Phase 1).

The robot's job is to push the door closed. z0 = closedness achieved.
"""

import numpy as np
from robosuite.environments.manipulation.door import Door


class DoorPreOpened(Door):
    """Door environment that starts pre-opened at a random angle.

    At each reset, the hinge joint is set to a random openness within
    `initial_openness_range`. If `use_latch=True`, the handle joint is
    also set to the fully-unlatched position so the door swings freely.

    New properties:
        initial_openness: float — the openness sampled at last reset [0, 1]
        initial_hinge: float — the hinge angle set at last reset (radians)
    """

    HINGE_OPEN_THRESHOLD = 0.4  # hinge_qpos at full openness

    def __init__(
        self,
        initial_openness_range=(0.3, 1.0),
        **kwargs,
    ):
        """
        Args:
            initial_openness_range: (min, max) openness at reset. 1.0 = fully open.
            **kwargs: Passed to Door.__init__().
        """
        self._initial_openness_range = initial_openness_range
        self.initial_openness = None
        self.initial_hinge = None
        super().__init__(**kwargs)

    def _reset_internal(self):
        super()._reset_internal()

        # Reduce hinge friction loss so the door swings freely when pushed.
        # Default XML value is 1.0, which creates too much Coulomb friction.
        # High damping (10.0) prevents the door from swinging closed under
        # gravity during the approach phase — the robot must actively push it.
        hinge_jnt_id = self.sim.model.joint_name2id(self.door.hinge_joint)
        hinge_dof = self.sim.model.jnt_dofadr[hinge_jnt_id]
        self.sim.model.dof_frictionloss[hinge_dof] = 0.05
        self.sim.model.dof_damping[hinge_dof] = 10.0

        # Sample initial openness
        lo, hi = self._initial_openness_range
        self.initial_openness = self.rng.uniform(lo, hi)
        self.initial_hinge = self.initial_openness * self.HINGE_OPEN_THRESHOLD

        # Set hinge joint to pre-opened position
        self.sim.data.set_joint_qpos(self.door.hinge_joint, self.initial_hinge)

        # If latch is enabled, unlatch the handle so door swings freely.
        # handle joint range is [-1.57, 1.57]; set to ~1.5 (fully rotated/unlatched)
        if self.use_latch and len(self.door.joints) > 1:
            self.sim.data.set_joint_qpos(self.door.joints[1], 1.5)

        # Forward simulation to settle physics after setting joints.
        # The door at joint limit (0.4) drops ~0.05-0.07 in the first physics
        # step due to gravity. Run a few settling steps so initial_hinge
        # reflects the true stable position, not the pre-settle value.
        self.sim.forward()
        for _ in range(5):
            self.sim.step()
        self.sim.forward()
        self.initial_hinge = float(
            self.sim.data.qpos[self.sim.model.jnt_qposadr[hinge_jnt_id]]
        )
