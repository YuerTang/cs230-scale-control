"""
DoorWithItemPreOpened — robosuite Door with a cube, starting pre-opened.

Combines DoorWithItem (adds a pickable box) with DoorPreOpened (pre-opens the
door at reset). Used for the sequential composite task: pick cube → close door.
"""

import numpy as np
from robosuite.environments.manipulation.door import Door
from robosuite.models.objects import BoxObject
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.transform_utils import convert_quat
from robosuite.utils.mjcf_utils import new_body, new_geom, array_to_string


class DoorWithItemPreOpened(Door):
    """Door env with a cube on the table and the door starting pre-opened.

    At each reset:
      - Door hinge set to random openness within initial_openness_range
      - Cube spawned at random position on table
      - Hinge friction reduced for free-swinging door

    Observations (added):
        item_pos:  (3,)  cube world position
        item_quat: (4,)  cube quaternion [x, y, z, w]
    """

    HINGE_OPEN_THRESHOLD = 0.4

    # Shelf geometry: extended platform reaching from door table toward +Y.
    # Cube spawns far from door (+Y side) for reliable pick after door-open.
    SHELF_POS = (-0.10, 0.10, 0.775)        # body center; surface at z=0.80
    SHELF_HALF = (0.20, 0.35, 0.025)        # 40cm x 70cm — extends to Y=+0.45

    def __init__(
        self,
        initial_openness_range=(0.8, 1.0),
        item_size=(0.02, 0.02, 0.02),
        item_rgba=(0.2, 0.2, 0.8, 1.0),
        item_x_range=(-0.18, -0.02),
        item_y_range=(0.00, 0.02),
        shelf_pos=None,
        shelf_half=None,
        **kwargs,
    ):
        self._initial_openness_range = initial_openness_range
        self._item_size = list(item_size)
        self._item_rgba = list(item_rgba)
        self._item_x_range = item_x_range
        self._item_y_range = item_y_range
        self._shelf_pos = shelf_pos or self.SHELF_POS
        self._shelf_half = shelf_half or self.SHELF_HALF
        self.initial_openness = None
        self.initial_hinge = None
        super().__init__(**kwargs)

    def _load_model(self):
        super()._load_model()

        # --- Add shelf near robot home position ---
        shelf_body = new_body(name="shelf", pos=self._shelf_pos)
        shelf_half = np.array(self._shelf_half)
        # Collision geom
        shelf_body.append(new_geom(
            name="shelf_collision", type="box", group=0,
            pos=(0, 0, 0), size=shelf_half,
            friction=(1, 0.005, 0.0001),
        ))
        # Visual geom
        shelf_body.append(new_geom(
            name="shelf_visual", type="box", group=1,
            pos=(0, 0, 0), size=shelf_half,
            rgba=(0.6, 0.4, 0.2, 1.0),  # wood-brown color
            conaffinity="0", contype="0",
        ))
        self.model.worldbody.append(shelf_body)

        # --- Add pickable cube ---
        self.item = BoxObject(
            name="item",
            size=self._item_size,
            rgba=self._item_rgba,
            joints="default",
            obj_type="all",
            rng=self.rng,
        )
        self.model.merge_assets(self.item)
        self.model.worldbody.append(self.item.get_obj())

    def _setup_references(self):
        super()._setup_references()
        self.item_body_id = self.sim.model.body_name2id(self.item.root_body)

        # Cache door geom IDs for collision toggling
        self._door_geom_ids = []
        for i in range(self.sim.model.ngeom):
            name = self.sim.model.geom_id2name(i)
            if name and name.startswith("Door_"):
                self._door_geom_ids.append(i)

    def _setup_observables(self):
        observables = super()._setup_observables()
        if self.use_object_obs:
            modality = "object"

            @sensor(modality=modality)
            def item_pos(obs_cache):
                return np.array(self.sim.data.body_xpos[self.item_body_id])

            @sensor(modality=modality)
            def item_quat(obs_cache):
                return convert_quat(
                    np.array(self.sim.data.body_xquat[self.item_body_id]),
                    to="xyzw",
                )

            for s in [item_pos, item_quat]:
                observables[s.__name__] = Observable(
                    name=s.__name__,
                    sensor=s,
                    sampling_rate=self.control_freq,
                )
        return observables

    def _reset_internal(self):
        super()._reset_internal()

        # --- Pre-open door ---
        self._hinge_jnt_name = self.door.hinge_joint
        hinge_jnt_id = self.sim.model.joint_name2id(self._hinge_jnt_name)
        hinge_dof = self.sim.model.jnt_dofadr[hinge_jnt_id]
        self.sim.model.dof_frictionloss[hinge_dof] = 0.05
        self.sim.model.dof_damping[hinge_dof] = 10.0

        lo, hi = self._initial_openness_range
        self.initial_openness = self.rng.uniform(lo, hi)
        self.initial_hinge = self.initial_openness * self.HINGE_OPEN_THRESHOLD

        self.sim.data.set_joint_qpos(self._hinge_jnt_name, self.initial_hinge)

        if self.use_latch and len(self.door.joints) > 1:
            self.sim.data.set_joint_qpos(self.door.joints[1], 1.5)

        # --- Place cube on shelf ---
        x = self.rng.uniform(*self._item_x_range)
        y = self.rng.uniform(*self._item_y_range)
        shelf_surface_z = self._shelf_pos[2] + self._shelf_half[2]
        z = shelf_surface_z + self._item_size[2] + 0.001

        item_pos = np.array([x, y, z])
        item_quat = np.array([1.0, 0.0, 0.0, 0.0])  # wxyz upright
        self.sim.data.set_joint_qpos(
            self.item.joints[0],
            np.concatenate([item_pos, item_quat]),
        )

        self.sim.forward()

    def disable_door_collision(self):
        """Disable collision on all door geoms (arm passes through freely)."""
        for gid in self._door_geom_ids:
            self.sim.model.geom_contype[gid] = 0
            self.sim.model.geom_conaffinity[gid] = 0

    def enable_door_collision(self):
        """Re-enable collision on all door geoms."""
        for gid in self._door_geom_ids:
            self.sim.model.geom_contype[gid] = 1
            self.sim.model.geom_conaffinity[gid] = 1

    @property
    def item_pos(self):
        return np.array(self.sim.data.body_xpos[self.item_body_id])

    @property
    def item_quat_xyzw(self):
        return convert_quat(
            np.array(self.sim.data.body_xquat[self.item_body_id]),
            to="xyzw",
        )
