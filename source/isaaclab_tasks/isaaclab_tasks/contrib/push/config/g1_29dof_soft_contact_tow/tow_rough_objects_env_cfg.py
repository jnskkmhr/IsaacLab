# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The rough RFT tow task with a towed object that differs between environments: a box, a sphere or a wheel.

Every environment holds one of the three objects of the sand task's object variant for the whole run, spread
evenly over the environments. All three have the same mass range, the same height and the same reset pose.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass

from isaaclab_tasks.contrib.push.config.g1_29dof_mpm_tow.tow_objects_env_cfg import (
    OBJECT_RADIUS,
    WHEEL_WIDTH,
    object_spawners,
)
from isaaclab_tasks.contrib.soft_contact import CylinderColliderCfg, SphereColliderCfg

from .mdp import ObjectsPhysicsCallbackActionCfg
from .tow_rough_env_cfg import G1TowRoughEnvCfg


@configclass
class G1TowRoughObjectsEnvCfg(G1TowRoughEnvCfg):
    """G1 tows a box, a sphere or a wheel of random mass over the walking task's rough terrain."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.sled.spawn = sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=object_spawners(self.scene.sled.spawn), random_choice=False
        )
        # One analytical sand force per object shape, in the order of the spawner's variants.
        box_term = self.actions.sled_physics_callback
        self.actions.sled_physics_callback = ObjectsPhysicsCallbackActionCfg(
            **{key: getattr(box_term, key) for key in box_term.__dataclass_fields__ if key != "class_type"},
            object_geometry_cfgs=[
                box_term.intruder_geometry_cfg,
                SphereColliderCfg(radius=OBJECT_RADIUS),
                CylinderColliderCfg(radius=OBJECT_RADIUS, height=WHEEL_WIDTH, axis=(0.0, 1.0, 0.0)),
            ],
        )
