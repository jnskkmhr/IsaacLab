# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The rough rigid tow task with a towed object that differs between environments: a box, a sphere or a wheel.

Every environment holds one of the three objects of the sand task's object variant for the whole run, spread
evenly over the environments. All three have the same mass range, the same height and the same reset pose.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass

from isaaclab_tasks.contrib.push.config.g1_29dof_mpm_tow.tow_objects_env_cfg import object_spawners

from .tow_rough_env_cfg import G1TowRoughEnvCfg


@configclass
class G1TowRoughObjectsEnvCfg(G1TowRoughEnvCfg):
    """G1 tows a box, a sphere or a wheel of random mass over the walking task's rough terrain."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.sled.spawn = sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=object_spawners(self.scene.sled.spawn), random_choice=False
        )
