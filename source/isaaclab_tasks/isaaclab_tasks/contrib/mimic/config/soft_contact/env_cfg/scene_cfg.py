# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Box-foot G1 above a rigid floor whose depth below the soft surface sets the soft-layer thickness."""

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.configclass import configclass

from isaaclab_assets import UNITREE_G1_29DOF_BOX_FOOT_CFG

from ..mdp.terrain import soft_flat_terrain

SOFT_LAYER_DEPTH = 0.12
"""Largest depth of the rigid floor below the soft surface [m]; the fine-tuning and play scenes use it everywhere."""


@configclass
class G1SceneCfg(InteractiveSceneCfg):
    """Curriculum of soft-layer depths: the rigid floor is lowered from the surface to 12 cm below it."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=terrain_gen.TerrainGeneratorCfg(
            size=(8.0, 8.0),
            border_width=0.0,
            num_rows=10,
            num_cols=10,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            curriculum=True,
            sub_terrains={
                "soft_ground": terrain_gen.MeshPlaneTerrainCfg(
                    function=soft_flat_terrain,
                    proportion=0.5,
                    ground_height_range=(0.0, -SOFT_LAYER_DEPTH),
                ),
            },
        ),
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
            albedo_brightness=0.2,
        ),
        max_init_terrain_level=0,
    )
    robot: ArticulationCfg = UNITREE_G1_29DOF_BOX_FOOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
        force_threshold=10.0,
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=1000.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
        collision_group=-1,
    )


@configclass
class G1FixedDepthSceneCfg(G1SceneCfg):
    """One 100 x 100 m tile with the rigid floor at the largest depth."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.terrain.terrain_generator.size = (100.0, 100.0)
        self.terrain.terrain_generator.num_rows = 1
        self.terrain.terrain_generator.num_cols = 1
        self.terrain.terrain_generator.curriculum = False
        self.terrain.terrain_generator.difficulty_range = (1.0, 1.0)
